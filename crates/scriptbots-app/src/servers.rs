use std::{
    env,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::PathBuf,
    sync::{Arc, Mutex, mpsc},
    thread::{self, JoinHandle},
    time::Duration,
};

use anyhow::{Context, Result, anyhow};
use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use axum::response::sse::{Event, Sse};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Request, State},
    http::{HeaderMap, StatusCode, Uri, Version},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::Engine as _;
use fastmcp_rust::{
    Content, Cx, JsonRpcRequest, McpError, McpErrorCode, McpResult, NotificationSender,
    PendingRequests, RequestSender, Session, ToolHandler,
};
use fastmcp_server::{Middleware, MiddlewareDecision, Server, ServerBuilder};
use futures_util::stream::{Stream, StreamExt};
use scriptbots_core::PresetKind;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::convert::Infallible;
use tokio::sync::watch;
use tokio_stream::wrappers::IntervalStream;
use tracing::{debug, error, info, warn};
use utoipa::{IntoParams, OpenApi, ToSchema};
use utoipa_swagger_ui::SwaggerUi;

use crate::command::CommandSubmit;
use crate::control::{
    AgentScoreEntry, ApiSchemaDto, ApiVersionDto, AppliedInterventionDto, ArtifactMetadataDto,
    CheckpointBranchRequest, CheckpointBranchStatusDto, CheckpointCreateRequest,
    CheckpointMetadataDto, CheckpointRetentionDto, CommandFailureDto, CommandStatusDto,
    ConfigSnapshot, ControlError, ControlHandle, DietClassDto, EventEntry, EventKind,
    ExperimentBatchStatusDto, ExperimentComparisonDto, ExperimentComparisonFamilyDto,
    ExperimentCreateRequest, ExperimentExecutionCapacityDto, ExperimentRetryFailedRequest,
    ExperimentRunArtifactsDto, ExperimentRunRecordDto, ExperimentSummaryDto, ExperimentVariantDto,
    HydrologySnapshot, InterveneRequestBody, InterventionsPollDto, KnobEntry, KnobUpdate,
    MAX_CHECKPOINT_BRANCH_ID_BYTES, MAX_CHECKPOINT_BRANCH_KEY_BYTES,
    MAX_CHECKPOINT_BRANCH_NAME_BYTES, MAX_CHECKPOINT_BRANCH_REQUEST_BYTES,
    MAX_CHECKPOINT_BRANCH_TICKS, MAX_STEP_BATCH, MAX_STEP_BATCH_ID_BYTES, MAX_STEP_BATCH_PAGE_SIZE,
    MapApplyAgentPolicy, MapApplyRequestBody, MapGenerateRequestBody, PaginatedArtifactsResponse,
    PaginatedCheckpointBranchesResponse, PaginatedCheckpointsResponse,
    PaginatedExperimentsResponse, RemoteOwnerStatusDto, Scoreboard, SelectionModeDto,
    SelectionSnapshotDto, SelectionStateDto, SimulationStatusDto, SpeedRequest, StepBatchDto,
    StepBatchEntryDto, StepBatchPhase, StepBatchSubmissionState, parse_intervention_command,
    parse_map_artifact,
};
use crate::narrative_search::{
    NarrativeAroundQuery, NarrativeIslandCatalogDto, NarrativeIslandCatalogEntryDto,
    NarrativeIslandCatalogQuery, NarrativePopulationDto, NarrativePopulationQuery,
    NarrativePopulationTickDto, NarrativeRunCatalogDto, NarrativeRunCatalogEntryDto,
    NarrativeRunCatalogQuery, NarrativeSearchHitDto, NarrativeSearchQuery,
};
use crate::{ScenarioIdentityV0, ScenarioInterventionV1};
use scriptbots_core::{
    AgentDebugInfo, AgentDebugQuery, AgentDebugSort, ConfigAuditEntry, Position, SelectionUpdate,
    Tick, TickSummaryDto,
};
use scriptbots_runtime::channel::ChannelHostPort;
use scriptbots_runtime::remote::{REMOTE_PROTOCOL_VERSION, RemoteFrame, encode_remote_frame};
use scriptbots_runtime::remote_subscription::{
    REMOTE_MAX_REQUEST_BYTES, RemoteChannel, RemoteDeliveryWindow, RemoteFrameAck,
    RemoteSubscription, RemoteSubscriptionError, RemoteSubscriptionRequest,
};
use scriptbots_runtime::{RenderSnapshot, SnapshotWatcher};
use scriptbots_storage::StorageError;
// keep image out of servers unless needed

/// Application-owned configuration submission with exact owner revision guards.
///
/// Both receipt axes are retained so native clients can distinguish admission,
/// rejection, application, and journal commitment without inferring success.
pub type ConfigUpdateSubmit = Arc<
    dyn Fn(
            Box<scriptbots_core::ScriptBotsConfig>,
            scriptbots_runtime::HostRevisions,
        ) -> std::result::Result<scriptbots_runtime::CommandStatus, String>
        + Send
        + Sync,
>;

/// Default loopback address for the REST control surface.
pub const DEFAULT_CONTROL_REST_ADDRESS: SocketAddr =
    SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8088);
/// Default loopback address for the MCP HTTP control surface.
pub const DEFAULT_CONTROL_MCP_HTTP_ADDRESS: SocketAddr =
    SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8090);
/// Default Swagger UI route served by the REST control surface.
pub const DEFAULT_CONTROL_SWAGGER_PATH: &str = "/docs";

const CONTROL_STARTUP_TIMEOUT: Duration = Duration::from_secs(10);
const CONTROL_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);
/// Stack for every control-runtime worker and blocking thread (bd-6sgk).
const CONTROL_RUNTIME_THREAD_STACK_BYTES: usize = 32 * 1024 * 1024;
const MAX_CONTROL_WORK_REQUESTS: usize = 8;
const MAX_CONTROL_COMMAND_REQUESTS: usize = 16;
// One pair of budgets across every REST listener, WebSocket control and MCP
// tool in this process. Expensive reads cannot consume command admission.
static CONTROL_WORK_SLOTS: std::sync::LazyLock<ControlWorkSlots> = std::sync::LazyLock::new(|| {
    ControlWorkSlots::new(MAX_CONTROL_WORK_REQUESTS, MAX_CONTROL_COMMAND_REQUESTS)
});
// Synchronous FastMCP dispatch has its own bounded outer work. Tools acquire
// the shared budget above only when dispatch reaches their actual handler.
static MCP_DISPATCH_SLOTS: std::sync::LazyLock<ControlWorkSlots> = std::sync::LazyLock::new(|| {
    ControlWorkSlots::new(MAX_CONTROL_WORK_REQUESTS, MAX_CONTROL_COMMAND_REQUESTS)
});
const WS_CONTROL_PROTOCOL_VERSION: u16 = 1;
const MAX_WS_CONTROL_MESSAGE_BYTES: usize = REMOTE_MAX_REQUEST_BYTES;
const WS_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_WS_PROJECTIONS: usize = 4;
// Shared by every listener in this process. A disconnected caller cannot free a
// running projection's slot. The worker transfers its permit with successful
// output, retaining admission until the completed batch is delivered or dropped.
static WS_PROJECTION_SLOTS: std::sync::LazyLock<Arc<tokio::sync::Semaphore>> =
    std::sync::LazyLock::new(|| Arc::new(tokio::sync::Semaphore::new(MAX_WS_PROJECTIONS)));
const LAB_SESSION_HEADER: &str = "x-scriptbots-session";
const CHECKPOINT_CANVAS_SCHEMA: &str = "scriptbots.checkpoint-canvas.v1";
const CHECKPOINT_REPLAY_SCHEMA: &str = "scriptbots.checkpoint-replay.v1";
const MAX_CHECKPOINT_CANVAS_RESPONSE_BYTES: usize = 12 * 1024 * 1024;
const CHECKPOINT_CANVAS_TIMEOUT: Duration = Duration::from_secs(30);
// Reconstruction owns a separate world and can outlive a disconnected HTTP
// request. Keep its permit inside the blocking worker until encoding finishes.
static CHECKPOINT_CANVAS_SLOTS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);

/// Return the control CLI's default REST base URL from the server's socket authority.
#[must_use]
pub fn default_control_rest_base_url() -> String {
    format!("http://{DEFAULT_CONTROL_REST_ADDRESS}")
}

/// The last terminal frame actually PRESENTED to a user.
///
/// `GET /api/screenshot/ascii` used to answer by re-rasterizing terrain and food
/// into its own ≤96x48 ASCII grid — a THIRD renderer, agreeing with neither the
/// sub-cell canvas nor the flat map, and containing no panels at all. It was not a
/// low-fidelity screenshot; it was a different renderer's output wearing the
/// screenshot's name, which is the same defect `save_ascii_snapshot` had before
/// bd-2z0.14.2.6 item (1) replaced it (bd-0oro).
///
/// The buffer is published rather than a serialized string so the render path pays
/// only for a clone: ANSI/plain serialization happens in the handler, on the rare
/// request, through the SAME `terminal::export` functions the `S` key uses. One
/// serializer means the served bytes and the saved bytes cannot drift.
#[derive(Debug, Clone)]
pub struct PresentedTerminalFrame {
    /// The simulation tick the frame was drawn for.
    pub tick: u64,
    /// The exact buffer that was presented.
    pub buffer: ratatui::buffer::Buffer,
}

/// Wait-free publication slot for [`PresentedTerminalFrame`].
///
/// A shared latest-value slot: readers never block, and a request that
/// lands mid-frame gets the previous frame rather than a torn one.
pub type SharedPresentedFrame = Arc<arc_swap::ArcSwapOption<PresentedTerminalFrame>>;

/// A fresh, empty presented-frame slot.
#[must_use]
pub fn empty_presented_frame() -> SharedPresentedFrame {
    Arc::new(arc_swap::ArcSwapOption::from(None))
}

/// Configuration for the hosted control surfaces.
#[derive(Debug, Clone)]
pub struct ControlServerConfig {
    pub rest_address: SocketAddr,
    pub swagger_path: String,
    pub rest_enabled: bool,
    pub mcp_transport: McpTransportConfig,
    /// The run's scenario identity, surfaced read-only at `GET /api/scenario`.
    /// `None` only for embedded/test servers with no manifest context.
    pub scenario: Option<Arc<ScenarioIdentityV0>>,
    /// Environment parsing failures retained until the fallible launch boundary.
    #[doc(hidden)]
    pub environment_errors: Vec<String>,
    /// Shared slot the terminal frontend publishes presented frames into and
    /// `GET /api/screenshot/ascii` reads.
    ///
    /// Shared with the terminal frontend so the API serves exactly the frame
    /// that was presented, including its viewport and revision.
    pub presented_frame: SharedPresentedFrame,
    /// Optional FrankenSQLite database path for offline storage queries (narrative search).
    pub database_path: Option<PathBuf>,
    /// Records API-created checkpoints through the run's storage worker.
    pub checkpoint_writer: Option<scriptbots_storage::StorageCheckpointWriter>,
    /// Additional advertised HTTP authorities, including ports. Wildcard binds require these.
    pub allowed_authorities: Vec<String>,
    /// Additional browser origins as http(s)://host:port, without paths or credentials.
    pub allowed_origins: Vec<String>,
    /// Checkpoint file and SQL bounds; payload representations are accounted separately.
    pub checkpoint_retention_limits: scriptbots_storage::CheckpointRetentionLimits,
    /// Run-owner slots reserved across all experiment create/resume workers.
    /// This does not bound Rayon, process threads, disk bytes or operation duration.
    pub experiment_run_slots: usize,
}

impl Default for ControlServerConfig {
    fn default() -> Self {
        Self {
            rest_address: DEFAULT_CONTROL_REST_ADDRESS,
            swagger_path: DEFAULT_CONTROL_SWAGGER_PATH.to_string(),
            rest_enabled: true,
            mcp_transport: McpTransportConfig::Http {
                bind_address: DEFAULT_CONTROL_MCP_HTTP_ADDRESS,
            },
            scenario: None,
            environment_errors: Vec::new(),
            presented_frame: empty_presented_frame(),
            database_path: None,
            checkpoint_writer: None,
            allowed_authorities: Vec::new(),
            allowed_origins: Vec::new(),
            checkpoint_retention_limits: scriptbots_storage::CheckpointRetentionLimits::default(),
            experiment_run_slots: crate::experiment_runner::MAX_CONCURRENT_RUNS,
        }
    }
}

impl ControlServerConfig {
    /// Build configuration from environment variables and retain parse failures
    /// for validation at the launch/reservation boundary.
    pub fn from_env() -> Self {
        let mut config = Self::default();

        if let Some(raw) = read_control_environment(
            "SCRIPTBOTS_EXPERIMENT_RUN_SLOTS",
            &mut config.environment_errors,
        ) {
            match raw.trim().parse::<usize>() {
                Ok(slots) => config.experiment_run_slots = slots,
                Err(error) => config.environment_errors.push(format!(
                    "SCRIPTBOTS_EXPERIMENT_RUN_SLOTS={raw:?} must be a nonnegative integer fitting this target: {error}"
                )),
            }
        }

        for (name, values) in [
            (
                "SCRIPTBOTS_CONTROL_ALLOWED_AUTHORITIES",
                &mut config.allowed_authorities,
            ),
            (
                "SCRIPTBOTS_CONTROL_ALLOWED_ORIGINS",
                &mut config.allowed_origins,
            ),
        ] {
            if let Some(raw) = read_control_environment(name, &mut config.environment_errors)
                && !raw.trim().is_empty()
            {
                *values = raw
                    .split(',')
                    .map(|value| value.trim().to_owned())
                    .collect();
            }
        }

        if let Some(addr) = read_control_environment(
            "SCRIPTBOTS_CONTROL_REST_ADDR",
            &mut config.environment_errors,
        ) {
            match addr.parse::<SocketAddr>() {
                Ok(addr) => config.rest_address = addr,
                Err(error) => config.environment_errors.push(format!(
                    "SCRIPTBOTS_CONTROL_REST_ADDR={addr:?} is not a socket address: {error}"
                )),
            }
        }

        if let Some(path) = read_control_environment(
            "SCRIPTBOTS_CONTROL_SWAGGER_PATH",
            &mut config.environment_errors,
        ) {
            let sanitized = sanitize_swagger_path(&path);
            if sanitized != path {
                warn!(original = %path, sanitized = %sanitized, "sanitized swagger path");
            }
            config.swagger_path = sanitized;
        }

        if let Some(flag) = read_control_environment(
            "SCRIPTBOTS_CONTROL_REST_ENABLED",
            &mut config.environment_errors,
        ) {
            match flag.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => config.rest_enabled = true,
                "0" | "false" | "no" | "off" => config.rest_enabled = false,
                other => config.environment_errors.push(format!(
                    "SCRIPTBOTS_CONTROL_REST_ENABLED={other:?} must be one of true/false, yes/no, on/off, or 1/0"
                )),
            }
        }

        let mut http_override = None;
        if let Some(addr) = read_control_environment(
            "SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR",
            &mut config.environment_errors,
        ) {
            match parse_mcp_socket_addr(&addr) {
                Some(parsed) => http_override = Some(parsed),
                None if is_https_url(&addr) => config.environment_errors.push(format!(
                    "SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR={addr:?} requests TLS, but the ScriptBots MCP server is plaintext HTTP; use http:// or a bare socket address"
                )),
                None => config.environment_errors.push(format!(
                    "SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR={addr:?} is not a supported HTTP socket address"
                )),
            }
        }

        if let Some(raw) =
            read_control_environment("SCRIPTBOTS_CONTROL_MCP", &mut config.environment_errors)
        {
            let trimmed = raw.trim();
            match trimmed.to_ascii_lowercase().as_str() {
                "disabled" | "off" | "false" | "0" => {
                    config.mcp_transport = McpTransportConfig::Disabled;
                }
                "http" | "" => {
                    let bind_address = http_override.unwrap_or(DEFAULT_CONTROL_MCP_HTTP_ADDRESS);
                    config.mcp_transport = McpTransportConfig::Http { bind_address };
                }
                _other => {
                    if let Some(addr) = parse_mcp_socket_addr(trimmed) {
                        config.mcp_transport = McpTransportConfig::Http { bind_address: addr };
                    } else if is_https_url(trimmed) {
                        config.environment_errors.push(format!(
                            "SCRIPTBOTS_CONTROL_MCP={raw:?} requests TLS, but the ScriptBots MCP server is plaintext HTTP; use http:// or a bare socket address"
                        ));
                    } else {
                        config.environment_errors.push(format!(
                            "SCRIPTBOTS_CONTROL_MCP={raw:?} must be disabled, http, or an HTTP socket address"
                        ));
                    }
                }
            }
        } else if let Some(addr) = http_override {
            config.mcp_transport = McpTransportConfig::Http { bind_address: addr };
        }

        if let Some(db_path) =
            read_control_environment("SCRIPTBOTS_DATABASE_PATH", &mut config.environment_errors)
                .or_else(|| {
                    read_control_environment(
                        "SCRIPTBOTS_STORAGE_PATH",
                        &mut config.environment_errors,
                    )
                })
        {
            let trimmed = db_path.trim();
            if !trimmed.is_empty() {
                config.database_path = Some(PathBuf::from(trimmed));
            }
        }

        config
    }

    /// Build and validate configuration from the process environment.
    pub fn try_from_env() -> Result<Self> {
        let config = Self::from_env();
        config.validate_environment()?;
        Ok(config)
    }

    fn validate_environment(&self) -> Result<()> {
        if !self.environment_errors.is_empty() {
            return Err(anyhow!(
                "invalid control server environment: {}",
                self.environment_errors.join("; ")
            ));
        }
        for authority in &self.allowed_authorities {
            canonical_http_authority(authority, 80).ok_or_else(|| {
                anyhow!("SCRIPTBOTS_CONTROL_ALLOWED_AUTHORITIES contains a malformed authority")
            })?;
        }
        for origin in &self.allowed_origins {
            canonical_http_origin(origin).ok_or_else(|| {
                anyhow!("SCRIPTBOTS_CONTROL_ALLOWED_ORIGINS contains a malformed origin")
            })?;
        }
        let wildcard = self.rest_enabled && self.rest_address.ip().is_unspecified()
            || matches!(self.mcp_transport, McpTransportConfig::Http { bind_address } if bind_address.ip().is_unspecified());
        if wildcard && self.allowed_authorities.is_empty() {
            return Err(anyhow!(
                "wildcard control listeners require SCRIPTBOTS_CONTROL_ALLOWED_AUTHORITIES with advertised host:port values"
            ));
        }
        Ok(())
    }
}

fn canonical_http_authority(value: &str, default_port: u16) -> Option<String> {
    if value.contains('@') {
        return None;
    }
    let authority = value.parse::<axum::http::uri::Authority>().ok()?;
    let host = authority.host();
    // Authority::port() also returns None for an invalid explicit port. Read
    // its original suffix so overflow and empty ports cannot become defaults.
    let port = match authority.as_str().strip_prefix(host)? {
        "" => default_port,
        suffix => {
            let digits = suffix.strip_prefix(':')?;
            if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            digits.parse::<u16>().ok()?
        }
    };
    let bare_host = host
        .strip_prefix('[')
        .and_then(|host| host.strip_suffix(']'))
        .unwrap_or(host);
    let host = if let Ok(ip) = bare_host.parse::<IpAddr>() {
        match ip {
            IpAddr::V4(ip) => ip.to_string(),
            IpAddr::V6(ip) => format!("[{ip}]"),
        }
    } else {
        if host.len() > 253
            || host.split('.').any(|label| {
                label.is_empty()
                    || label.len() > 63
                    || !label
                        .as_bytes()
                        .first()
                        .is_some_and(u8::is_ascii_alphanumeric)
                    || !label
                        .as_bytes()
                        .last()
                        .is_some_and(u8::is_ascii_alphanumeric)
                    || !label
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            })
        {
            return None;
        }
        host.to_ascii_lowercase()
    };
    (port != 0).then(|| format!("{host}:{port}"))
}

fn canonical_http_origin(value: &str) -> Option<String> {
    let (scheme, authority) = value.split_once("://")?;
    let port = match scheme {
        "http" => 80,
        "https" => 443,
        _ => return None,
    };
    Some(format!(
        "{scheme}://{}",
        canonical_http_authority(authority, port)?
    ))
}

/// Listener-derived request targeting policy, shared by every REST and MCP HTTP route.
#[derive(Debug, Clone)]
struct ControlHttpPolicy {
    authorities: std::collections::BTreeSet<String>,
    origins: std::collections::BTreeSet<String>,
}

impl ControlHttpPolicy {
    fn for_listener(config: &ControlServerConfig, address: SocketAddr) -> Self {
        let mut authorities = config
            .allowed_authorities
            .iter()
            .filter_map(|value| canonical_http_authority(value, 80))
            .collect::<std::collections::BTreeSet<_>>();
        if !address.ip().is_unspecified() {
            authorities.insert(address.to_string());
        }
        if address.ip().is_loopback() {
            authorities.insert(format!("localhost:{}", address.port()));
        }
        let mut origins = config
            .allowed_origins
            .iter()
            .filter_map(|value| canonical_http_origin(value))
            .collect::<std::collections::BTreeSet<_>>();
        origins.extend(
            authorities
                .iter()
                .map(|authority| format!("http://{authority}")),
        );
        info!(
            address = %address,
            allowed_authorities = ?authorities,
            allowed_origins = ?origins,
            "Resolved control HTTP request targeting policy"
        );
        Self {
            authorities,
            origins,
        }
    }

    fn check(&self, headers: &HeaderMap, uri: &Uri, version: Version) -> Result<(), &'static str> {
        if headers
            .keys()
            .any(|name| name == "forwarded" || name.as_str().starts_with("x-forwarded-"))
        {
            return Err("forwarded headers require a trusted proxy boundary; none is configured");
        }
        let mut hosts = headers.get_all(axum::http::header::HOST).iter();
        let host = hosts.next();
        if hosts.next().is_some() {
            return Err("multiple Host headers are refused");
        }
        let host = match host {
            Some(value) => value.to_str().ok(),
            None if version == Version::HTTP_2 => {
                uri.authority().map(axum::http::uri::Authority::as_str)
            }
            None => None,
        }
        .and_then(|value| canonical_http_authority(value, 80))
        .ok_or("a valid Host or HTTP/2 authority is required")?;
        if !self.authorities.contains(&host) {
            return Err("request authority is not configured for this control listener");
        }
        if let Some(authority) = uri.authority()
            && (uri.scheme_str() != Some("http")
                || canonical_http_authority(authority.as_str(), 80).as_deref()
                    != Some(host.as_str()))
        {
            return Err("request target authority disagrees with Host");
        }
        let mut origins = headers.get_all(axum::http::header::ORIGIN).iter();
        if let Some(origin) = origins.next() {
            if origins.next().is_some() {
                return Err("multiple Origin headers are refused");
            }
            let origin = origin
                .to_str()
                .ok()
                .and_then(canonical_http_origin)
                .ok_or("a single valid HTTP browser Origin is required")?;
            if !self.origins.contains(&origin) {
                return Err("browser Origin is not configured for this control listener");
            }
        }
        Ok(())
    }
}

async fn enforce_control_http_policy(
    State(policy): State<ControlHttpPolicy>,
    request: Request,
    next: Next,
) -> Response {
    if let Err(reason) = policy.check(request.headers(), request.uri(), request.version()) {
        return AppError {
            status: StatusCode::FORBIDDEN,
            message: reason.to_owned(),
        }
        .into_response();
    }
    let origin = request.headers().get(axum::http::header::ORIGIN).cloned();
    let mut response = if request.method() == axum::http::Method::OPTIONS && origin.is_some() {
        let mut methods = request
            .headers()
            .get_all("access-control-request-method")
            .iter();
        let method = methods.next().and_then(|value| value.to_str().ok());
        let mut requested_headers = request
            .headers()
            .get_all("access-control-request-headers")
            .iter();
        let allowed_headers = match requested_headers.next() {
            None => true,
            Some(value) => value.to_str().is_ok_and(|headers| {
                headers.split(',').all(|name| {
                    matches!(
                        name.trim().to_ascii_lowercase().as_str(),
                        "accept" | "content-type" | "mcp-protocol-version" | LAB_SESSION_HEADER
                    )
                })
            }),
        };
        if !matches!(method, Some("GET" | "HEAD" | "POST"))
            || methods.next().is_some()
            || requested_headers.next().is_some()
            || !allowed_headers
        {
            return AppError {
                status: StatusCode::FORBIDDEN,
                message: "unsupported control HTTP preflight".to_owned(),
            }
            .into_response();
        }
        let mut response = StatusCode::NO_CONTENT.into_response();
        response.headers_mut().insert(
            axum::http::header::ACCESS_CONTROL_ALLOW_METHODS,
            axum::http::HeaderValue::from_static("GET, HEAD, POST"),
        );
        response.headers_mut().insert(
            axum::http::header::ACCESS_CONTROL_ALLOW_HEADERS,
            axum::http::HeaderValue::from_static(
                "Accept, Content-Type, Mcp-Protocol-Version, X-ScriptBots-Session",
            ),
        );
        response
    } else {
        next.run(request).await
    };
    if let Some(origin) = origin {
        response // ubs:ignore -- policy.check above admits only one configured Origin.
            .headers_mut()
            .insert(axum::http::header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
        response.headers_mut().append(
            axum::http::header::VARY,
            axum::http::HeaderValue::from_static("Origin"),
        );
    }
    response
}

/// Bind browser lab requests to the immutable owner negotiated by their stream.
/// Missing headers retain the existing CLI contract; an explicit expectation is
/// never silently ignored, and no owner request or artifact access precedes it.
fn require_lab_session(
    headers: &HeaderMap,
    session: scriptbots_runtime::HostSessionId,
) -> Result<(), AppError> {
    let mut values = headers.get_all(LAB_SESSION_HEADER).iter();
    let Some(value) = values.next() else {
        return Ok(());
    };
    if values.next().is_some() {
        return Err(AppError::bad_request(
            "X-ScriptBots-Session accepts exactly one session identity",
        ));
    }
    let expected = value
        .to_str()
        .ok()
        .and_then(|text| {
            text.parse::<u64>()
                .ok()
                .filter(|value| value.to_string() == text)
        })
        .ok_or_else(|| {
            AppError::bad_request("X-ScriptBots-Session must be a canonical u64 decimal string")
        })?;
    if expected != session.get() {
        return Err(AppError::conflict(
            "lab host session changed; reconnect to the intended owner before retrying",
        ));
    }
    Ok(())
}

async fn enforce_lab_session(
    State(session): State<scriptbots_runtime::HostSessionId>,
    request: Request,
    next: Next,
) -> Response {
    if let Err(error) = require_lab_session(request.headers(), session) {
        return error.into_response();
    }
    next.run(request).await
}

fn read_control_environment(name: &str, errors: &mut Vec<String>) -> Option<String> {
    match env::var(name) {
        Ok(value) => Some(value),
        Err(env::VarError::NotPresent) => None,
        Err(env::VarError::NotUnicode(_)) => {
            errors.push(format!("{name} is not valid Unicode"));
            None
        }
    }
}

fn sanitize_swagger_path(path: &str) -> String {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return DEFAULT_CONTROL_SWAGGER_PATH.to_string();
    }
    if trimmed.starts_with('/') {
        trimmed.to_string()
    } else {
        format!("/{trimmed}")
    }
}

fn parse_mcp_socket_addr(value: &str) -> Option<SocketAddr> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }

    if is_https_url(trimmed) {
        return None;
    }

    if let Ok(addr) = trimmed.parse::<SocketAddr>() {
        return Some(addr);
    }

    let normalized = trimmed.strip_prefix("http://").unwrap_or(trimmed);
    let host_port = normalized.split('/').next().unwrap_or(normalized);
    host_port.parse::<SocketAddr>().ok()
}

fn is_https_url(value: &str) -> bool {
    value.trim().to_ascii_lowercase().starts_with("https://")
}

fn parse_id_list(raw: &str) -> Result<Vec<u64>, AppError> {
    let mut ids = Vec::new();
    for part in raw.split(',') {
        let id_text = part.trim();
        if id_text.is_empty() {
            continue;
        }
        match id_text.parse::<u64>() {
            Ok(value) => ids.push(value),
            Err(_) => {
                return Err(AppError::bad_request(format!(
                    "unable to parse agent id '{id_text}'"
                )));
            }
        }
    }
    Ok(ids)
}

/// Supported transports for the MCP server.
#[derive(Debug, Clone)]
pub enum McpTransportConfig {
    Disabled,
    Http { bind_address: SocketAddr },
}

struct ReservedControlListener {
    address: SocketAddr,
    listener: std::net::TcpListener,
}

/// Transactional socket reservation for the REST and MCP control surfaces.
///
/// Preparing a reservation binds every enabled listener before world or
/// storage construction. Launch consumes those exact listeners, eliminating
/// check-then-bind races and partial control-plane publication.
pub struct ControlServerReservation {
    config: ControlServerConfig,
    rest: Option<ReservedControlListener>,
    mcp: Option<ReservedControlListener>,
}

impl ControlServerReservation {
    /// Attach the run's storage checkpoint writer once storage exists (after socket reservation).
    #[must_use]
    pub fn with_checkpoint_writer(
        mut self,
        writer: scriptbots_storage::StorageCheckpointWriter,
    ) -> Self {
        self.config.checkpoint_writer = Some(writer);
        self
    }

    /// Validate configuration and reserve every enabled control socket.
    pub fn prepare(config: ControlServerConfig) -> Result<Self> {
        config.validate_environment()?;

        let rest = if config.rest_enabled {
            Some(reserve_control_listener("REST", config.rest_address)?)
        } else {
            None
        };
        let mcp = match &config.mcp_transport {
            McpTransportConfig::Disabled => None,
            McpTransportConfig::Http { bind_address } => {
                Some(reserve_control_listener("MCP HTTP", *bind_address)?)
            }
        };

        Ok(Self { config, rest, mcp })
    }

    /// Launch the reserved listeners, optionally admitting Resume before clients.
    /// The owner's queue applies that initialization before any client command.
    pub fn launch(
        self,
        host: ChannelHostPort,
        start_running: bool,
    ) -> Result<(ControlRuntime, CommandSubmit)> {
        ControlRuntime::launch_reserved_with_timeout(
            host,
            self,
            CONTROL_STARTUP_TIMEOUT,
            start_running,
        )
    }

    /// Actual REST address, including the assigned port when configured with port zero.
    #[must_use]
    pub fn rest_address(&self) -> Option<SocketAddr> {
        self.rest.as_ref().map(|reserved| reserved.address)
    }

    /// Actual MCP HTTP address, including the assigned port when configured with port zero.
    #[must_use]
    pub fn mcp_http_address(&self) -> Option<SocketAddr> {
        self.mcp.as_ref().map(|reserved| reserved.address)
    }
}

fn reserve_control_listener(name: &str, address: SocketAddr) -> Result<ReservedControlListener> {
    let listener = std::net::TcpListener::bind(address)
        .with_context(|| format!("failed to reserve {name} address {address}"))?;
    listener
        .set_nonblocking(true)
        .with_context(|| format!("failed to make reserved {name} listener nonblocking"))?;
    let actual_address = listener
        .local_addr()
        .with_context(|| format!("failed to inspect reserved {name} listener"))?;
    Ok(ReservedControlListener {
        address: actual_address,
        listener,
    })
}

/// Observable lifecycle state for a running control runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ControlRuntimeStatus {
    Starting,
    Running,
    Disabled,
    Stopped,
    Failed(String),
}

/// Runtime guard for background control servers.
///
/// Shutdown is a level-triggered `watch` flag rather than `Notify`:
/// `notify_waiters` wakes only already-registered waiters, so a shutdown
/// issued before the server tasks reach their await would be lost and the
/// join below would hang forever.
pub struct ControlRuntime {
    control_handle: Option<ControlHandle>,
    /// The slot the terminal frontend publishes presented frames into, shared with
    /// the REST server so `GET /api/screenshot/ascii` serves what was displayed
    /// instead of re-rasterizing the world (bd-2z0.14.2.6).
    presented_frame: SharedPresentedFrame,
    shutdown: watch::Sender<bool>,
    thread: Option<JoinHandle<Result<()>>>,
    status: watch::Receiver<ControlRuntimeStatus>,
    #[cfg(test)]
    _dummy_status_guard: Option<watch::Sender<ControlRuntimeStatus>>,
}

enum ControlStartupSignal {
    Ready,
    Failed(String),
}

impl ControlRuntime {
    /// Spawn the control runtime and return only after every enabled listener is bound.
    pub fn launch(
        host: ChannelHostPort,
        config: ControlServerConfig,
    ) -> Result<(Self, CommandSubmit)> {
        ControlServerReservation::prepare(config)?.launch(host, false)
    }

    fn launch_reserved_with_timeout(
        host: ChannelHostPort,
        reservation: ControlServerReservation,
        startup_timeout: Duration,
        start_running: bool,
    ) -> Result<(Self, CommandSubmit)> {
        let handle = ControlHandle::new(host)
            .with_database(reservation.config.database_path.clone())
            .with_checkpoint_writer(reservation.config.checkpoint_writer.clone())
            .with_checkpoint_retention_limits(reservation.config.checkpoint_retention_limits)?
            .with_experiment_run_capacity(reservation.config.experiment_run_slots)?;
        let submit_handle = handle.clone();
        let command_submit: CommandSubmit = Arc::new(move |command| {
            match submit_handle.submit_command(command, None) {
                Ok(status)
                    if status.application_state == "admitted"
                        || status.application_state == "applied" =>
                {
                    Some(status.command_id)
                }
                Ok(status) => {
                    warn!(command_id = %status.command_id, application_state = %status.application_state, "host refused control command");
                    None
                }
                Err(error) => {
                    warn!(%error, "host control submission failed");
                    None
                }
            }
        });
        let initial_resume = start_running.then(|| command_submit.clone());
        let (shutdown, shutdown_rx) = watch::channel(false);
        let shutdown_for_thread = shutdown.clone();
        let (startup_tx, startup_rx) = mpsc::sync_channel(1);
        let (status_tx, status_rx) = watch::channel(ControlRuntimeStatus::Starting);
        let status_for_thread = status_tx.clone();
        // Taken before the reservation moves into the server thread, so the runtime
        // and the REST state hold THE SAME slot rather than two empty ones.
        let presented_frame = reservation.config.presented_frame.clone();
        let control_handle = Some(handle.clone());
        let experiment_services = Arc::clone(handle.data_services());

        let thread = thread::Builder::new()
            .name("scriptbots-control".into())
            .spawn(move || -> Result<()> {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    match tokio::runtime::Builder::new_multi_thread()
                        .thread_name("scriptbots-control-rt")
                        // Handlers open StorageReaders, which run FrankenSQLite futures synchronously
                        // on the calling thread; in debug builds that overflowed tokio's default 2 MiB
                        // and aborted the whole server on the first narrative search (bd-6sgk). Same
                        // budget as the storage worker. Also applies to spawn_blocking threads.
                        .thread_stack_size(CONTROL_RUNTIME_THREAD_STACK_BYTES)
                        .enable_all()
                        .build()
                    {
                        Ok(runtime) => runtime.block_on(run_control_servers(
                            handle,
                            reservation,
                            shutdown_for_thread,
                            shutdown_rx,
                            startup_tx,
                            status_for_thread.clone(),
                            initial_resume,
                        )),
                        Err(source) => {
                            let error = anyhow!(
                                "failed to build Tokio runtime for control servers: {source}"
                            );
                            let _ =
                                startup_tx.send(ControlStartupSignal::Failed(format!("{error:#}")));
                            Err(error)
                        }
                    }
                }))
                .unwrap_or_else(|panic| Err(anyhow!("control runtime panicked: {panic:?}")));
                // Batch workers are native threads, not Tokio children. Drain them
                // on every exit before publishing the final result, including
                // startup failures, unwinding, and the Drop/reaper paths.
                let cleanup = experiment_services
                    .shutdown_experiments()
                    .context("experiment worker shutdown failed");
                let result = match (result, cleanup) {
                    (Ok(()), cleanup) => cleanup,
                    (Err(error), Ok(())) => Err(error),
                    (Err(error), Err(cleanup)) => {
                        Err(error).context(format!("experiment cleanup also failed: {cleanup:#}"))
                    }
                };
                publish_control_runtime_result(&status_for_thread, &result);
                result
            })
            .context("failed to spawn control runtime thread")?;

        match startup_rx.recv_timeout(startup_timeout) {
            Ok(ControlStartupSignal::Ready) => Ok((
                Self {
                    control_handle,
                    presented_frame,
                    shutdown,
                    thread: Some(thread),
                    status: status_rx,
                    #[cfg(test)]
                    _dummy_status_guard: None,
                },
                command_submit,
            )),
            Ok(ControlStartupSignal::Failed(detail)) => match join_control_thread(thread) {
                Ok(()) => Err(anyhow!("control server startup failed: {detail}")),
                Err(error) => {
                    Err(error).context(format!("control server startup failed: {detail}"))
                }
            },
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = shutdown.send(true);
                handoff_control_reaper(thread);
                Err(anyhow!(
                    "control servers did not report readiness within {} ms",
                    startup_timeout.as_millis()
                ))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => match join_control_thread(thread) {
                Ok(()) => Err(anyhow!(
                    "control runtime exited before reporting startup readiness"
                )),
                Err(error) => {
                    Err(error).context("control runtime failed before reporting startup readiness")
                }
            },
        }
    }

    /// Subscribe to prompt runtime termination/failure notifications.
    #[must_use]
    pub fn subscribe_status(&self) -> watch::Receiver<ControlRuntimeStatus> {
        self.status.clone()
    }

    /// The same host-backed control client used by the live transports.
    #[must_use]
    pub fn control_handle(&self) -> Option<ControlHandle> {
        self.control_handle.clone()
    }

    /// Build a guarded configuration adapter using the live control client's identity.
    ///
    /// No adapter is available for a runtime without an owner control handle.
    #[must_use]
    pub fn config_update_submit(&self) -> Option<ConfigUpdateSubmit> {
        let handle = self.control_handle.clone()?;
        Some(Arc::new(move |config, expected| {
            handle
                .submit_config_update(config, expected)
                .map_err(|error| error.to_string())
        }))
    }

    /// The slot a frontend publishes its presented frames into.
    ///
    /// Handed out as a clone of the Arc, so the frontend writes exactly where
    /// `GET /api/screenshot/ascii` reads (bd-2z0.14.2.6).
    #[must_use]
    pub fn presented_frame_slot(&self) -> SharedPresentedFrame {
        Arc::clone(&self.presented_frame)
    }

    /// Return the latest runtime lifecycle state without blocking.
    #[must_use]
    pub fn status(&self) -> ControlRuntimeStatus {
        self.status.borrow().clone()
    }

    /// Check runtime health without blocking or trusting a stale cached status.
    pub fn health(&self) -> std::result::Result<(), String> {
        control_runtime_health(&self.status)
    }

    /// Build an owned, dependency-neutral health callback for UI runtimes.
    pub fn health_probe(
        &self,
    ) -> impl Fn() -> std::result::Result<(), String> + Clone + Send + Sync + 'static {
        let status = self.status.clone();
        move || control_runtime_health(&status)
    }

    /// Trigger a graceful shutdown and block until the background thread exits.
    pub fn shutdown(mut self) -> Result<()> {
        let _ = self.shutdown.send(true);
        if let Some(handle) = self.thread.take() {
            join_control_thread(handle)?;
        }
        Ok(())
    }
}

fn join_control_thread(handle: JoinHandle<Result<()>>) -> Result<()> {
    handle
        .join()
        .map_err(|panic| anyhow!("control thread panicked: {panic:?}"))?
        .context("control runtime terminated with an error")
}

fn publish_control_runtime_result(
    status: &watch::Sender<ControlRuntimeStatus>,
    result: &Result<()>,
) {
    if result.is_ok() && matches!(*status.borrow(), ControlRuntimeStatus::Disabled) {
        return;
    }
    let final_status = match result {
        Ok(()) => ControlRuntimeStatus::Stopped,
        Err(error) => ControlRuntimeStatus::Failed(format!("{error:#}")),
    };
    status.send_replace(final_status);
}

fn control_runtime_health(
    status: &watch::Receiver<ControlRuntimeStatus>,
) -> std::result::Result<(), String> {
    let mut probe = status.clone();
    loop {
        let cached = probe.borrow_and_update().clone();
        match &cached {
            ControlRuntimeStatus::Failed(detail) => return Err(detail.clone()),
            ControlRuntimeStatus::Stopped | ControlRuntimeStatus::Disabled => return Ok(()),
            ControlRuntimeStatus::Starting | ControlRuntimeStatus::Running => {}
        }

        match probe.has_changed() {
            Ok(true) => continue,
            Err(_) => {
                let current = probe.borrow().clone();
                if matches!(
                    current,
                    ControlRuntimeStatus::Disabled | ControlRuntimeStatus::Stopped
                ) {
                    return Ok(());
                }
                return Err(
                    "control runtime terminated without publishing final status".to_string()
                );
            }
            Ok(false) => {
                return match cached {
                    ControlRuntimeStatus::Starting => {
                        Err("control runtime is still starting".to_string())
                    }
                    ControlRuntimeStatus::Running
                    | ControlRuntimeStatus::Disabled
                    | ControlRuntimeStatus::Stopped => Ok(()),
                    ControlRuntimeStatus::Failed(_) => {
                        unreachable!("terminal statuses returned before closure inspection")
                    }
                };
            }
        }
    }
}

fn handoff_control_reaper(handle: JoinHandle<Result<()>>) {
    if let Err(source) = thread::Builder::new()
        .name("scriptbots-control-reaper".into())
        .spawn(move || {
            if let Err(error) = join_control_thread(handle) {
                error!(%error, "timed-out control runtime terminated during supervised cleanup");
            }
        })
    {
        error!(%source, "failed to spawn control runtime cleanup supervisor");
    }
}

#[cfg(test)]
impl ControlRuntime {
    /// Create a no-op runtime for tests without starting background threads.
    pub fn dummy() -> (Self, CommandSubmit) {
        let command_submit: CommandSubmit = Arc::new(|_| None);
        let (status_guard, status) = watch::channel(ControlRuntimeStatus::Running);
        let runtime = Self {
            control_handle: None,
            presented_frame: empty_presented_frame(),
            shutdown: watch::channel(false).0,
            thread: None,
            status,
            _dummy_status_guard: Some(status_guard),
        };
        (runtime, command_submit)
    }
}

impl Drop for ControlRuntime {
    fn drop(&mut self) {
        let _ = self.shutdown.send(true);
        if let Some(handle) = self.thread.take()
            && let Err(error) = join_control_thread(handle)
        {
            error!(%error, "control runtime failed during drop");
        }
    }
}

async fn run_control_servers(
    handle: ControlHandle,
    reservation: ControlServerReservation,
    shutdown_signal: watch::Sender<bool>,
    shutdown: watch::Receiver<bool>,
    startup: mpsc::SyncSender<ControlStartupSignal>,
    status: watch::Sender<ControlRuntimeStatus>,
    initial_resume: Option<CommandSubmit>,
) -> Result<()> {
    let mut servers =
        match start_control_servers(handle, reservation, shutdown.clone(), initial_resume).await {
            Ok(servers) => servers,
            Err(error) => {
                let _ = startup.send(ControlStartupSignal::Failed(format!("{error:#}")));
                return Err(error);
            }
        };

    if servers.rest.is_none() && servers.mcp.is_none() {
        status.send_replace(ControlRuntimeStatus::Disabled);
    } else {
        status.send_replace(ControlRuntimeStatus::Running);
    }
    if startup.send(ControlStartupSignal::Ready).is_err() {
        let _ = shutdown_signal.send(true);
        return servers
            .shutdown()
            .await
            .context("startup receiver disappeared before control servers were published");
    }

    servers.supervise(&shutdown_signal, shutdown, &status).await
}

struct PreparedRestServer {
    address: SocketAddr,
    listener: tokio::net::TcpListener,
    router: Router,
}

struct PreparedMcpServer {
    address: SocketAddr,
    listener: tokio::net::TcpListener,
    router: Router,
}

type ControlServerTask = tokio::task::JoinHandle<Result<()>>;
type JoinedControlServer = std::result::Result<Result<()>, tokio::task::JoinError>;

struct RunningControlServers {
    rest: Option<ControlServerTask>,
    mcp: Option<ControlServerTask>,
}

enum ControlServerExit {
    Rest(JoinedControlServer),
    Mcp(JoinedControlServer),
}

enum SupervisionOutcome {
    Shutdown,
    ServerExit(ControlServerExit),
}

impl RunningControlServers {
    async fn supervise(
        &mut self,
        shutdown_signal: &watch::Sender<bool>,
        mut shutdown: watch::Receiver<bool>,
        status: &watch::Sender<ControlRuntimeStatus>,
    ) -> Result<()> {
        // Prefer an already-observed shutdown over a simultaneous successful
        // task completion. Otherwise a normal graceful exit can be mislabeled
        // as an unexpected server death.
        let outcome = match (self.rest.as_mut(), self.mcp.as_mut()) {
            (Some(rest), Some(mcp)) => tokio::select! {
                biased;
                _ = shutdown.wait_for(|stop| *stop) => SupervisionOutcome::Shutdown,
                result = rest => SupervisionOutcome::ServerExit(ControlServerExit::Rest(result)),
                result = mcp => SupervisionOutcome::ServerExit(ControlServerExit::Mcp(result)),
            },
            (Some(rest), None) => tokio::select! {
                biased;
                _ = shutdown.wait_for(|stop| *stop) => SupervisionOutcome::Shutdown,
                result = rest => SupervisionOutcome::ServerExit(ControlServerExit::Rest(result)),
            },
            (None, Some(mcp)) => tokio::select! {
                biased;
                _ = shutdown.wait_for(|stop| *stop) => SupervisionOutcome::Shutdown,
                result = mcp => SupervisionOutcome::ServerExit(ControlServerExit::Mcp(result)),
            },
            (None, None) => {
                let _ = shutdown.wait_for(|stop| *stop).await;
                SupervisionOutcome::Shutdown
            }
        };

        match outcome {
            SupervisionOutcome::Shutdown => self.shutdown().await,
            SupervisionOutcome::ServerExit(exit) => {
                self.finish_server_exit(exit, shutdown_signal, status).await
            }
        }
    }

    async fn finish_server_exit(
        &mut self,
        exit: ControlServerExit,
        shutdown_signal: &watch::Sender<bool>,
        status: &watch::Sender<ControlRuntimeStatus>,
    ) -> Result<()> {
        let (name, result) = match exit {
            ControlServerExit::Rest(result) => {
                self.rest = None;
                ("REST", result)
            }
            ControlServerExit::Mcp(result) => {
                self.mcp = None;
                ("MCP HTTP", result)
            }
        };
        // Shutdown can arrive after select polls its first branch but before a
        // server completes. Recheck here; real task errors still fail shutdown.
        if matches!(result, Ok(Ok(()))) && *shutdown_signal.borrow() {
            return self.shutdown().await;
        }
        let primary = unexpected_server_exit(name, result);
        status.send_replace(ControlRuntimeStatus::Failed(format!("{primary:#}")));
        let _ = shutdown_signal.send(true);
        match self.shutdown().await {
            Ok(()) => Err(primary),
            Err(cleanup) => {
                Err(primary).context(format!("control sibling shutdown also failed: {cleanup:#}"))
            }
        }
    }

    async fn shutdown(&mut self) -> Result<()> {
        let rest = self.rest.take();
        let mcp = self.mcp.take();
        let (rest_result, mcp_result) = tokio::join!(
            await_control_server_shutdown("REST", rest),
            await_control_server_shutdown("MCP HTTP", mcp),
        );

        match (rest_result, mcp_result) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
            (Err(rest_error), Err(mcp_error)) => {
                Err(rest_error).context(format!("MCP HTTP shutdown also failed: {mcp_error:#}"))
            }
        }
    }
}

fn unexpected_server_exit(name: &str, result: JoinedControlServer) -> anyhow::Error {
    match result {
        Ok(Ok(())) => anyhow!("{name} control server stopped unexpectedly"),
        Ok(Err(error)) => error.context(format!("{name} control server terminated unexpectedly")),
        Err(error) => anyhow!("{name} control server task failed: {error}"),
    }
}

async fn await_control_server_shutdown(name: &str, task: Option<ControlServerTask>) -> Result<()> {
    let Some(mut task) = task else {
        return Ok(());
    };

    match tokio::time::timeout(CONTROL_SHUTDOWN_TIMEOUT, &mut task).await {
        Ok(joined) => joined
            .with_context(|| format!("{name} control server task panicked"))?
            .with_context(|| format!("{name} control server terminated with an error")),
        Err(_) => {
            task.abort();
            let _ = task.await;
            Err(anyhow!(
                "{name} control server did not stop within {} ms",
                CONTROL_SHUTDOWN_TIMEOUT.as_millis()
            ))
        }
    }
}

async fn start_control_servers(
    handle: ControlHandle,
    reservation: ControlServerReservation,
    shutdown: watch::Receiver<bool>,
    initial_resume: Option<CommandSubmit>,
) -> Result<RunningControlServers> {
    let ControlServerReservation {
        config,
        rest: reserved_rest,
        mcp: reserved_mcp,
    } = reservation;

    let prepared_rest = match reserved_rest {
        Some(reserved) => Some(prepare_rest_server(handle.clone(), &config, reserved)?),
        None => {
            info!("REST control server disabled via configuration");
            None
        }
    };

    // Every enabled socket was bound transactionally before this runtime and
    // its world existed. Build both routers before publishing either task.
    let prepared_mcp = match reserved_mcp {
        None => {
            info!("MCP control server disabled via configuration");
            None
        }
        Some(reserved) => Some(prepare_mcp_server(handle, &config, reserved).await?),
    };

    // Finish preparing both transports before changing playback. Admit startup
    // before serving clients so a later Resume cannot override their Pause.
    // The owner queue orders application after this admission acknowledgement.
    if let Some(submit) = initial_resume {
        let command_id = submit(scriptbots_core::ControlCommand::Resume)
            .ok_or_else(|| anyhow!("host did not acknowledge initial resume admission"))?;
        info!(%command_id, "initial Resume admitted before control transports start");
    }

    let rest = prepared_rest.map(|prepared| {
        let shutdown = shutdown.clone();
        tokio::spawn(async move { serve_prepared_rest_server(prepared, shutdown).await })
    });
    let mcp = prepared_mcp.map(|prepared| {
        tokio::spawn(async move { serve_prepared_mcp_server(prepared, shutdown).await })
    });

    Ok(RunningControlServers { rest, mcp })
}

#[derive(Clone)]
struct ApiState {
    handle: ControlHandle,
    scenario: Option<Arc<ScenarioIdentityV0>>,
    /// The frame the terminal frontend last presented, or empty when no terminal
    /// frontend is running. Read by `GET /api/screenshot/ascii`.
    presented_frame: SharedPresentedFrame,
}

#[derive(Debug, Serialize, ToSchema)]
struct ErrorResponse {
    message: String,
}

#[derive(Debug, Serialize, ToSchema)]
struct PresetList {
    presets: Vec<&'static str>,
}

/// Read-only view of the run's scenario identity and bootstrap policy.
#[derive(Debug, Serialize, ToSchema)]
struct ScenarioView {
    /// Stable scenario identifier (from `--scenario` or the derived default).
    id: String,
    /// Scenario schema version (`0` = derived, `1` = first-class document).
    schema_version: u16,
    /// Explicit pre-frontend warmup ticks (`0` = launch at tick zero).
    bootstrap_ticks: u64,
    /// How the founding population was seeded (app-derived recipe).
    population_recipe: String,
    /// Ordered, kind-tagged digests of every configuration layer that built this run.
    ordered_config_layer_digests: Vec<String>,
}

impl From<&ScenarioIdentityV0> for ScenarioView {
    fn from(scenario: &ScenarioIdentityV0) -> Self {
        Self {
            id: scenario.id.clone(),
            schema_version: scenario.schema_version,
            bootstrap_ticks: scenario.bootstrap_ticks,
            population_recipe: scenario.population_recipe.clone(),
            ordered_config_layer_digests: scenario.ordered_config_layer_digests.clone(),
        }
    }
}

#[derive(Debug, Deserialize, ToSchema)]
struct PresetApplyRequest {
    name: String,
}

#[derive(Debug, Serialize, ToSchema)]
struct AgentDebugResponse {
    agents: Vec<AgentDebugEntryDto>,
}

#[derive(Debug, Serialize, ToSchema)]
struct AgentDebugEntryDto {
    agent_id: u64,
    selection: SelectionStateDto,
    position: PositionDto,
    energy: f32,
    health: f32,
    age: u32,
    generation: u32,
    herbivore_tendency: f32,
    diet: DietClassDto,
    brain_kind: Option<String>,
    brain_key: Option<u64>,
    mutation_primary: f32,
    mutation_secondary: f32,
    indicator_intensity: f32,
    indicator_color: [f32; 3],
}

impl From<AgentDebugInfo> for AgentDebugEntryDto {
    fn from(info: AgentDebugInfo) -> Self {
        Self {
            agent_id: info.agent_id,
            selection: info.selection.into(),
            position: PositionDto::from(info.position),
            energy: info.energy,
            health: info.health,
            age: info.age,
            generation: info.generation,
            herbivore_tendency: info.herbivore_tendency,
            diet: DietClassDto::from(info.diet),
            brain_kind: info.brain_kind,
            brain_key: info.brain_key,
            mutation_primary: info.mutation_primary,
            mutation_secondary: info.mutation_secondary,
            indicator_intensity: info.indicator.intensity,
            indicator_color: info.indicator.color,
        }
    }
}

#[derive(Debug, Serialize, Deserialize, ToSchema)]
struct PositionDto {
    x: f32,
    y: f32,
}

impl From<Position> for PositionDto {
    fn from(value: Position) -> Self {
        Self {
            x: value.x,
            y: value.y,
        }
    }
}

#[derive(Debug, Deserialize, ToSchema, Default)]
struct AgentDebugQueryParams {
    #[serde(default)]
    ids: Option<String>,
    #[serde(default)]
    diet: Option<DietClassDto>,
    #[serde(default)]
    selection: Option<SelectionStateDto>,
    #[serde(default)]
    brain: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    sort: Option<String>,
}

#[derive(Debug, Deserialize, ToSchema)]
struct SelectionUpdateRequestBody {
    mode: SelectionModeDto,
    #[serde(default)]
    agent_ids: Vec<u64>,
    #[serde(default)]
    state: Option<SelectionStateDto>,
}

impl From<SelectionUpdateRequestBody> for SelectionUpdate {
    fn from(value: SelectionUpdateRequestBody) -> Self {
        SelectionUpdate {
            mode: value.mode.into(),
            agent_ids: value.agent_ids,
            state: value.state.unwrap_or_default().into(),
        }
    }
}

#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct ConfigPatchRequest {
    #[schema(value_type = Object, nullable = false)]
    pub patch: Value,
}

#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct KnobApplyRequest {
    pub updates: Vec<KnobUpdate>,
}

#[derive(Debug, Serialize, ToSchema)]
struct ConfigAuditEntryView {
    tick: u64,
    patch: Value,
}

impl From<ConfigAuditEntry> for ConfigAuditEntryView {
    fn from(entry: ConfigAuditEntry) -> Self {
        Self {
            tick: entry.tick,
            patch: entry.patch,
        }
    }
}

#[derive(Debug, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct StepRequestBody {
    #[serde(default = "default_step_count")]
    #[schema(minimum = 1, maximum = 1)]
    pub count: u64,
}

const SINGLE_STEP_REQUIRED_MESSAGE: &str = "count > 1 requires a retained step batch: reserve with /api/control/step-batches, retain its batch_id, then advance that exact identity";

fn default_step_count() -> u64 {
    1
}

fn parse_step_count(bytes: &[u8]) -> Result<u64, AppError> {
    let Some(first) = bytes.iter().find(|byte| !byte.is_ascii_whitespace()) else {
        return Ok(default_step_count());
    };
    // Serde accepts sequences for structs, so `[]` otherwise becomes the
    // default one-step request. Only an empty body or a JSON object is valid.
    if *first != b'{' {
        return Err(AppError::bad_request(
            "invalid step request payload: expected a JSON object",
        ));
    }
    // Decode the original object so duplicate fields cannot collapse in Value.
    let body: StepRequestBody = serde_json::from_slice(bytes)
        .map_err(|error| AppError::bad_request(format!("invalid step request payload: {error}")))?;
    if body.count > 1 {
        return Err(AppError::bad_request(SINGLE_STEP_REQUIRED_MESSAGE));
    }
    Ok(body.count)
}

/// Reserve a bounded, process-scoped batch before admitting any scientific step.
#[derive(Debug, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct CreateStepBatchRequestBody {
    pub count: u64,
    #[serde(default)]
    pub idempotency_key: Option<String>,
}

#[derive(Debug, Deserialize, IntoParams, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct StepBatchPageQuery {
    #[serde(default)]
    pub offset: u64,
    #[serde(default = "default_step_batch_page_limit")]
    pub limit: usize,
}

const fn default_step_batch_page_limit() -> usize {
    MAX_STEP_BATCH_PAGE_SIZE
}

#[derive(Debug, Deserialize, ToSchema)]
pub struct SpeedRequestBody {
    pub speed: f32,
}

/// Fills empty OpenAPI response descriptions so the emitted 3.1 document keeps the
/// required `Response.description`. utoipa 6 omits an empty description
/// (`utoipa::openapi::response`: `skip_serializing_if = "String::is_empty"`); this
/// fills each empty one with the HTTP reason phrase and never overwrites a
/// non-empty description.
struct FillEmptyResponseDescriptions;

impl FillEmptyResponseDescriptions {
    fn reason(code: &str) -> String {
        if code == "default" {
            return "Default response".to_string();
        }
        code.parse::<u16>()
            .ok()
            .and_then(|c| axum::http::StatusCode::from_u16(c).ok())
            .and_then(|status| status.canonical_reason())
            .unwrap_or("Response")
            .to_string()
    }

    fn fill(
        responses: &mut std::collections::BTreeMap<
            String,
            utoipa::openapi::RefOr<utoipa::openapi::Response>,
        >,
    ) {
        for (code, response) in responses.iter_mut() {
            if let utoipa::openapi::RefOr::T(response) = response
                && response.description.is_empty()
            {
                response.description = Self::reason(code);
            }
        }
    }
}

impl utoipa::Modify for FillEmptyResponseDescriptions {
    fn modify(&self, openapi: &mut utoipa::openapi::OpenApi) {
        for item in openapi.paths.paths.values_mut() {
            let operations = [
                item.get.as_mut(),
                item.put.as_mut(),
                item.post.as_mut(),
                item.delete.as_mut(),
                item.options.as_mut(),
                item.head.as_mut(),
                item.patch.as_mut(),
                item.trace.as_mut(),
            ];
            for operation in operations.into_iter().flatten() {
                Self::fill(&mut operation.responses.responses);
            }
            for operation in item.additional_operations.values_mut() {
                Self::fill(&mut operation.responses.responses);
            }
        }
        if let Some(components) = openapi.components.as_mut() {
            Self::fill(&mut components.responses);
        }
    }
}

#[derive(OpenApi)]
#[openapi(
    modifiers(&FillEmptyResponseDescriptions),
    paths(
        get_knobs,
        get_config,
        patch_config,
        apply_updates,
        get_latest_tick_summary,
        get_hydrology_snapshot,
        stream_ticks_sse,
        stream_ticks_ws,
        stream_ticks_ndjson,
        screenshot_ascii,
        screenshot_png,
        get_events_tail,
        get_narrative_search,
        get_narrative_around,
        get_narrative_runs,
        get_narrative_islands,
        get_narrative_population,
        get_scoreboard,
        get_agents_debug,
        get_agent_inspection,
        get_brain_activity,
        get_genome_inspection,
        get_config_audit,
        get_scenario,
        list_presets,
        apply_preset,
        post_selection,
        post_pause,
        post_resume,
        post_step,
        post_speed,
        post_control_pause,
        post_control_resume,
        post_control_step,
        post_control_speed,
        post_control_shutdown,
        get_control_status,
        post_step_batch,
        post_step_batch_advance,
        get_step_batch,
        get_status,
        get_v1_owner_status,
        get_selection,
        get_interventions,
        post_map_generate,
        post_map_apply,
        post_control_intervene,
        post_browser_intervention,
        get_browser_intervention_status,
        get_browser_intervention_history,
        get_version,
        get_v1_version,
        get_schema,
        get_v1_schema,
        post_v1_experiments,
        get_v1_experiments,
        get_v1_experiment_by_id,
        get_v1_experiment_run_artifacts,
        post_v1_experiment_compare,
        post_v1_experiment_compare_family,
        post_v1_experiment_cancel,
        post_v1_experiment_resume,
        post_v1_experiment_retry_failed,
        post_v1_checkpoints,
        get_v1_checkpoints,
        get_v1_checkpoint_by_id,
        get_v1_checkpoint_archive,
        post_v1_checkpoint_archive_branch,
        get_v1_checkpoint_canvas,
        get_v1_checkpoint_replay,
        get_v1_checkpoint_replay_package,
        post_v1_replay_package,
        get_v1_replay_source,
        post_v1_checkpoint_branches,
        get_v1_checkpoint_branches,
        get_v1_checkpoint_branch,
        get_v1_checkpoint_branch_artifacts,
        post_v1_checkpoint_branch_cancel,
        get_v1_artifacts,
        get_v1_artifact_by_id,
        get_v1_artifact_download
    ),
    components(
        schemas(
            KnobEntry,
            KnobUpdate,
            ConfigSnapshot,
            ConfigPatchRequest,
            KnobApplyRequest,
            ConfigAuditEntryView,
            ScenarioView,
            PresetList,
            PresetApplyRequest,
            ErrorResponse,
            TerminalScreenshotFormat,
            EventEntry,
            NarrativeSearchHitDto,
            NarrativeRunCatalogDto,
            NarrativeRunCatalogEntryDto,
            NarrativeIslandCatalogDto,
            NarrativeIslandCatalogEntryDto,
            NarrativePopulationDto,
            NarrativePopulationTickDto,
            EventKind,
            DietClassDto,
            SelectionStateDto,
            SelectionModeDto,
            SelectionSnapshotDto,
            AppliedInterventionDto,
            InterventionsPollDto,
            AgentScoreEntry,
            Scoreboard,
            HydrologySnapshot,
            AgentDebugResponse,
            AgentDebugEntryDto,
            PositionDto,
            SelectionUpdateRequestBody,
            CommandFailureDto,
            CommandStatusDto,
            StepBatchDto,
            StepBatchEntryDto,
            StepBatchPhase,
            StepBatchSubmissionState,
            CreateStepBatchRequestBody,
            StepBatchPageQuery,
            StepRequestBody,
            SpeedRequestBody,
            SimulationStatusDto,
            RemoteOwnerStatusDto,
            MapGenerateRequestBody,
            MapApplyRequestBody,
            MapApplyAgentPolicy,
            InterveneRequestBody,
            ApiVersionDto,
            ApiSchemaDto,
            ScenarioInterventionV1,
            ExperimentVariantDto,
            ExperimentCreateRequest,
            ExperimentRetryFailedRequest,
            ExperimentRunRecordDto,
            ExperimentRunArtifactsDto,
            ExperimentBatchStatusDto,
            ExperimentComparisonRequest,
            ExperimentComparisonDto,
            ExperimentComparisonFamilyRequest,
            ExperimentComparisonFamilyDto,
            ExperimentExecutionCapacityDto,
            ExperimentSummaryDto,
            CheckpointCreateRequest,
            CheckpointMetadataDto,
            CheckpointArchiveResponse,
            CheckpointArchiveMetadata,
            CheckpointArchiveElite,
            CheckpointArchiveSelection,
            CheckpointArchiveSource,
            CheckpointArchiveBranchRequest,
            CheckpointCanvasResponse,
            CheckpointReplayResponse,
            CheckpointReplayVerification,
            CheckpointRetentionDto,
            CheckpointBranchRequest,
            CheckpointBranchStatusDto,
            PaginatedCheckpointBranchesResponse,
            ArtifactMetadataDto,
            PaginatedExperimentsResponse,
            PaginatedCheckpointsResponse,
            PaginatedArtifactsResponse
        )
    ),
    info(title = "ScriptBots Control API", version = "0.0.0", description = "HTTP requests require the bound listener's IP/localhost authority or SCRIPTBOTS_CONTROL_ALLOWED_AUTHORITIES. Browser Origin must match a configured authority or SCRIPTBOTS_CONTROL_ALLOWED_ORIGINS. CLI clients may omit Origin. Checkpoint, experiment and artifact routes accept an optional X-ScriptBots-Session header containing the exact canonical decimal host session negotiated by the remote stream; mismatches are refused before any action. Forwarded headers are refused; this targeting policy does not authenticate callers."),
    tags(
        (name = "control", description = "Runtime configuration controls"),
        (name = "map", description = "Procedural map generation and application controls"),
        (name = "system", description = "System metadata and schema discovery"),
        (name = "experiments", description = "Batch experiments lifecycle controls"),
        (name = "checkpoints", description = "Simulation checkpoint operations"),
        (name = "artifacts", description = "Discoverable run artifacts and bundle downloads")
    )
)]
struct ApiDoc;

#[derive(Debug)]
struct AppError {
    status: StatusCode,
    message: String,
}

impl AppError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: message.into(),
        }
    }

    /// The request was well-formed but the process cannot satisfy it in its current
    /// mode — distinct from `bad_request` (the caller's fault) and `not_found` (the
    /// resource does not exist). Used by `/api/screenshot/ascii` when no terminal
    /// frontend has presented a frame.
    fn conflict(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            message: message.into(),
        }
    }

    fn payload_too_large(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            message: message.into(),
        }
    }

    fn service_unavailable(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }
}

/// Refuse a non-empty raw request body unless it is declared as JSON.
///
/// Handlers that accept an optional body read raw bytes instead of `Json<T>`, which skips
/// axum's `Content-Type` check. Without this, any web page could drive the loopback control
/// server with a CORS-"simple" `text/plain` POST that needs no preflight.
fn require_json_content_type(headers: &HeaderMap, bytes: &[u8]) -> Result<(), AppError> {
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(());
    }
    let is_json = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|mime| {
            let mime = mime.trim().to_ascii_lowercase();
            mime == "application/json"
                || (mime.starts_with("application/") && mime.ends_with("+json"))
        });
    if is_json {
        Ok(())
    } else {
        Err(AppError {
            status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
            message: "request body must be sent with Content-Type: application/json".to_owned(),
        })
    }
}

impl From<ControlError> for AppError {
    fn from(err: ControlError) -> Self {
        match err {
            ControlError::ExperimentShuttingDown => {
                Self::service_unavailable(ControlError::ExperimentShuttingDown.to_string())
            }
            ControlError::ExperimentWorkerFailed(message) => Self::internal(message),
            capacity @ (ControlError::ExperimentCapacity(_)
            | ControlError::StepBatchCapacity(_)) => {
                Self::service_unavailable(capacity.to_string())
            }
            busy @ ControlError::ExperimentComparisonBusy => {
                Self::service_unavailable(busy.to_string())
            }
            ControlError::CheckpointCapacity(message) => Self {
                status: StatusCode::INSUFFICIENT_STORAGE,
                message,
            },
            ControlError::CheckpointRetentionUnavailable(message) => {
                Self::service_unavailable(message)
            }
            ControlError::NotFound(msg) => Self::not_found(msg),
            ControlError::BadRequest(msg) => Self::bad_request(msg),
            ControlError::PayloadTooLarge(msg) => Self::payload_too_large(msg),
            ControlError::Conflict(msg) => Self::conflict(msg),
            ControlError::UnknownPath(path) => {
                Self::bad_request(format!("unknown knob path: {path}"))
            }
            ControlError::InvalidPatch(msg) => Self::bad_request(msg),
            ControlError::Serialization(msg) => Self::internal(msg),
            ControlError::Lock => Self::service_unavailable("world state is currently unavailable"),
            ControlError::Host(
                error @ scriptbots_runtime::HostAccessError::CommandIdCollision { .. },
            ) => Self::conflict(error.to_string()),
            ControlError::Host(error) => Self::service_unavailable(error.to_string()),
            ControlError::CommandQueueFull => {
                Self::service_unavailable("command queue is full; retry shortly")
            }
            ControlError::CommandQueueClosed => {
                Self::service_unavailable("command queue is closed")
            }
            ControlError::NarrativeSearch(err) => match err {
                crate::narrative_search::NarrativeSearchError::StorageUnavailable(msg) => {
                    Self::service_unavailable(msg)
                }
                crate::narrative_search::NarrativeSearchError::Storage(err) => {
                    Self::internal(err.to_string())
                }
                error
                @ crate::narrative_search::NarrativeSearchError::CatalogResponseTooLarge {
                    ..
                } => Self::service_unavailable(error.to_string()),
                crate::narrative_search::NarrativeSearchError::CatalogEncoding(message)
                | crate::narrative_search::NarrativeSearchError::InvalidIslandCatalogResponse(
                    message,
                )
                | crate::narrative_search::NarrativeSearchError::InvalidPopulationResponse(
                    message,
                ) => Self::internal(message),
                other => Self::bad_request(other.to_string()),
            },
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let body = Json(ErrorResponse {
            message: self.message.clone(),
        });
        (self.status, body).into_response()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ControlWorkLane {
    Work,
    Command,
}

struct ControlWorkSlots {
    work: Arc<tokio::sync::Semaphore>,
    commands: Arc<tokio::sync::Semaphore>,
}

impl ControlWorkSlots {
    fn new(work: usize, commands: usize) -> Self {
        Self {
            work: Arc::new(tokio::sync::Semaphore::new(work)),
            commands: Arc::new(tokio::sync::Semaphore::new(commands)),
        }
    }

    fn try_admit(
        &self,
        lane: ControlWorkLane,
    ) -> Result<tokio::sync::OwnedSemaphorePermit, AppError> {
        let (slots, description) = match lane {
            ControlWorkLane::Work => (&self.work, "query/work"),
            ControlWorkLane::Command => (&self.commands, "command/status"),
        };
        Arc::clone(slots).try_acquire_owned().map_err(|_| {
            AppError::service_unavailable(format!(
                "{description} request capacity is exhausted; no operation was started; retry with the same request identity after current work completes"
            ))
        })
    }

    /// Refuse excess work before it can enter Tokio's unbounded blocking queue.
    /// A cancelled queued job is aborted; a running job retains admission until
    /// its closure exits, including after the requesting connection disappears.
    async fn run<T, F>(&self, lane: ControlWorkLane, operation: F) -> Result<T, AppError>
    where
        F: FnOnce() -> Result<T, ControlError> + Send + 'static,
        T: Send + 'static,
    {
        let permit = self.try_admit(lane)?;
        let mut task = AbortOnDrop(tokio::task::spawn_blocking(move || {
            let _permit = permit;
            operation()
        }));
        (&mut task.0)
            .await
            .map_err(|join_error| {
                AppError::internal(format!("control operation task failed: {join_error}"))
            })?
            .map_err(AppError::from)
    }
}

/// Run bounded waiting or CPU-heavy work without parking an async worker.
/// Lane selection belongs to the statically registered handler, never a client
/// priority field. Immutable publication fast paths need neither lane.
async fn run_control<T, F>(lane: ControlWorkLane, operation: F) -> Result<T, AppError>
where
    F: FnOnce() -> Result<T, ControlError> + Send + 'static,
    T: Send + 'static,
{
    CONTROL_WORK_SLOTS.run(lane, operation).await
}

async fn read_latest_tick_summary(
    handle: ControlHandle,
) -> Result<scriptbots_core::TickSummary, AppError> {
    let summary = {
        let snapshot = handle.read_snapshot().map_err(AppError::from)?;
        snapshot
            .completed_summary
            .clone()
            .or_else(|| snapshot.summary_history.last().cloned())
    };
    if let Some(summary) = summary {
        return Ok(summary);
    }
    // Before the first completed tick, the fallback computes max_age by
    // scanning the published population. Keep that work off async workers.
    run_control(ControlWorkLane::Work, move || handle.latest_summary()).await
}

#[utoipa::path(
    get,
    path = "/api/knobs",
    tag = "control",
    responses((status = 200, body = [KnobEntry]))
)]
async fn get_knobs(State(state): State<ApiState>) -> Result<Json<Vec<KnobEntry>>, AppError> {
    let mut knobs = run_control(ControlWorkLane::Work, move || state.handle.list_knobs()).await?;
    knobs.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(Json(knobs))
}

#[utoipa::path(
    get,
    path = "/api/config",
    tag = "control",
    responses((status = 200, body = ConfigSnapshot))
)]
async fn get_config(State(state): State<ApiState>) -> Result<Json<ConfigSnapshot>, AppError> {
    let snapshot = run_control(ControlWorkLane::Work, move || state.handle.snapshot()).await?;
    Ok(Json(snapshot))
}

/// Return the latest tick summary as JSON.
#[utoipa::path(
    get,
    path = "/api/ticks/latest",
    tag = "control",
    responses((status = 200, description = "Latest tick summary"))
)]
async fn get_latest_tick_summary(
    State(state): State<ApiState>,
) -> Result<Json<TickSummaryDto>, AppError> {
    let summary = read_latest_tick_summary(state.handle).await?;
    Ok(Json(summary.into()))
}

#[utoipa::path(
    get,
    path = "/api/hydrology",
    tag = "control",
    responses(
        (status = 200, body = HydrologySnapshot),
        (status = 404, description = "Hydrology state unavailable")
    )
)]
async fn get_hydrology_snapshot(
    State(state): State<ApiState>,
) -> Result<Json<HydrologySnapshot>, AppError> {
    match run_control(ControlWorkLane::Work, move || {
        state.handle.hydrology_snapshot()
    })
    .await?
    {
        Some(snapshot) => Ok(Json(snapshot)),
        None => Err(AppError::not_found("hydrology state unavailable")),
    }
}

#[derive(Debug, Default, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamResumeQuery {
    after_tick: Option<u64>,
    after_revision: Option<u64>,
    session_id: Option<u64>,
}

impl StreamResumeQuery {
    fn with_sse_cursor(mut self, headers: &HeaderMap) -> Result<Self, AppError> {
        self.validate()?;
        // EventSource reconnects with its original URL. Its last consumed
        // publication must supersede that URL's bootstrap after_revision=0.
        // The existing explicit after_tick override remains tick-only.
        if self.after_tick.is_none()
            && let Some(value) = headers.get("last-event-id")
        {
            let value = value.to_str().map_err(|_| {
                AppError::bad_request("Last-Event-ID must be a tick or pub:session:revision cursor")
            })?;
            if let Some(cursor) = value.strip_prefix("pub:") {
                let (session, revision) = cursor.split_once(':').ok_or_else(|| {
                    AppError::bad_request("publication cursor must be pub:session:revision")
                })?;
                let session = parse_tick_stream_cursor(session)?;
                if self.session_id.is_some_and(|expected| expected != session) {
                    return Err(AppError::bad_request(
                        "session_id conflicts with Last-Event-ID",
                    ));
                }
                self.session_id = Some(session);
                self.after_revision = Some(parse_tick_stream_cursor(revision)?);
            } else {
                if self.after_revision.is_some() {
                    return Err(AppError::bad_request(
                        "publication mode requires a pub:session:revision Last-Event-ID",
                    ));
                }
                self.after_tick = Some(parse_tick_stream_cursor(value)?);
            }
        }
        self.validate()?;
        Ok(self)
    }

    fn validate(&self) -> Result<(), AppError> {
        if self.after_tick.is_some() && self.after_revision.is_some() {
            return Err(AppError::bad_request(
                "after_tick and after_revision select different stream modes; supply only one",
            ));
        }
        if self.session_id.is_some() && self.after_revision.is_none() {
            return Err(AppError::bad_request(
                "session_id requires an after_revision cursor",
            ));
        }
        if self.session_id == Some(0) {
            return Err(AppError::bad_request("session_id must be nonzero"));
        }
        Ok(())
    }

    fn publication_subscription(
        &self,
        snapshot: &RenderSnapshot,
    ) -> Result<Option<RemoteSubscription>, AppError> {
        self.validate()?;
        let Some(revision) = self.after_revision else {
            return Ok(None);
        };
        let request = RemoteSubscriptionRequest {
            protocol_version:
                scriptbots_runtime::remote_subscription::REMOTE_SUBSCRIPTION_PROTOCOL_VERSION,
            request_id: None,
            command: "subscribe".to_owned(),
            channels: vec![RemoteChannel::Telemetry],
            max_fps: 4,
            resume: Some(
                scriptbots_runtime::remote_subscription::RemoteResumeRequest {
                    session_id: self
                        .session_id
                        .unwrap_or(snapshot.session_id.get())
                        .to_string(),
                    after_revision: Some(revision.to_string()),
                    after_event: None,
                },
            ),
        };
        RemoteSubscription::new(&request, snapshot)
            .map(Some)
            .map_err(remote_subscription_error)
    }
}

fn parse_tick_stream_cursor(value: &str) -> Result<u64, AppError> {
    let parsed = value.parse::<u64>().map_err(|_| {
        AppError::bad_request("stream cursors must be canonical unsigned decimal integers")
    })?;
    if parsed.to_string() != value {
        return Err(AppError::bad_request(
            "stream cursors must be canonical unsigned decimal integers",
        ));
    }
    Ok(parsed)
}

struct TickPublicationMessage {
    event: &'static str,
    id: Option<String>,
    data: String,
}

impl TickPublicationMessage {
    fn error(error: AppError) -> Self {
        Self {
            event: "error",
            id: None,
            data: json!({
                "type": "error", "status": error.status.as_u16(), "message": error.message,
            })
            .to_string(),
        }
    }

    fn into_sse(self) -> Result<Event, Infallible> {
        let mut event = Event::default().event(self.event).data(self.data);
        if let Some(id) = self.id {
            event = event.id(id);
        }
        Ok(event)
    }

    fn into_ndjson(self) -> Result<axum::body::Bytes, Infallible> {
        Ok(axum::body::Bytes::from(format!("{}\n", self.data)))
    }
}

fn poll_tick_publication(
    snapshot: &RenderSnapshot,
    subscription: &mut RemoteSubscription,
) -> Result<Option<TickPublicationMessage>, AppError> {
    let Some(frame) = subscription
        .next_frame(RemoteChannel::Telemetry, snapshot)
        .map_err(remote_subscription_error)?
    else {
        return Ok(None);
    };
    let scriptbots_runtime::remote::RemoteFramePayload::Telemetry(summary) = &frame.payload else {
        return Err(AppError::internal(
            "tick publication returned a non-telemetry frame",
        ));
    };
    let identity = frame.identity;
    let data = json!({
        "schema": "scriptbots.tick-publication.v1",
        "session_id": identity.session_id.to_string(),
        "publication_revision": identity.publication_revision.to_string(),
        "scientific_revision": identity.scientific_revision.to_string(),
        "control_revision": identity.control_revision.to_string(),
        "config_revision": identity.config_revision.to_string(),
        "coalesced_publications": frame.coalesced_publications,
        "playback": frame.playback,
        "lifecycle": snapshot.lifecycle,
        "health": snapshot.health,
        "summary": summary,
    })
    .to_string();
    subscription
        .delivered(&frame)
        .map_err(remote_subscription_error)?;
    Ok(Some(TickPublicationMessage {
        event: "publication",
        id: Some(format!(
            "pub:{}:{}",
            identity.session_id, identity.publication_revision
        )),
        data,
    }))
}

fn tick_publication_stream(
    handle: ControlHandle,
    subscription: RemoteSubscription,
) -> impl Stream<Item = TickPublicationMessage> {
    let mut interval = tokio::time::interval(Duration::from_millis(250));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    futures_util::stream::unfold(Some((handle, subscription, interval)), |state| async move {
        let (handle, mut subscription, mut interval) = state?;
        interval.tick().await;
        let reader = handle.clone();
        // The initial summary can scan the population; keep it, serialization,
        // and protocol validation off the async worker. A slow reader retains
        // only this one prepared publication, never a per-tick outbound queue.
        let result = run_control(ControlWorkLane::Work, move || {
            let result = reader
                .read_snapshot()
                .map_err(AppError::from)
                .and_then(|snapshot| poll_tick_publication(&snapshot, &mut subscription));
            Ok((subscription, result))
        })
        .await;
        match result {
            Ok((subscription, Ok(message))) => Some((
                message.into_iter().collect::<Vec<_>>(),
                Some((handle, subscription, interval)),
            )),
            Ok((_, Err(error))) => Some((vec![TickPublicationMessage::error(error)], None)),
            Err(error) => Some((vec![TickPublicationMessage::error(error)], None)),
        }
    })
    .flat_map(futures_util::stream::iter)
}

fn current_tick_summary_from_snapshot(snapshot: &RenderSnapshot) -> scriptbots_core::TickSummary {
    snapshot
        .completed_summary
        .clone()
        .or_else(|| snapshot.summary_history.last().cloned())
        .unwrap_or_else(|| scriptbots_core::TickSummary {
            tick: Tick(snapshot.world.tick),
            agent_count: snapshot.world.agents.len(),
            births: snapshot.world.summary.births,
            deaths: snapshot.world.summary.deaths,
            total_energy: snapshot.world.summary.total_energy,
            average_energy: snapshot.world.summary.average_energy,
            average_health: snapshot.world.summary.average_health,
            max_age: snapshot
                .world
                .agents
                .iter()
                .map(|agent| agent.age)
                .max()
                .unwrap_or(0),
            spike_hits: 0,
        })
}

fn tick_history_messages(
    snapshot: &RenderSnapshot,
    after_tick: Option<u64>,
) -> Vec<TickPublicationMessage> {
    let current = current_tick_summary_from_snapshot(snapshot);
    let current_tick = current.tick.0;
    let mut messages = Vec::new();
    let summary_message = |summary: &scriptbots_core::TickSummary| TickPublicationMessage {
        event: "tick",
        id: Some(summary.tick.0.to_string()),
        data: json!(TickSummaryDto::from(summary.clone())).to_string(),
    };
    let Some(last) = after_tick else {
        messages.push(summary_message(&current));
        return messages;
    };
    if last > current_tick {
        messages.push(TickPublicationMessage {
            event: "gap",
            // Only receiving the following summary advances the client cursor.
            id: None,
            data: json!({
                "gap": true, "resumed_from": last, "current": current_tick,
                "reason": "world_reset_or_future_cursor",
            })
            .to_string(),
        });
        messages.push(summary_message(&current));
        return messages;
    }
    if last == current_tick {
        return messages;
    }

    let mut previous = last;
    for summary in snapshot
        .summary_history
        .iter()
        .filter(|summary| summary.tick.0 > last && summary.tick.0 < current_tick)
        .chain(std::iter::once(&current))
    {
        if summary.tick.0.saturating_sub(previous) > 1 {
            messages.push(TickPublicationMessage {
                event: "gap",
                id: Some(previous.to_string()),
                data: json!({
                    "gap": true, "resumed_from": previous,
                    "first_missing": previous + 1, "last_missing": summary.tick.0 - 1,
                    "earliest_retained": summary.tick.0, "current": current_tick,
                })
                .to_string(),
            });
        }
        messages.push(summary_message(summary));
        previous = summary.tick.0;
    }
    messages
}

fn poll_tick_summaries(
    handle: &ControlHandle,
    last_sent_tick: &std::sync::atomic::AtomicU64,
    has_filter: &std::sync::atomic::AtomicBool,
) -> Vec<TickPublicationMessage> {
    let snapshot = match handle.read_snapshot() {
        Ok(snapshot) => snapshot,
        Err(_) => return Vec::new(),
    };
    let after_tick = has_filter
        .load(std::sync::atomic::Ordering::Relaxed)
        .then(|| last_sent_tick.load(std::sync::atomic::Ordering::Relaxed));
    let messages = tick_history_messages(&snapshot, after_tick);
    if let Some(id) = messages.last().and_then(|message| message.id.as_deref())
        && let Ok(tick) = id.parse()
    {
        last_sent_tick.store(tick, std::sync::atomic::Ordering::Relaxed);
        has_filter.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    messages
}

fn poll_tick_summaries_for_sse(
    handle: &ControlHandle,
    last_sent_tick: &std::sync::atomic::AtomicU64,
    has_filter: &std::sync::atomic::AtomicBool,
) -> Vec<Result<Event, Infallible>> {
    poll_tick_summaries(handle, last_sent_tick, has_filter)
        .into_iter()
        .map(TickPublicationMessage::into_sse)
        .collect()
}

fn poll_tick_summaries_for_ndjson(
    handle: &ControlHandle,
    last_sent_tick: &std::sync::atomic::AtomicU64,
    has_filter: &std::sync::atomic::AtomicBool,
) -> Vec<Result<axum::body::Bytes, Infallible>> {
    poll_tick_summaries(handle, last_sent_tick, has_filter)
        .into_iter()
        .map(TickPublicationMessage::into_ndjson)
        .collect()
}

/// Stream latest tick summaries as Server-Sent Events (SSE).
///
/// Supports retained tick history or session-bound latest-publication cursors.
#[utoipa::path(
    get,
    path = "/api/ticks/stream",
    tag = "control",
    params(
        ("after_tick" = Option<u64>, Query, description = "Resume strictly after tick"),
        ("after_revision" = Option<u64>, Query, description = "Select latest-publication mode and resume strictly after this revision; includes same-tick control changes and coalesced counts"),
        ("session_id" = Option<u64>, Query, description = "Bind after_revision to its originating host session; a mismatch returns 409")
    ),
    responses((status = 200, description = "SSE stream of tick summaries"))
)]
async fn stream_ticks_sse(
    State(state): State<ApiState>,
    headers: HeaderMap,
    axum::extract::Query(query): axum::extract::Query<StreamResumeQuery>,
) -> Result<Response, AppError> {
    let handle = state.handle.clone();
    let query = query.with_sse_cursor(&headers)?;
    if query.after_revision.is_some() {
        let snapshot = handle.read_snapshot().map_err(AppError::from)?;
        if let Some(subscription) = query.publication_subscription(&snapshot)? {
            let stream =
                tick_publication_stream(handle, subscription).map(TickPublicationMessage::into_sse);
            return Ok(Sse::new(stream)
                .keep_alive(
                    axum::response::sse::KeepAlive::new()
                        .interval(Duration::from_secs(15))
                        .text("keep-alive"),
                )
                .into_response());
        }
    }

    let (initial_tick, has_filter) = match query.after_tick {
        Some(tick) => (tick, true),
        None => (0, false),
    };

    let last_sent = Arc::new(std::sync::atomic::AtomicU64::new(initial_tick));
    let filter = Arc::new(std::sync::atomic::AtomicBool::new(has_filter));

    let stream = IntervalStream::new(tokio::time::interval(Duration::from_millis(250)))
        .then(move |_| {
            let handle = handle.clone();
            let last_sent = last_sent.clone();
            let filter = filter.clone();
            async move {
                run_control(ControlWorkLane::Work, move || {
                    Ok(poll_tick_summaries_for_sse(&handle, &last_sent, &filter))
                })
                .await
                .unwrap_or_else(|error| vec![TickPublicationMessage::error(error).into_sse()])
            }
        })
        .flat_map(futures_util::stream::iter);

    Ok(Sse::new(stream)
        .keep_alive(
            axum::response::sse::KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keep-alive"),
        )
        .into_response())
}

/// Upgrade HTTP connection to a WebSocket binary/text real-time stream.
#[utoipa::path(
    get,
    path = "/api/ws/stream",
    tag = "control",
    responses((status = 101, description = "Send a version-1 subscribe request with telemetry/canvas/events channels to negotiate bounded SBWS binary frames, session-bound resume cursors and acknowledged JSON controls; initial tick-summary stream remains available before negotiation"))
)]
async fn stream_ticks_ws(ws: WebSocketUpgrade, State(state): State<ApiState>) -> Response {
    ws.max_message_size(MAX_WS_CONTROL_MESSAGE_BYTES)
        .max_frame_size(MAX_WS_CONTROL_MESSAGE_BYTES)
        .on_upgrade(move |socket| handle_ws_stream(socket, state, Arc::clone(&WS_PROJECTION_SLOTS)))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WsControlRequest {
    #[serde(default = "ws_control_protocol_version")]
    protocol_version: u16,
    /// Also the canonical host idempotency key for a single mutating command.
    /// Batch requests use this only for correlation and carry their own retry identity.
    #[serde(default)]
    request_id: Option<String>,
    command: String,
    #[serde(default)]
    speed: Option<f32>,
    #[serde(default)]
    command_id: Option<String>,
    #[serde(default)]
    count: Option<u64>,
    #[serde(default)]
    batch_id: Option<String>,
    #[serde(default)]
    offset: Option<u64>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    idempotency_key: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    expected_config_revision: Option<String>,
    #[serde(default)]
    rules: Option<scriptbots_core::ControlSettings>,
}

const fn ws_control_protocol_version() -> u16 {
    WS_CONTROL_PROTOCOL_VERSION
}

#[derive(Debug, Serialize)]
struct WsControlReply {
    protocol_version: u16,
    request_id: Option<String>,
    #[serde(flatten)]
    outcome: WsControlOutcome,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WsControlOutcome {
    Receipt { receipt: CommandStatusDto },
    StepBatch { batch: StepBatchDto },
    Error { status: u16, message: String },
}

impl WsControlReply {
    fn error(request_id: Option<String>, error: AppError) -> Self {
        Self {
            protocol_version: WS_CONTROL_PROTOCOL_VERSION,
            request_id,
            outcome: WsControlOutcome::Error {
                status: error.status.as_u16(),
                message: error.message,
            },
        }
    }
}

fn parse_ws_control_message(text: &str) -> Result<WsControlRequest, AppError> {
    if text.len() > MAX_WS_CONTROL_MESSAGE_BYTES {
        return Err(AppError::payload_too_large(
            "WebSocket control message exceeds 16 KiB",
        ));
    }
    let text = text.trim();
    let mut request = if ["pause", "resume", "step"]
        .iter()
        .any(|command| text.eq_ignore_ascii_case(command))
    {
        WsControlRequest {
            protocol_version: WS_CONTROL_PROTOCOL_VERSION,
            request_id: None,
            command: text.to_ascii_lowercase(),
            speed: None,
            command_id: None,
            count: None,
            batch_id: None,
            offset: None,
            limit: None,
            idempotency_key: None,
            session_id: None,
            expected_config_revision: None,
            rules: None,
        }
    } else {
        if !text.starts_with('{') {
            return Err(AppError::bad_request(
                "WebSocket control requests must be JSON objects or a plain pause, resume or step",
            ));
        }
        serde_json::from_str::<WsControlRequest>(text).map_err(|error| {
            AppError::bad_request(format!("invalid WebSocket control request: {error}"))
        })?
    };
    if request.protocol_version != WS_CONTROL_PROTOCOL_VERSION {
        return Err(AppError::bad_request(format!(
            "unsupported WebSocket control protocol {}; expected {WS_CONTROL_PROTOCOL_VERSION}",
            request.protocol_version,
        )));
    }
    if let Some(request_id) = &mut request.request_id {
        *request_id = request_id.trim().to_owned();
        if request_id.is_empty() || request_id.len() > 1024 {
            return Err(AppError::bad_request(
                "request_id must contain 1..=1024 bytes",
            ));
        }
    }
    if text.starts_with('{') {
        // Recovery and pause-rule changes have exact shapes. Check presence as
        // well as decoded Options so unrelated null fields cannot bypass them.
        let fields: serde_json::Map<String, Value> =
            serde_json::from_str(text).map_err(|error| {
                AppError::bad_request(format!("invalid WebSocket control request: {error}"))
            })?;
        let valid_fields = if request.command == "status_by_key" {
            fields.len() == 5
                && [
                    "protocol_version",
                    "request_id",
                    "command",
                    "idempotency_key",
                    "session_id",
                ]
                .iter()
                .all(|field| fields.contains_key(*field))
        } else if request.command == "pause_rules" {
            let required = [
                "protocol_version",
                "request_id",
                "command",
                "session_id",
                "expected_config_revision",
                "rules",
            ];
            let rule_fields = [
                "auto_pause_on_spike_hit",
                "auto_pause_age_above",
                "auto_pause_population_below",
            ];
            fields.len() == required.len()
                && required.iter().all(|field| fields.contains_key(*field))
                && fields.get("request_id").and_then(Value::as_str) == request.request_id.as_deref()
                && fields
                    .get("rules")
                    .and_then(Value::as_object)
                    .is_some_and(|rules| {
                        rules.len() == rule_fields.len()
                            && rule_fields.iter().all(|field| rules.contains_key(*field))
                    })
        } else {
            !["session_id", "expected_config_revision", "rules"]
                .iter()
                .any(|field| fields.contains_key(*field))
        };
        if !valid_fields {
            return Err(AppError::bad_request(
                "status_by_key requires only its exact recovery fields; pause_rules requires protocol_version, request_id, command, session_id, expected_config_revision and all three rules; other controls cannot carry pause-rule or session fields",
            ));
        }
    }
    let no_batch_fields = request.count.is_none()
        && request.batch_id.is_none()
        && request.offset.is_none()
        && request.limit.is_none()
        && request.idempotency_key.is_none();
    let no_single_fields = request.speed.is_none() && request.command_id.is_none();
    let valid_batch_id = request
        .batch_id
        .as_ref()
        .is_some_and(|id| !id.is_empty() && id.len() <= MAX_STEP_BATCH_ID_BYTES);
    let valid_shape = match request.command.as_str() {
        "pause" | "resume" | "step" => no_single_fields && no_batch_fields,
        "pause_rules" => {
            no_single_fields
                && no_batch_fields
                && request.request_id.is_some()
                && request.rules.is_some()
                && [
                    request.session_id.as_deref(),
                    request.expected_config_revision.as_deref(),
                ]
                .iter()
                .all(|value| {
                    value.is_some_and(|value| {
                        value
                            .parse::<u64>()
                            .is_ok_and(|number| number.to_string() == value)
                    })
                })
        }
        "speed" => {
            no_batch_fields
                && request
                    .speed
                    .is_some_and(|speed| speed.is_finite() && speed >= 0.0)
                && request.command_id.is_none()
        }
        "status" => {
            no_batch_fields
                && request.speed.is_none()
                && request
                    .command_id
                    .as_ref()
                    .is_some_and(|id| !id.is_empty() && id.len() <= 128)
        }
        "status_by_key" => {
            no_single_fields
                && request.count.is_none()
                && request.batch_id.is_none()
                && request.offset.is_none()
                && request.limit.is_none()
                && request
                    .request_id
                    .as_ref()
                    .zip(request.idempotency_key.as_ref())
                    .is_some_and(|(request_id, key)| {
                        request_id != key && !key.is_empty() && key.len() <= 1024
                    })
                && request.session_id.as_ref().is_some_and(|session| {
                    session
                        .parse::<u64>()
                        .is_ok_and(|value| value.to_string() == session.as_str())
                })
        }
        "step_batch_create" => {
            no_single_fields
                && request
                    .count
                    .is_some_and(|count| (1..=MAX_STEP_BATCH).contains(&count))
                && request.batch_id.is_none()
                && request.offset.is_none()
                && request.limit.is_none()
                && request
                    .idempotency_key
                    .as_ref()
                    .is_none_or(|key| !key.is_empty() && key.len() <= 1024)
        }
        "step_batch_advance" => {
            no_single_fields
                && valid_batch_id
                && request.count.is_none()
                && request.offset.is_none()
                && request.limit.is_none()
                && request.idempotency_key.is_none()
        }
        "step_batch_status" => {
            no_single_fields
                && valid_batch_id
                && request.count.is_none()
                && request.idempotency_key.is_none()
                && request
                    .limit
                    .is_none_or(|limit| (1..=MAX_STEP_BATCH_PAGE_SIZE).contains(&limit))
        }
        _ => false,
    };
    if !valid_shape {
        return Err(AppError::bad_request(
            "invalid control command fields; step batches use step_batch_create with count, or step_batch_advance/step_batch_status with only the retained batch_id and optional status pagination",
        ));
    }
    Ok(request)
}

async fn apply_ws_control_message(handle: ControlHandle, text: String) -> WsControlReply {
    let request = match parse_ws_control_message(&text) {
        Ok(request) => request,
        Err(error) => return WsControlReply::error(None, error),
    };
    let request_id = request.request_id.clone();
    let outcome = run_control(ControlWorkLane::Command, move || {
        use scriptbots_core::ControlCommand;
        let command = match request.command.as_str() {
            "pause" => ControlCommand::Pause,
            "resume" => ControlCommand::Resume,
            "step" => ControlCommand::Step,
            "speed" => ControlCommand::SetSpeed(request.speed.expect("validated speed")),
            "pause_rules" => {
                return handle
                    .set_pause_rules(
                        request.rules.expect("validated pause rules"),
                        request.session_id.as_deref().expect("validated owner session"),
                        request
                            .expected_config_revision
                            .as_deref()
                            .expect("validated config revision"),
                        request.request_id.as_deref().expect("validated original key"),
                    )
                    .map(|receipt| WsControlOutcome::Receipt { receipt });
            }
            "status" => {
                let command_id = request.command_id.as_deref().expect("validated command id");
                return handle
                    .command_status(command_id)?
                    .ok_or_else(|| {
                        ControlError::NotFound(format!("command '{command_id}' is not retained"))
                    })
                    .map(|receipt| WsControlOutcome::Receipt { receipt });
            }
            "status_by_key" => {
                let key = request
                    .idempotency_key
                    .as_deref()
                    .expect("validated original command key");
                return handle
                    .command_status_by_key(
                        key,
                        request.session_id.as_deref().expect("validated owner session"),
                    )?
                    .ok_or_else(|| {
                        ControlError::NotFound(
                            "command receipt is not retained; absence does not authorize resubmission"
                                .to_owned(),
                        )
                    })
                    .map(|receipt| WsControlOutcome::Receipt { receipt });
            }
            "step_batch_create" => {
                return handle
                    .create_step_batch(
                        request.count.expect("validated batch count"),
                        request.idempotency_key.as_deref(),
                    )
                    .map(|batch| WsControlOutcome::StepBatch { batch });
            }
            "step_batch_advance" => {
                return handle
                    .advance_step_batch(request.batch_id.as_deref().expect("validated batch id"))
                    .map(|batch| WsControlOutcome::StepBatch { batch });
            }
            "step_batch_status" => {
                return handle
                    .step_batch_status(
                        request.batch_id.as_deref().expect("validated batch id"),
                        request.offset.unwrap_or(0),
                        request.limit.unwrap_or(MAX_STEP_BATCH_PAGE_SIZE),
                    )
                    .map(|batch| WsControlOutcome::StepBatch { batch });
            }
            _ => unreachable!("validated WebSocket command"),
        };
        // Mutations retain the original client key. Recovery uses the read-only
        // status paths above: missing owner history must not execute another Step.
        handle
            .submit_command(command, request.request_id.as_deref())
            .map(|receipt| WsControlOutcome::Receipt { receipt })
    })
    .await;
    match outcome {
        Ok(outcome) => WsControlReply {
            protocol_version: WS_CONTROL_PROTOCOL_VERSION,
            request_id,
            outcome,
        },
        Err(error) => WsControlReply::error(request_id, error),
    }
}

async fn send_ws_message(socket: &mut WebSocket, message: WsMessage) -> bool {
    // There is one write in flight per connection, no producer queue. A client
    // that stops reading relinquishes its connection after this bounded wait.
    matches!(
        tokio::time::timeout(WS_WRITE_TIMEOUT, socket.send(message)).await,
        Ok(Ok(()))
    )
}

fn remote_subscription_error(error: RemoteSubscriptionError) -> AppError {
    match error {
        RemoteSubscriptionError::SessionChanged { .. }
        | RemoteSubscriptionError::CursorAhead { .. } => AppError::conflict(error.to_string()),
        RemoteSubscriptionError::ProjectionLimit(_) => {
            AppError::payload_too_large(error.to_string())
        }
        RemoteSubscriptionError::Request(_) => AppError::bad_request(error.to_string()),
        RemoteSubscriptionError::DeliveryMismatch | RemoteSubscriptionError::Protocol(_) => {
            AppError::internal(error.to_string())
        }
    }
}

async fn send_ws_error(
    socket: &mut WebSocket,
    request_id: Option<String>,
    error: AppError,
) -> bool {
    let reply = WsControlReply::error(request_id, error);
    let Ok(text) = serde_json::to_string(&reply) else {
        return false;
    };
    send_ws_message(socket, WsMessage::Text(text.into())).await
}

/// A bounded projection batch runs away from async workers and holds only an
/// immutable publication. No owner command, world mutex or storage read is used.
struct PreparedRemoteFrame {
    frame: RemoteFrame,
    bytes: Vec<u8>,
    delivered_subscription: RemoteSubscription,
}

/// Capacity covers both active CPU work and completed output awaiting delivery.
#[derive(Debug)]
struct AdmittedRemoteProjection<T> {
    value: T,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

/// Cancel queued blocking work when its requesting connection closes. Running
/// work retains its own resource permit until it reaches its bounded completion.
struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

async fn prepare_remote_frames(
    mut subscription: RemoteSubscription,
    snapshot: Arc<RenderSnapshot>,
    awaiting_channels: Vec<RemoteChannel>,
    slots: Arc<tokio::sync::Semaphore>,
) -> Result<AdmittedRemoteProjection<Vec<PreparedRemoteFrame>>, AppError> {
    run_remote_projection(slots, move || {
        let mut frames = Vec::with_capacity(subscription.channels().len());
        for channel in subscription.channels().to_vec() {
            if awaiting_channels.contains(&channel) {
                continue;
            }
            if let Some(frame) = subscription.next_frame(channel, &snapshot)? {
                let bytes = encode_remote_frame(&frame)?;
                // Validation walks the full canvas. Compute the next cursor
                // here as well; the async worker installs it only after send.
                subscription.delivered(&frame)?;
                frames.push(PreparedRemoteFrame {
                    frame,
                    bytes,
                    delivered_subscription: subscription.clone(),
                });
            }
        }
        Ok::<_, RemoteSubscriptionError>(frames)
    })
    .await
}

/// Admission and execution share one deadline. Waiting for a slot creates no
/// blocking task; dropping a queued caller removes its semaphore waiter. Once
/// execution starts, its owned permit survives caller timeout or disconnect and
/// follows successful output until its consumer finishes with that output.
async fn run_remote_projection<T, F>(
    slots: Arc<tokio::sync::Semaphore>,
    operation: F,
) -> Result<AdmittedRemoteProjection<T>, AppError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, RemoteSubscriptionError> + Send + 'static,
{
    tokio::time::timeout(WS_WRITE_TIMEOUT, async move {
        let permit = slots
            .acquire_owned()
            .await
            .map_err(|_| AppError::service_unavailable("remote projection admission is closed"))?;
        let mut projection = AbortOnDrop(tokio::task::spawn_blocking(move || {
            operation().map(|value| AdmittedRemoteProjection {
                value,
                _permit: permit,
            })
        }));
        (&mut projection.0)
            .await
            .map_err(|error| AppError::internal(format!("remote projection task failed: {error}")))?
            .map_err(remote_subscription_error)
    })
    .await
    .map_err(|_| {
        AppError::service_unavailable(
            "remote projection deadline exceeded; reconnect with the last consumed cursors",
        )
    })?
}

type PendingRemoteProjection = futures_util::future::BoxFuture<
    'static,
    Result<AdmittedRemoteProjection<Vec<PreparedRemoteFrame>>, AppError>,
>;

/// Deterministic backoff given observed work duration. The requested rate is an
/// upper bound, not a latency promise; eight cheap samples permit gradual recovery.
#[derive(Debug)]
struct WsStreamCadence {
    requested: Duration,
    current: Duration,
    cheap_samples: u8,
}

impl WsStreamCadence {
    fn new(requested: Duration) -> Self {
        Self {
            requested,
            current: requested,
            cheap_samples: 0,
        }
    }

    fn observe(&mut self, elapsed: Duration) -> Option<&'static str> {
        let previous = self.current;
        let reason = if elapsed > self.current {
            self.cheap_samples = 0;
            self.current = elapsed
                .saturating_mul(2)
                .min(Duration::from_secs(1))
                .max(self.requested);
            "slow_consumer"
        } else if elapsed.saturating_mul(4) < self.current && self.current > self.requested {
            self.cheap_samples += 1;
            if self.cheap_samples == 8 {
                self.current = (self.current.saturating_mul(3) / 4).max(self.requested);
                self.cheap_samples = 0;
            }
            "recovering"
        } else {
            self.cheap_samples = 0;
            return None;
        };
        (previous != self.current).then_some(reason)
    }
}

/// One coalesced request for projection, with no recurring wake while idle or
/// while every channel is awaiting acknowledgement. Publications and returned
/// credits request work; neither postpones an already eligible dispatch.
#[derive(Debug, Default)]
struct WsStreamSchedule {
    requested: bool,
    last_started: Option<Duration>,
}

impl WsStreamSchedule {
    fn request(&mut self) {
        self.requested = true;
    }

    fn remaining(&self, now: Duration, cadence: Duration, has_credit: bool) -> Option<Duration> {
        (self.requested && has_credit).then(|| {
            self.last_started.map_or(Duration::ZERO, |started| {
                started.saturating_add(cadence).saturating_sub(now)
            })
        })
    }

    fn start(&mut self, now: Duration) {
        self.requested = false;
        self.last_started = Some(now);
    }
}

async fn wait_ws_deadline(remaining: Option<Duration>) {
    match remaining {
        Some(remaining) => tokio::time::sleep(remaining).await,
        None => std::future::pending().await,
    }
}

fn ws_interval(period: Duration) -> tokio::time::Interval {
    let mut interval = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    interval
}

async fn send_ws_cadence(
    socket: &mut WebSocket,
    cadence: &WsStreamCadence,
    reason: &str,
    connection_id: u64,
) -> bool {
    let notice = json!({
        "type": "stream_rate", "protocol_version": WS_CONTROL_PROTOCOL_VERSION,
        "requested_interval_us": cadence.requested.as_micros(),
        "effective_interval_us": cadence.current.as_micros(), "reason": reason,
    });
    debug!(
        connection_id,
        reason,
        interval_us = cadence.current.as_micros(),
        "remote sampling cadence changed"
    );
    send_ws_message(socket, WsMessage::Text(notice.to_string().into())).await
}

async fn handle_ws_stream(
    mut socket: WebSocket,
    state: ApiState,
    projection_slots: Arc<tokio::sync::Semaphore>,
) {
    static NEXT_CONNECTION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let connection_id = NEXT_CONNECTION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let handle = state.handle.clone();
    let mut legacy_interval = ws_interval(Duration::from_millis(50));
    let mut subscription: Option<RemoteSubscription> = None;
    let mut delivery: Option<RemoteDeliveryWindow> = None;
    let mut publications: Option<SnapshotWatcher> = None;
    let mut schedule = WsStreamSchedule::default();
    // Owner admission may wait longer than a presentation acknowledgement's
    // deadline. Poll one retained request alongside socket reads, with no
    // command queue, so that wait never prevents returning stream credit.
    let mut pending_control: Option<futures_util::future::BoxFuture<'static, WsControlReply>> =
        None;
    let mut pending_projection: Option<(tokio::time::Instant, PendingRemoteProjection)> = None;
    let mut cadence = WsStreamCadence::new(Duration::from_millis(50));
    let connected_at = tokio::time::Instant::now();
    debug!(connection_id, "WebSocket connected");
    loop {
        let now = connected_at.elapsed();
        let acknowledgement_deadline = delivery
            .as_ref()
            .and_then(|window| window.acknowledgement_timeout_remaining(now));
        let has_credit = subscription.as_ref().is_some_and(|stream| {
            delivery
                .as_ref()
                .is_some_and(|window| window.awaiting_channels().len() < stream.channels().len())
        });
        let dispatch_deadline = schedule.remaining(
            now,
            cadence.current,
            has_credit && pending_projection.is_none(),
        );
        tokio::select! {
            reply = async {
                match pending_control.as_mut() {
                    Some(operation) => operation.await,
                    None => std::future::pending().await,
                }
            } => {
                pending_control = None;
                let Ok(text) = serde_json::to_string(&reply) else {
                    break;
                };
                if !send_ws_message(&mut socket, WsMessage::Text(text.into())).await {
                    break;
                }
            }
            _ = wait_ws_deadline(acknowledgement_deadline) => {
                send_ws_error(&mut socket, None, AppError::service_unavailable(
                    "remote frame acknowledgement deadline exceeded; reconnect with the last consumed cursors",
                )).await;
                break;
            }
            _ = async {
                match publications.as_mut() {
                    Some(watcher) => { let _ = watcher.changed().await; }
                    None => std::future::pending().await,
                }
            }, if !schedule.requested => {
                // After a throttled dispatch, the watcher can observe the same
                // newer revision that read_snapshot already projected. That
                // causes at most one bounded empty attempt, never an idle timer.
                schedule.request();
            }
            (started, prepared) = async {
                match pending_projection.as_mut() {
                    Some((started, operation)) => (*started, operation.await),
                    None => std::future::pending().await,
                }
            } => {
                pending_projection = None;
                if let Some(stream) = &mut subscription {
                    let window = delivery.as_mut().expect("negotiation installs a delivery window");
                    if window.expired(connected_at.elapsed()) {
                        send_ws_error(&mut socket, None, AppError::service_unavailable(
                            "remote frame acknowledgement deadline exceeded; reconnect with the last consumed cursors",
                        )).await;
                        break;
                    }
                    // Keep the permit alive for the entire delivery loop, not
                    // only the worker: a slow socket still retains these bytes.
                    let AdmittedRemoteProjection { value: frames, _permit } = match prepared {
                        Ok(batch) => batch,
                        Err(error) => {
                            warn!(connection_id, message = %error.message, "remote stream refused a projection");
                            send_ws_error(&mut socket, None, error).await;
                            break;
                        }
                    };
                    let mut write_failed = false;
                    for PreparedRemoteFrame { frame, bytes, delivered_subscription } in frames {
                        let bytes_len = bytes.len();
                        if !send_ws_message(&mut socket, WsMessage::Binary(bytes.into())).await {
                            write_failed = true;
                            break;
                        }
                        if let Err(error) = window.mark_sent(&frame, connected_at.elapsed()) {
                            send_ws_error(&mut socket, None, remote_subscription_error(error)).await;
                            write_failed = true;
                            break;
                        }
                        *stream = delivered_subscription;
                        let kind = match frame.payload {
                            scriptbots_runtime::remote::RemoteFramePayload::Telemetry(_) => "telemetry",
                            scriptbots_runtime::remote::RemoteFramePayload::Canvas(_) => "canvas",
                            scriptbots_runtime::remote::RemoteFramePayload::Events(_) => "events",
                        };
                        debug!(connection_id, kind, revision = frame.identity.publication_revision,
                            tick = frame.identity.tick, bytes = bytes_len,
                            coalesced = frame.coalesced_publications, queue_depth = 0,
                            awaiting_ack = window.awaiting_channels().len(),
                            "remote frame delivered to socket");
                    }
                    if write_failed {
                        debug!(connection_id, "remote stream closed after failed or timed-out write");
                        break;
                    }
                    if let Some(reason) = cadence.observe(started.elapsed())
                        && !send_ws_cadence(&mut socket, &cadence, reason, connection_id).await
                    {
                        break;
                    }
                }
            }
            _ = wait_ws_deadline(dispatch_deadline) => {
                if let Some(stream) = &subscription {
                    let window = delivery.as_ref().expect("negotiation installs a delivery window");
                    let awaiting_channels = window.awaiting_channels();
                    let snapshot = match handle.read_snapshot() {
                        Ok(snapshot) => snapshot,
                        Err(error) => {
                            send_ws_error(&mut socket, None, AppError::from(error)).await;
                            break;
                        }
                    };
                    schedule.start(connected_at.elapsed());
                    // One bounded batch per connection. Capacity waits and CPU
                    // work remain in select alongside ACKs, controls and close.
                    pending_projection = Some((tokio::time::Instant::now(), Box::pin(
                        prepare_remote_frames(stream.clone(), snapshot, awaiting_channels,
                            Arc::clone(&projection_slots)),
                    )));
                }
            }
            _ = legacy_interval.tick(), if subscription.is_none() => {
                if let Ok(summary) = read_latest_tick_summary(handle.clone()).await {
                    let dto = TickSummaryDto::from(summary);
                    if let Ok(bytes) = postcard::to_stdvec(&dto)
                        && !send_ws_message(&mut socket, WsMessage::Binary(bytes.into())).await
                    {
                        break;
                    }
                }
            }
            msg = socket.recv() => {
                match msg {
                    Some(Ok(WsMessage::Text(text))) => {
                        let json_request = serde_json::from_str::<Value>(&text).ok();
                        if json_request.as_ref().and_then(|value| value.get("command"))
                            .and_then(Value::as_str) == Some("stream_ack")
                        {
                            let consumed = (|| {
                                let ack = RemoteFrameAck::parse(&text).map_err(remote_subscription_error)?;
                                let window = delivery.as_mut().ok_or_else(|| AppError::bad_request(
                                    "negotiate a subscription before acknowledging frames",
                                ))?;
                                window.acknowledge(&ack, connected_at.elapsed()).map_err(|error| {
                                    AppError::conflict(format!("remote frame acknowledgement refused: {error}"))
                                })
                            })();
                            match consumed {
                                Ok(elapsed) => {
                                    // A retained event page can share its publication
                                    // with the previous page. Credit itself must wake
                                    // projection even when the owner stays paused.
                                    schedule.request();
                                    if let Some(reason) = cadence.observe(elapsed)
                                        && !send_ws_cadence(&mut socket, &cadence, reason, connection_id).await
                                    {
                                        break;
                                    }
                                }
                                Err(error) => {
                                    send_ws_error(&mut socket, None, error).await;
                                    break;
                                }
                            }
                            continue;
                        }
                        if json_request.as_ref().and_then(|value| value.get("command"))
                            .and_then(Value::as_str) == Some("subscribe")
                        {
                            let request_id = json_request.as_ref()
                                .and_then(|value| value.get("request_id")).and_then(Value::as_str)
                                .map(str::trim).filter(|id| !id.is_empty() && id.len() <= 1024).map(str::to_owned);
                            let prepared = (|| {
                                let request = RemoteSubscriptionRequest::parse(&text).map_err(remote_subscription_error)?;
                                if delivery.as_ref().is_some_and(|window| !window.is_empty()) {
                                    return Err(AppError::conflict("acknowledge outstanding frames before replacing a subscription"));
                                }
                                let snapshot = handle.read_snapshot().map_err(AppError::from)?;
                                let stream = RemoteSubscription::new(&request, &snapshot).map_err(remote_subscription_error)?;
                                // Validate the request first, and reuse an existing
                                // bounded observer for replacement subscriptions.
                                let watcher = if publications.is_none() {
                                    Some(handle.snapshot_hub().watch().map_err(|error| {
                                        AppError::service_unavailable(format!("remote publication subscription unavailable: {error}"))
                                    })?)
                                } else {
                                    None
                                };
                                let window = RemoteDeliveryWindow::new(u128::from(snapshot.session_id.get()), WS_WRITE_TIMEOUT);
                                let ack = json!({
                                    "type": "subscribed", "protocol_version": WS_CONTROL_PROTOCOL_VERSION,
                                    "stream_protocol_version": REMOTE_PROTOCOL_VERSION,
                                    "request_id": request.request_id,
                                    "session_id": snapshot.session_id.get().to_string(),
                                    "channels": request.channels, "max_fps": request.max_fps,
                                });
                                Ok::<_, AppError>((stream, window, watcher, ack))
                            })();
                            match prepared {
                                Ok((stream, window, watcher, ack)) => {
                                    if !send_ws_message(&mut socket, WsMessage::Text(ack.to_string().into())).await {
                                        break;
                                    }
                                    // No prepared frame has committed a cursor yet.
                                    // Discard the previous mask's pending batch;
                                    // a running worker retains only its own slot.
                                    pending_projection = None;
                                    debug!(connection_id, channels = ?stream.channels(), "remote subscription accepted");
                                    cadence = WsStreamCadence::new(stream.interval());
                                    schedule = WsStreamSchedule::default();
                                    if let Some(watcher) = watcher {
                                        // The watcher's first change yields the current
                                        // publication immediately after this acknowledgement.
                                        publications = Some(watcher);
                                    } else {
                                        schedule.request();
                                    }
                                    subscription = Some(stream);
                                    delivery = Some(window);
                                }
                                Err(error) => {
                                    if !send_ws_error(&mut socket, request_id, error).await { break; }
                                }
                            }
                            continue;
                        }
                        if pending_control.is_some() {
                            let reply = match parse_ws_control_message(&text) {
                                Ok(request) => WsControlReply::error(request.request_id, AppError {
                                    status: StatusCode::TOO_MANY_REQUESTS,
                                    message: "one WebSocket control request is already awaiting its owner receipt; retry after its reply".to_owned(),
                                }),
                                Err(error) => WsControlReply::error(None, error),
                            };
                            let Ok(text) = serde_json::to_string(&reply) else {
                                break;
                            };
                            if !send_ws_message(&mut socket, WsMessage::Text(text.into())).await {
                                break;
                            }
                        } else {
                            pending_control = Some(Box::pin(apply_ws_control_message(
                                handle.clone(), text.to_string(),
                            )));
                        }
                    }
                    Some(Ok(WsMessage::Binary(_))) => {
                        let reply = WsControlReply::error(None, AppError::bad_request(
                            "requests must be JSON text; binary frames carry server presentation data",
                        ));
                        let Ok(text) = serde_json::to_string(&reply) else {
                            break;
                        };
                        if !send_ws_message(&mut socket, WsMessage::Text(text.into())).await {
                            break;
                        }
                    }
                    Some(Ok(WsMessage::Close(_))) | None | Some(Err(_)) => break,
                    _ => {}
                }
            }
        }
    }
    debug!(connection_id, "WebSocket disconnected");
}

#[derive(Debug, Default, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
enum TerminalScreenshotFormat {
    #[default]
    Plain,
    Ansi,
}

#[derive(Debug, Default, Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
struct TerminalScreenshotQuery {
    /// Preserve terminal colors and styles with `ansi`; defaults to plain text.
    #[serde(default)]
    format: TerminalScreenshotFormat,
}

/// Return the exact presented terminal frame as plain text or ANSI (`?format=ansi`).
///
/// UPGRADED FIDELITY, SAME ENDPOINT (bd-2z0.14.2.6 item 2). This used to answer by
/// calling `ascii_map()`, which re-rasterizes terrain and food into its own ≤96x48
/// grid: a third renderer, agreeing with neither the sub-cell canvas nor the flat
/// map, with no agents and no panels. Two visually different worlds could serve
/// identical bytes, and a frame with a broken widget served clean.
///
/// It now serves the buffer the terminal actually presented, serialized by the same
/// `terminal::export` functions the `S` key writes to disk — so the served bytes,
/// the saved bytes, and the displayed cells are one artifact rather than three.
///
/// WHEN NO TERMINAL FRONTEND IS RUNNING it REFUSES with 409 rather than falling
/// back to the old rasterization. A synthesized map returned under the name
/// "screenshot" is the exact defect this replaced; a caller that wants world state
/// has `/api/ticks/latest` and `/api/screenshot/png`, both of which say what they
/// are.
#[utoipa::path(
    get,
    path = "/api/screenshot/ascii",
    tag = "control",
    params(TerminalScreenshotQuery),
    responses(
        (status = 200, description = "The exact presented terminal frame as plain text or ANSI, identified by x-scriptbots-frame-format and x-scriptbots-frame-schema", content_type = "text/plain"),
        (status = 400, description = "Unknown terminal frame format"),
        (status = 409, description = "no terminal frontend has presented a frame", body = ErrorResponse)
    )
)]
async fn screenshot_ascii(
    State(state): State<ApiState>,
    axum::extract::Query(query): axum::extract::Query<TerminalScreenshotQuery>,
) -> Result<Response, AppError> {
    let Some(frame) = state.presented_frame.load_full() else {
        return Err(AppError::conflict(
            "no terminal frame has been presented: this endpoint serves the exact \
             buffer the terminal frontend displayed, and this process is not running \
             one (headless, server-only, or GUI mode). It deliberately does not \
             substitute a re-rasterized world map, which would be a different \
             renderer's output under the name 'screenshot'.",
        ));
    };
    // Serialization is pure CPU over a cloned buffer and touches no lock, so it
    // does not need the blocking pool the world-lock handlers use.
    let (format, text) = match query.format {
        TerminalScreenshotFormat::Plain => (
            "plain",
            crate::terminal::export::buffer_to_plain_text(&frame.buffer),
        ),
        TerminalScreenshotFormat::Ansi => (
            "ansi",
            crate::terminal::export::buffer_to_ansi(&frame.buffer),
        ),
    };
    Ok((
        StatusCode::OK,
        [
            (
                "x-scriptbots-frame-schema",
                "scriptbots.terminal-frame.v1".to_string(),
            ),
            ("x-scriptbots-frame-format", format.to_string()),
            ("x-scriptbots-frame-tick", frame.tick.to_string()),
            (
                "x-scriptbots-frame-size",
                format!("{}x{}", frame.buffer.area.width, frame.buffer.area.height),
            ),
        ],
        text,
    )
        .into_response())
}

/// Rasterize the current world offscreen and return it as a 1024x576 PNG.
///
/// Requires the `gui` application feature; a binary built without it answers
/// `400 Bad Request` rather than pretending to render.
#[utoipa::path(
    get,
    path = "/api/screenshot/png",
    tag = "control",
    responses(
        (status = 200, description = "1024x576 PNG render of the current world", content_type = "image/png"),
        (status = 400, description = "binary was built without the `gui` feature", body = ErrorResponse)
    )
)]
async fn screenshot_png(State(state): State<ApiState>) -> Result<Response, AppError> {
    // Rasterization is CPU-heavy even though capture reads an immutable publication.
    let bytes = run_control(ControlWorkLane::Work, move || {
        state.handle.snapshot_png(1024, 576)
    })
    .await?;
    Ok((StatusCode::OK, axum::body::Bytes::from(bytes)).into_response())
}

// NDJSON tick stream for simple clients.
///
/// Supports retained tick history or session-bound latest-publication cursors.
#[utoipa::path(
    get,
    path = "/api/ticks/ndjson",
    tag = "control",
    params(
        ("after_tick" = Option<u64>, Query, description = "Resume strictly after tick"),
        ("after_revision" = Option<u64>, Query, description = "Select latest-publication mode and resume strictly after this revision; includes same-tick control changes and coalesced counts"),
        ("session_id" = Option<u64>, Query, description = "Bind after_revision to its originating host session; a mismatch returns 409")
    ),
    responses((status = 200, description = "NDJSON stream of tick summaries"))
)]
async fn stream_ticks_ndjson(
    State(state): State<ApiState>,
    axum::extract::Query(query): axum::extract::Query<StreamResumeQuery>,
) -> Result<Response, AppError> {
    let handle = state.handle.clone();
    query.validate()?;
    if query.after_revision.is_some() {
        let snapshot = handle.read_snapshot().map_err(AppError::from)?;
        if let Some(subscription) = query.publication_subscription(&snapshot)? {
            let stream = tick_publication_stream(handle, subscription)
                .map(TickPublicationMessage::into_ndjson);
            let mut response = Response::new(axum::body::Body::from_stream(stream));
            response.headers_mut().insert(
                axum::http::header::CONTENT_TYPE,
                axum::http::HeaderValue::from_static("application/x-ndjson"),
            );
            return Ok(response);
        }
    }
    let (initial_tick, has_filter) = match query.after_tick {
        Some(tick) => (tick, true),
        None => (0, false),
    };

    let last_sent = Arc::new(std::sync::atomic::AtomicU64::new(initial_tick));
    let filter = Arc::new(std::sync::atomic::AtomicBool::new(has_filter));

    let stream = IntervalStream::new(tokio::time::interval(Duration::from_millis(250)))
        .then(move |_| {
            let handle = handle.clone();
            let last_sent = last_sent.clone();
            let filter = filter.clone();
            async move {
                run_control(ControlWorkLane::Work, move || {
                    Ok(poll_tick_summaries_for_ndjson(&handle, &last_sent, &filter))
                })
                .await
                .unwrap_or_else(|error| vec![TickPublicationMessage::error(error).into_ndjson()])
            }
        })
        .flat_map(futures_util::stream::iter);

    let mut resp = Response::new(axum::body::Body::from_stream(stream));
    resp.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/x-ndjson"),
    );
    Ok(resp)
}

#[utoipa::path(
    get,
    path = "/api/events/tail",
    tag = "control",
    params(("limit" = usize, Query, description = "Max events to return", example = 32)),
    responses((status = 200, body = [EventEntry]))
)]
async fn get_events_tail(
    State(state): State<ApiState>,
    axum::extract::Query(params): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Result<Json<Vec<EventEntry>>, AppError> {
    let limit = params
        .get("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(32);
    let events = run_control(ControlWorkLane::Work, move || {
        state.handle.events_tail(limit)
    })
    .await?;
    Ok(Json(events))
}

#[utoipa::path(
    get,
    path = "/api/narrative/runs",
    tag = "control",
    params(NarrativeRunCatalogQuery),
    responses(
        (status = 200, body = NarrativeRunCatalogDto),
        (status = 400, body = ErrorResponse),
        (status = 409, body = ErrorResponse),
        (status = 503, body = ErrorResponse)
    )
)]
async fn get_narrative_runs(
    State(state): State<ApiState>,
    axum::extract::Query(query): axum::extract::Query<NarrativeRunCatalogQuery>,
) -> Result<Json<NarrativeRunCatalogDto>, AppError> {
    let page = run_control(ControlWorkLane::Work, move || {
        state.handle.narrative_runs(query)
    })
    .await?;
    Ok(Json(page))
}

#[utoipa::path(
    get,
    path = "/api/narrative/islands",
    tag = "control",
    params(NarrativeIslandCatalogQuery),
    responses(
        (status = 200, body = NarrativeIslandCatalogDto),
        (status = 400, body = ErrorResponse),
        (status = 409, body = ErrorResponse),
        (status = 503, body = ErrorResponse)
    )
)]
async fn get_narrative_islands(
    State(state): State<ApiState>,
    axum::extract::Query(query): axum::extract::Query<NarrativeIslandCatalogQuery>,
) -> Result<Json<NarrativeIslandCatalogDto>, AppError> {
    let page = run_control(ControlWorkLane::Work, move || {
        state.handle.narrative_islands(query)
    })
    .await?;
    Ok(Json(page))
}

#[utoipa::path(
    get,
    path = "/api/narrative/population",
    tag = "control",
    params(NarrativePopulationQuery),
    responses(
        (status = 200, body = NarrativePopulationDto),
        (status = 400, body = ErrorResponse),
        (status = 409, body = ErrorResponse),
        (status = 503, body = ErrorResponse)
    )
)]
async fn get_narrative_population(
    State(state): State<ApiState>,
    axum::extract::Query(query): axum::extract::Query<NarrativePopulationQuery>,
) -> Result<Json<NarrativePopulationDto>, AppError> {
    let page = run_control(ControlWorkLane::Work, move || {
        state.handle.narrative_population(query)
    })
    .await?;
    Ok(Json(page))
}

#[derive(Debug, Deserialize, IntoParams)]
pub struct NarrativeSearchQueryParams {
    /// Full-text search query (e.g. population, extinction, drought)
    #[serde(alias = "query")]
    pub q: Option<String>,
    /// Optional inclusive lower tick bound
    #[serde(alias = "from_tick")]
    pub from: Option<u64>,
    /// Optional exclusive upper tick bound
    #[serde(alias = "to_tick")]
    pub to: Option<u64>,
    /// Optional maximum number of hits (capped at 4096, default 32)
    pub limit: Option<usize>,
    /// Stored run ID (32 lowercase hex characters); required for a multi-run database.
    pub run_id: Option<String>,
    /// Restrict persisted results to one island; live memory has no island identity.
    pub island_id: Option<u32>,
}

#[utoipa::path(
    get,
    path = "/api/narrative/search",
    tag = "control",
    params(NarrativeSearchQueryParams),
    responses(
        (status = 200, body = [NarrativeSearchHitDto]),
        (status = 400, body = ErrorResponse),
        (status = 503, body = ErrorResponse)
    )
)]
async fn get_narrative_search(
    State(state): State<ApiState>,
    axum::extract::Query(params): axum::extract::Query<NarrativeSearchQueryParams>,
) -> Result<Json<Vec<NarrativeSearchHitDto>>, AppError> {
    let query_str = params.q.unwrap_or_default();
    let query = NarrativeSearchQuery {
        query: query_str,
        from_tick: params.from,
        to_tick: params.to,
        limit: params.limit,
        run_id: params.run_id,
        island_id: params.island_id,
    };
    let hits = run_control(ControlWorkLane::Work, move || {
        state.handle.narrative_search(query)
    })
    .await?;
    Ok(Json(hits))
}

#[derive(Debug, Deserialize, IntoParams)]
pub struct NarrativeAroundQueryParams {
    /// Half-window size in ticks (capped at 10000, default 100)
    pub window: Option<u64>,
    /// Stored run ID (32 lowercase hex characters); required for a multi-run database.
    pub run_id: Option<String>,
    /// Restrict persisted results to one island; live memory has no island identity.
    pub island_id: Option<u32>,
}

#[utoipa::path(
    get,
    path = "/api/narrative/around/{tick}",
    tag = "control",
    params(
        ("tick" = u64, Path, description = "Center tick for chronological event window"),
        NarrativeAroundQueryParams
    ),
    responses(
        (status = 200, body = [NarrativeSearchHitDto]),
        (status = 400, body = ErrorResponse),
        (status = 503, body = ErrorResponse)
    )
)]
async fn get_narrative_around(
    State(state): State<ApiState>,
    axum::extract::Path(tick): axum::extract::Path<u64>,
    axum::extract::Query(params): axum::extract::Query<NarrativeAroundQueryParams>,
) -> Result<Json<Vec<NarrativeSearchHitDto>>, AppError> {
    let query = NarrativeAroundQuery {
        tick,
        window: params.window,
        run_id: params.run_id,
        island_id: params.island_id,
    };
    let hits = run_control(ControlWorkLane::Work, move || {
        state.handle.narrative_around(query)
    })
    .await?;
    Ok(Json(hits))
}

#[utoipa::path(
    get,
    path = "/api/scoreboard",
    tag = "control",
    params(("limit" = usize, Query, description = "Max entries per list", example = 10)),
    responses((status = 200, body = Scoreboard))
)]
async fn get_scoreboard(
    State(state): State<ApiState>,
    axum::extract::Query(params): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Result<Json<Scoreboard>, AppError> {
    let limit = params
        .get("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(10);
    let board = run_control(ControlWorkLane::Work, move || {
        state.handle.compute_scoreboard(limit)
    })
    .await?;
    Ok(Json(board))
}

#[utoipa::path(
    get,
    path = "/api/agents/debug",
    tag = "control",
    params(
        ("ids" = String, Query, description = "Comma-separated list of agent ids to include"),
        ("diet" = DietClassDto, Query, description = "Filter by dietary class"),
        ("selection" = SelectionStateDto, Query, description = "Filter by selection state"),
        ("brain" = String, Query, description = "Substring match against brain kind"),
        ("limit" = usize, Query, description = "Maximum number of agents to return"),
        ("sort" = String, Query, description = "Sort order: 'energy' (default) or 'age'")
    ),
    responses((status = 200, body = AgentDebugResponse), (status = 400, body = ErrorResponse))
)]
async fn get_agents_debug(
    State(state): State<ApiState>,
    axum::extract::Query(params): axum::extract::Query<AgentDebugQueryParams>,
) -> Result<Json<AgentDebugResponse>, AppError> {
    let mut query = AgentDebugQuery::default();

    if let Some(raw_ids) = params.ids.as_deref() {
        let ids = parse_id_list(raw_ids)?;
        if !ids.is_empty() {
            query.ids = Some(ids);
        }
    }
    query.diet = params.diet.map(|dto| dto.into());
    query.selection = params.selection.map(|dto| dto.into());
    query.brain_kind = params.brain.clone();
    query.limit = params.limit;
    if let Some(sort) = params.sort.as_deref() {
        query.sort = match sort.to_ascii_lowercase().as_str() {
            "energy" | "" => AgentDebugSort::EnergyDesc,
            "age" => AgentDebugSort::AgeDesc,
            other => {
                return Err(AppError::bad_request(format!(
                    "unknown sort mode '{other}'; expected 'energy' or 'age'"
                )));
            }
        };
    }

    let query_for_world = query.clone();
    let mut agents: Vec<AgentDebugEntryDto> = run_control(ControlWorkLane::Work, move || {
        state.handle.debug_agents(query_for_world)
    })
    .await?
    .into_iter()
    .map(AgentDebugEntryDto::from)
    .collect();
    // Ensure deterministic ordering and explicit tie-breaks
    match query.sort {
        AgentDebugSort::EnergyDesc => agents.sort_by(|a, b| {
            b.energy
                .partial_cmp(&a.energy)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.health
                        .partial_cmp(&a.health)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| b.age.cmp(&a.age))
                .then_with(|| a.agent_id.cmp(&b.agent_id))
        }),
        AgentDebugSort::AgeDesc => agents.sort_by(|a, b| {
            b.age
                .cmp(&a.age)
                .then_with(|| {
                    b.energy
                        .partial_cmp(&a.energy)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| {
                    b.health
                        .partial_cmp(&a.health)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.agent_id.cmp(&b.agent_id))
        }),
    }
    Ok(Json(AgentDebugResponse { agents }))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentInspectionParams {
    uid: String,
    session_id: String,
    epoch: String,
}

impl AgentInspectionParams {
    fn identities(&self) -> Result<(scriptbots_core::AgentUid, u64, u64), AppError> {
        let parse = |value: &str| {
            scriptbots_runtime::inspector::parse_agent_uid(value).ok_or_else(|| {
                AppError::bad_request("inspector identities must be canonical u64 decimal strings")
            })
        };
        Ok((
            parse(&self.uid)?,
            parse(&self.session_id)?.get(),
            parse(&self.epoch)?.get(),
        ))
    }
}

#[utoipa::path(
    get,
    path = "/api/agents/inspect",
    tag = "control",
    params(
        ("uid" = String, Query, description = "Exact canonical decimal stable creature UID"),
        ("session_id" = String, Query, description = "Exact host session from the displayed frame"),
        ("epoch" = String, Query, description = "Exact evolution epoch from the displayed frame")
    ),
    responses(
        (status = 200, body = Object, description = "Bounded scriptbots.agent-inspection.v1 owner observation; all identities are decimal strings"),
        (status = 400, body = ErrorResponse),
        (status = 404, body = ErrorResponse, description = "Creature is no longer present"),
        (status = 409, body = ErrorResponse, description = "Host session or epoch changed"),
        (status = 503, body = ErrorResponse, description = "Owner read deadline or availability failure")
    )
)]
async fn get_agent_inspection(
    State(state): State<ApiState>,
    axum::extract::Query(params): axum::extract::Query<AgentInspectionParams>,
) -> Result<Json<scriptbots_runtime::inspector::AgentInspection>, AppError> {
    let (uid, session_id, epoch) = params.identities()?;
    let detail = run_control(ControlWorkLane::Work, move || {
        state.handle.inspect_agent(uid, session_id, epoch)
    })
    .await?;
    detail
        .map(Json)
        .ok_or_else(|| AppError::not_found("creature is no longer present in this host"))
}

#[utoipa::path(
    get,
    path = "/api/agents/brain",
    tag = "control",
    params(
        ("uid" = String, Query, description = "Exact canonical decimal stable creature UID"),
        ("session_id" = String, Query, description = "Exact host session from the displayed frame"),
        ("epoch" = String, Query, description = "Exact evolution epoch from the displayed frame")
    ),
    responses(
        (status = 200, body = Object, description = "Bounded scriptbots.brain-activity.v1 observation, including typed missing/unbound/unsupported outcomes; no persistent probe is installed"),
        (status = 400, body = ErrorResponse),
        (status = 409, body = ErrorResponse, description = "Host session or epoch changed"),
        (status = 503, body = ErrorResponse, description = "Owner read deadline or availability failure")
    )
)]
async fn get_brain_activity(
    State(state): State<ApiState>,
    axum::extract::Query(params): axum::extract::Query<AgentInspectionParams>,
) -> Result<Json<scriptbots_runtime::inspector::BrainActivityInspection>, AppError> {
    let (uid, session_id, epoch) = params.identities()?;
    run_control(ControlWorkLane::Work, move || {
        state.handle.inspect_brain_activity(uid, session_id, epoch)
    })
    .await
    .map(Json)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GenomeInspectionParams {
    uid: String,
    session_id: String,
    epoch: String,
    #[serde(default)]
    locus_offset: usize,
    #[serde(default)]
    delta_offset: usize,
}

#[utoipa::path(
    get,
    path = "/api/agents/genome",
    tag = "control",
    params(
        ("uid" = String, Query, description = "Exact canonical decimal creature UID"),
        ("session_id" = String, Query, description = "Exact host session from the displayed frame"),
        ("epoch" = String, Query, description = "Exact evolution epoch from the displayed frame"),
        ("locus_offset" = Option<usize>, Query, description = "Canonical locus offset, a multiple of 64 up to 65536"),
        ("delta_offset" = Option<usize>, Query, description = "Parent difference offset, a multiple of 32 up to 65536")
    ),
    responses(
        (status = 200, body = Object, description = "Bounded scriptbots.genome-inspection.v2 exact f32/f64 locus and parent-difference pages; unavailable source material is typed"),
        (status = 400, body = ErrorResponse),
        (status = 409, body = ErrorResponse, description = "Host session or epoch changed"),
        (status = 503, body = ErrorResponse, description = "Owner read deadline or availability failure")
    )
)]
async fn get_genome_inspection(
    State(state): State<ApiState>,
    axum::extract::Query(params): axum::extract::Query<GenomeInspectionParams>,
) -> Result<Json<scriptbots_runtime::inspector::GenomeInspection>, AppError> {
    scriptbots_runtime::inspector::validate_genome_page_offsets(
        params.locus_offset,
        params.delta_offset,
    )
    .map_err(|_| AppError::bad_request("invalid bounded genome locus or difference page offset"))?;
    let identities = AgentInspectionParams {
        uid: params.uid,
        session_id: params.session_id,
        epoch: params.epoch,
    };
    let (uid, session_id, epoch) = identities.identities()?;
    run_control(ControlWorkLane::Work, move || {
        state.handle.inspect_genome_page(
            uid,
            session_id,
            epoch,
            params.locus_offset,
            params.delta_offset,
        )
    })
    .await
    .map(Json)
}

#[utoipa::path(
    post,
    path = "/api/selection",
    tag = "control",
    request_body = SelectionUpdateRequestBody,
    responses((status = 202, body = CommandStatusDto), (status = 400, body = ErrorResponse))
)]
async fn post_selection(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<SelectionUpdateRequestBody>,
) -> Result<(StatusCode, Json<CommandStatusDto>), AppError> {
    let key = idempotency_key(&headers);
    let update: SelectionUpdate = body.into();
    // Report the receipt the command actually produced. This used to discard
    // the call's result and answer with a hardcoded `queued: true` — a literal,
    // not a fact derived from anything — which left selection as the only
    // control surface with no command identity at all (bd-2z0.4.9). A client
    // could not poll it, correlate it, or tell two selections apart.
    //
    // 202 is still correct and is now honest rather than incidental: the body
    // says `admitted`, not `applied`, so the status code and the payload agree
    // that this command has been accepted and not yet applied.
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.update_selection(update, key.as_deref())
    })
    .await?;
    Ok((StatusCode::ACCEPTED, Json(status)))
}

/// Retrieve the current world selection state from the latest snapshot.
#[utoipa::path(
    get,
    path = "/api/selection",
    tag = "control",
    responses(
        (status = 200, body = SelectionSnapshotDto),
        (status = 500, body = ErrorResponse)
    )
)]
async fn get_selection(
    State(state): State<ApiState>,
) -> Result<Json<SelectionSnapshotDto>, AppError> {
    let selection = run_control(ControlWorkLane::Work, move || {
        state.handle.current_selection()
    })
    .await?;
    Ok(Json(selection))
}

#[derive(Debug, Deserialize)]
struct InterventionsQuery {
    after_seq: Option<u64>,
}

/// Retrieve applied interventions from the latest snapshot bounded ring.
///
/// If `after_seq` is supplied, only records strictly greater than `after_seq`
/// are returned. If `after_seq` is older than the oldest retained record in the ring,
/// `gap_detected` is set to `true`, admitting that intermediate events were evicted.
#[utoipa::path(
    get,
    path = "/api/interventions",
    tag = "control",
    params(
        ("after_seq" = Option<u64>, Query, description = "Resume strictly after intervention monotonic sequence")
    ),
    responses(
        (status = 200, body = InterventionsPollDto),
        (status = 500, body = ErrorResponse)
    )
)]
async fn get_interventions(
    State(state): State<ApiState>,
    axum::extract::Query(query): axum::extract::Query<InterventionsQuery>,
) -> Result<Json<InterventionsPollDto>, AppError> {
    let poll = run_control(ControlWorkLane::Work, move || {
        state.handle.applied_interventions(query.after_seq)
    })
    .await?;
    Ok(Json(poll))
}

#[utoipa::path(
    patch,
    path = "/api/config",
    tag = "control",
    request_body = ConfigPatchRequest,
    responses(
        (status = 202, body = CommandStatusDto),
        (status = 400, body = ErrorResponse)
    )
)]
async fn patch_config(
    State(state): State<ApiState>,
    Json(payload): Json<ConfigPatchRequest>,
) -> Result<(StatusCode, Json<CommandStatusDto>), AppError> {
    // 202 with a receipt, not 200 with the requested config echoed back as
    // though it were current. The old response projected future config: it was
    // built from the REQUESTED values and stamped with the tick at which those
    // values were NOT in effect (bd-k7nq). Read /api/config for applied truth.
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.apply_patch(payload.patch)
    })
    .await?;
    Ok((StatusCode::ACCEPTED, Json(status)))
}

#[utoipa::path(
    post,
    path = "/api/knobs/apply",
    tag = "control",
    request_body = KnobApplyRequest,
    responses(
        (status = 202, body = CommandStatusDto),
        (status = 400, body = ErrorResponse)
    )
)]
async fn apply_updates(
    State(state): State<ApiState>,
    Json(payload): Json<KnobApplyRequest>,
) -> Result<(StatusCode, Json<CommandStatusDto>), AppError> {
    if payload.updates.is_empty() {
        return Err(AppError::bad_request("updates cannot be empty"));
    }
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.apply_updates(&payload.updates)
    })
    .await?;
    Ok((StatusCode::ACCEPTED, Json(status)))
}

#[utoipa::path(
    get,
    path = "/api/config/audit",
    tag = "control",
    responses((status = 200, body = [ConfigAuditEntryView]))
)]
async fn get_config_audit(
    State(state): State<ApiState>,
) -> Result<Json<Vec<ConfigAuditEntryView>>, AppError> {
    let mut entries: Vec<ConfigAuditEntryView> =
        run_control(ControlWorkLane::Work, move || state.handle.audit())
            .await?
            .into_iter()
            .map(ConfigAuditEntryView::from)
            .collect();
    entries.sort_by_key(|entry| entry.tick);
    Ok(Json(entries))
}

#[utoipa::path(
    get,
    path = "/api/scenario",
    tag = "control",
    responses(
        (status = 200, body = ScenarioView),
        (status = 404, body = ErrorResponse, description = "no scenario identity available")
    )
)]
async fn get_scenario(State(state): State<ApiState>) -> Result<Json<ScenarioView>, AppError> {
    let scenario = state.scenario.as_deref().ok_or_else(|| {
        AppError::not_found("this server was launched without a scenario identity")
    })?;
    Ok(Json(ScenarioView::from(scenario)))
}

#[utoipa::path(
    get,
    path = "/api/presets",
    tag = "control",
    responses((status = 200, body = PresetList))
)]
async fn list_presets() -> Result<Json<PresetList>, AppError> {
    let presets = PresetKind::all().iter().map(|p| p.as_str()).collect();
    Ok(Json(PresetList { presets }))
}

#[utoipa::path(
    post,
    path = "/api/presets/apply",
    tag = "control",
    request_body = PresetApplyRequest,
    responses((status = 202, body = CommandStatusDto), (status = 400, body = ErrorResponse))
)]
async fn apply_preset(
    State(state): State<ApiState>,
    Json(payload): Json<PresetApplyRequest>,
) -> Result<(StatusCode, Json<CommandStatusDto>), AppError> {
    let Some(kind) = PresetKind::from_name(&payload.name) else {
        return Err(AppError::bad_request(format!(
            "unknown preset: {}",
            payload.name
        )));
    };
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.apply_patch(kind.patch())
    })
    .await?;
    Ok((StatusCode::ACCEPTED, Json(status)))
}

#[utoipa::path(
    post,
    path = "/api/control/pause",
    tag = "control",
    responses((status = 200, body = CommandStatusDto))
)]
async fn post_control_pause(
    State(state): State<ApiState>,
    headers: HeaderMap,
) -> Result<Json<CommandStatusDto>, AppError> {
    let key = idempotency_key(&headers);
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.pause(key.as_deref())
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    post,
    path = "/api/control/resume",
    tag = "control",
    responses((status = 200, body = CommandStatusDto))
)]
async fn post_control_resume(
    State(state): State<ApiState>,
    headers: HeaderMap,
) -> Result<Json<CommandStatusDto>, AppError> {
    let key = idempotency_key(&headers);
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.resume(key.as_deref())
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    post,
    path = "/api/control/step",
    tag = "control",
    request_body(content = Option<StepRequestBody>, description = "Optional step configuration"),
    responses((status = 200, body = CommandStatusDto))
)]
async fn post_control_step(
    State(state): State<ApiState>,
    headers: HeaderMap,
    bytes: axum::body::Bytes,
) -> Result<Json<CommandStatusDto>, AppError> {
    require_json_content_type(&headers, &bytes)?;
    let count = parse_step_count(&bytes)?;
    let key = idempotency_key(&headers);
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.step_count(count, key.as_deref())
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    post,
    path = "/api/control/speed",
    tag = "control",
    request_body = SpeedRequest,
    responses((status = 200, body = CommandStatusDto))
)]
async fn post_control_speed(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(payload): Json<SpeedRequest>,
) -> Result<Json<CommandStatusDto>, AppError> {
    let key = idempotency_key(&headers);
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.set_speed(payload.speed, key.as_deref())
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    post,
    path = "/api/control/shutdown",
    tag = "control",
    responses((status = 200, body = CommandStatusDto))
)]
async fn post_control_shutdown(
    State(state): State<ApiState>,
) -> Result<Json<CommandStatusDto>, AppError> {
    let status = run_control(ControlWorkLane::Command, move || state.handle.shutdown()).await?;
    Ok(Json(status))
}

#[utoipa::path(
    get,
    path = "/api/control/status/{command_id}",
    tag = "control",
    params(("command_id" = String, Path, description = "Canonical command ID returned by control admission")),
    responses(
        (status = 200, body = CommandStatusDto),
        (status = 400, description = "Malformed command ID"),
        (status = 404, description = "Command ID not found")
    )
)]
async fn get_control_status(
    State(state): State<ApiState>,
    axum::extract::Path(command_id): axum::extract::Path<String>,
) -> Result<Json<CommandStatusDto>, AppError> {
    let id_for_handle = command_id.clone();
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.command_status(&id_for_handle)
    })
    .await?
    .ok_or_else(|| AppError::not_found(format!("unknown command id: {command_id}")))?;
    Ok(Json(status))
}

#[utoipa::path(
    post,
    path = "/api/control/step-batches",
    tag = "control",
    request_body = CreateStepBatchRequestBody,
    responses(
        (status = 200, description = "Retained reservation; no scientific step is submitted", body = StepBatchDto),
        (status = 400, body = ErrorResponse),
        (status = 409, body = ErrorResponse),
        (status = 503, body = ErrorResponse)
    )
)]
async fn post_step_batch(
    State(state): State<ApiState>,
    headers: HeaderMap,
    bytes: axum::body::Bytes,
) -> Result<Json<StepBatchDto>, AppError> {
    require_lab_session(&headers, state.handle.session_id())?;
    require_json_content_type(&headers, &bytes)?;
    if bytes.iter().find(|byte| !byte.is_ascii_whitespace()) != Some(&b'{') {
        return Err(AppError::bad_request(
            "step batch reservation requires a JSON object",
        ));
    }
    let request: CreateStepBatchRequestBody = serde_json::from_slice(&bytes).map_err(|error| {
        AppError::bad_request(format!("invalid step batch reservation: {error}"))
    })?;
    let batch = run_control(ControlWorkLane::Command, move || {
        state
            .handle
            .create_step_batch(request.count, request.idempotency_key.as_deref())
    })
    .await?;
    Ok(Json(batch))
}

#[utoipa::path(
    post,
    path = "/api/control/step-batches/{batch_id}/advance",
    tag = "control",
    params(("batch_id" = String, Path, description = "Exact retained batch identity")),
    request_body(content = Option<String>, content_type = "text/plain", description = "Leave empty. Only whitespace is accepted."),
    responses(
        (status = 200, description = "Bounded progress and the last attempted constituent; resume only this identity", body = StepBatchDto),
        (status = 400, body = ErrorResponse),
        (status = 404, body = ErrorResponse),
        (status = 503, body = ErrorResponse)
    )
)]
async fn post_step_batch_advance(
    State(state): State<ApiState>,
    headers: HeaderMap,
    axum::extract::Path(batch_id): axum::extract::Path<String>,
    bytes: axum::body::Bytes,
) -> Result<Json<StepBatchDto>, AppError> {
    require_lab_session(&headers, state.handle.session_id())?;
    if !bytes.iter().all(u8::is_ascii_whitespace) {
        return Err(AppError::bad_request(
            "batch advance accepts an empty body and only the retained batch identity",
        ));
    }
    let batch = run_control(ControlWorkLane::Command, move || {
        state.handle.advance_step_batch(&batch_id)
    })
    .await?;
    Ok(Json(batch))
}

#[utoipa::path(
    get,
    path = "/api/control/step-batches/{batch_id}",
    tag = "control",
    params(
        ("batch_id" = String, Path, description = "Exact retained batch identity"),
        StepBatchPageQuery
    ),
    responses(
        (status = 200, description = "Bounded retained receipts; reading never submits a step", body = StepBatchDto),
        (status = 400, body = ErrorResponse),
        (status = 404, body = ErrorResponse),
        (status = 503, body = ErrorResponse)
    )
)]
async fn get_step_batch(
    State(state): State<ApiState>,
    headers: HeaderMap,
    axum::extract::Path(batch_id): axum::extract::Path<String>,
    page: Result<
        axum::extract::Query<StepBatchPageQuery>,
        axum::extract::rejection::QueryRejection,
    >,
) -> Result<Json<StepBatchDto>, AppError> {
    require_lab_session(&headers, state.handle.session_id())?;
    let axum::extract::Query(page) = page.map_err(|error| {
        AppError::bad_request(format!("invalid step batch pagination: {error}"))
    })?;
    let batch = run_control(ControlWorkLane::Command, move || {
        state
            .handle
            .step_batch_status(&batch_id, page.offset, page.limit)
    })
    .await?;
    Ok(Json(batch))
}

#[utoipa::path(
    post,
    path = "/api/pause",
    tag = "control",
    responses((status = 200, body = CommandStatusDto))
)]
async fn post_pause(
    State(state): State<ApiState>,
    headers: HeaderMap,
) -> Result<Json<CommandStatusDto>, AppError> {
    let key = idempotency_key(&headers);
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.pause(key.as_deref())
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    post,
    path = "/api/v1/map/generate",
    tag = "map",
    request_body(content = Option<MapGenerateRequestBody>, description = "Optional map generator configuration"),
    responses((status = 200, description = "Generated MapArtifact"))
)]
async fn post_map_generate(
    State(state): State<ApiState>,
    headers: HeaderMap,
    bytes: axum::body::Bytes,
) -> Result<Json<Value>, AppError> {
    require_json_content_type(&headers, &bytes)?;
    let req: MapGenerateRequestBody = if bytes.iter().all(u8::is_ascii_whitespace) {
        MapGenerateRequestBody::default()
    } else {
        serde_json::from_slice(&bytes).map_err(|error| {
            AppError::bad_request(format!("invalid map generate request payload: {error}"))
        })?
    };

    let generator_config = req.generator_config()?;

    let artifact = run_control(ControlWorkLane::Work, move || {
        let (def_w, def_h, def_cell) = state
            .handle
            .read_snapshot()
            .map(|s| {
                (
                    s.layers.terrain.width,
                    s.layers.terrain.height,
                    s.layers.terrain.cell_size,
                )
            })
            .unwrap_or((100, 100, 50));
        let width = req.width.unwrap_or(def_w);
        let height = req.height.unwrap_or(def_h);
        let cell_size = req.cell_size.or(Some(def_cell));
        let seed = req.seed.unwrap_or(0x5a4f_4d41);
        state
            .handle
            .generate_map(width, height, cell_size, seed, generator_config)
    })
    .await?;

    let val = serde_json::to_value(&artifact).map_err(|e| AppError::internal(e.to_string()))?;
    Ok(Json(val))
}

#[utoipa::path(
    post,
    path = "/api/v1/map/apply",
    tag = "map",
    request_body = MapApplyRequestBody,
    responses((status = 200, body = CommandStatusDto))
)]
async fn post_map_apply(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(payload): Json<MapApplyRequestBody>,
) -> Result<Json<CommandStatusDto>, AppError> {
    let key = idempotency_key(&headers).or(payload.idempotency_key);
    let artifact = parse_map_artifact(&payload.artifact)?;

    let status = run_control(ControlWorkLane::Work, move || {
        state.handle.apply_map(
            artifact,
            payload.existing_agent_policy.into(),
            payload.expected_scientific_revision,
            key.as_deref(),
        )
    })
    .await?;

    Ok(Json(status))
}

#[utoipa::path(
    post,
    path = "/api/control/intervene",
    tag = "control",
    request_body = InterveneRequestBody,
    responses((status = 200, body = CommandStatusDto))
)]
async fn post_control_intervene(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(payload): Json<InterveneRequestBody>,
) -> Result<Json<CommandStatusDto>, AppError> {
    let key = idempotency_key(&headers).or(payload.idempotency_key.clone());
    let command = parse_intervention_command(&payload)?;

    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.intervene(command, key.as_deref())
    })
    .await?;

    Ok(Json(status))
}

#[utoipa::path(
    post,
    path = "/api/control/browser-intervention",
    tag = "control",
    request_body = Object,
    responses(
        (status = 200, body = Object, description = "Exact two-axis owner receipt; applied means queued for the next scientific tick"),
        (status = 400, body = ErrorResponse),
        (status = 409, body = ErrorResponse, description = "Source changed, owner is not paused, or retry payload conflicts"),
        (status = 503, body = ErrorResponse, description = "Admission outcome may be unknown; retain and retry the identical request")
    )
)]
async fn post_browser_intervention(
    State(state): State<ApiState>,
    Json(request): Json<scriptbots_runtime::remote::BrowserInterventionRequest>,
) -> Result<Json<scriptbots_runtime::remote::BrowserInterventionReceipt>, AppError> {
    run_control(ControlWorkLane::Command, move || {
        state.handle.browser_intervene(&request)
    })
    .await
    .map(Json)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BrowserInterventionStatusQuery {
    session_id: String,
}

#[utoipa::path(
    get,
    path = "/api/control/browser-intervention/{command_id}",
    tag = "control",
    params(
        ("command_id" = String, Path, description = "Exact command identity returned by submission"),
        ("session_id" = String, Query, description = "Exact immutable host session")
    ),
    responses(
        (status = 200, body = Object, description = "Retained canonical application and journal status"),
        (status = 404, body = ErrorResponse, description = "No retained receipt; absence does not prove non-admission"),
        (status = 409, body = ErrorResponse),
        (status = 503, body = ErrorResponse)
    )
)]
async fn get_browser_intervention_status(
    State(state): State<ApiState>,
    axum::extract::Path(command_id): axum::extract::Path<String>,
    axum::extract::Query(query): axum::extract::Query<BrowserInterventionStatusQuery>,
) -> Result<Json<scriptbots_runtime::remote::BrowserInterventionReceipt>, AppError> {
    run_control(ControlWorkLane::Command, move || {
        state
            .handle
            .browser_intervention_status(&command_id, &query.session_id)
    })
    .await?
    .map(Json)
    .ok_or_else(|| AppError::not_found("no retained command receipt; admission remains unknown"))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BrowserInterventionHistoryQuery {
    session_id: String,
    epoch: String,
    after_seq: String,
    limit: usize,
}

#[utoipa::path(
    get,
    path = "/api/interventions/browser",
    tag = "control",
    params(
        ("session_id" = String, Query, description = "Exact displayed host session"),
        ("epoch" = String, Query, description = "Exact displayed evolution epoch"),
        ("after_seq" = String, Query, description = "Exclusive exact audit cursor, initially 0"),
        ("limit" = usize, Query, description = "Page size from 1 through 64")
    ),
    responses(
        (status = 200, body = Object, description = "Bounded global observed effects and exact retention gap; no per-command attribution"),
        (status = 400, body = ErrorResponse),
        (status = 409, body = ErrorResponse)
    )
)]
async fn get_browser_intervention_history(
    State(state): State<ApiState>,
    axum::extract::Query(query): axum::extract::Query<BrowserInterventionHistoryQuery>,
) -> Result<Json<scriptbots_runtime::remote::BrowserInterventionHistory>, AppError> {
    run_control(ControlWorkLane::Work, move || {
        state.handle.browser_intervention_history(
            &query.session_id,
            &query.epoch,
            &query.after_seq,
            query.limit,
        )
    })
    .await
    .map(Json)
}

/// The client-supplied idempotency key from an MCP tool call, if any.
///
/// Same absent-is-absent rule as the HTTP header: a blank string is not a key.
/// MCP carries it as a tool argument because there is no header to hang it on,
/// but the guarantee is identical, which is the point of wiring all the
/// transports in one change rather than one at a time (bd-k7nq).
fn mcp_idempotency_key(arguments: &serde_json::Map<String, Value>) -> Option<String> {
    let value = arguments.get("idempotency_key")?.as_str()?.trim();
    (!value.is_empty()).then(|| value.to_owned())
}

/// The client-supplied idempotency key, if any.
///
/// `Idempotency-Key` is the conventional HTTP spelling, so clients and proxies
/// already understand it. A blank or non-ASCII value is treated as absent
/// rather than as a key: keying on an empty string would make every unkeyed
/// retry collide with every other one, which is worse than not keying at all
/// (bd-k7nq).
fn idempotency_key(headers: &HeaderMap) -> Option<String> {
    let value = headers
        .get("Idempotency-Key")
        .or_else(|| headers.get("X-Idempotency-Key"))?
        .to_str()
        .ok()?
        .trim();
    (!value.is_empty()).then(|| value.to_owned())
}

#[utoipa::path(
    post,
    path = "/api/resume",
    tag = "control",
    responses((status = 200, body = CommandStatusDto))
)]
async fn post_resume(
    State(state): State<ApiState>,
    headers: HeaderMap,
) -> Result<Json<CommandStatusDto>, AppError> {
    let key = idempotency_key(&headers);
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.resume(key.as_deref())
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    post,
    path = "/api/step",
    tag = "control",
    request_body(content = Option<StepRequestBody>, description = "Optional step configuration"),
    responses((status = 200, body = CommandStatusDto))
)]
async fn post_step(
    State(state): State<ApiState>,
    headers: HeaderMap,
    bytes: axum::body::Bytes,
) -> Result<Json<CommandStatusDto>, AppError> {
    require_json_content_type(&headers, &bytes)?;
    let count = parse_step_count(&bytes)?;
    // A single step keeps its command receipt. Multi-step callers must reserve
    // a batch and advance its exact identity so partial progress remains visible.
    let key = idempotency_key(&headers);
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.step_count(count, key.as_deref())
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    post,
    path = "/api/speed",
    tag = "control",
    request_body = SpeedRequestBody,
    responses((status = 200, body = CommandStatusDto))
)]
async fn post_speed(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<SpeedRequestBody>,
) -> Result<Json<CommandStatusDto>, AppError> {
    let key = idempotency_key(&headers);
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.set_speed(body.speed, key.as_deref())
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    get,
    path = "/api/status",
    tag = "control",
    responses((status = 200, body = SimulationStatusDto))
)]
async fn get_status(State(state): State<ApiState>) -> Result<Json<SimulationStatusDto>, AppError> {
    let status = run_control(ControlWorkLane::Command, move || state.handle.status()).await?;
    Ok(Json(status))
}

#[utoipa::path(
    get,
    path = "/api/v1/owner/status",
    tag = "control",
    params(
        ("X-ScriptBots-Session" = Option<String>, Header, description = "Exact canonical decimal host session negotiated by the browser stream")
    ),
    responses(
        (status = 200, description = "Read-only canonical owner health with exact decimal identities and bounded diagnostics", body = RemoteOwnerStatusDto),
        (status = 400, description = "Malformed expected owner identity"),
        (status = 409, description = "Expected owner session differs from this host"),
        (status = 503, description = "Owner observation temporarily unavailable")
    )
)]
async fn get_v1_owner_status(
    State(state): State<ApiState>,
) -> Result<Json<RemoteOwnerStatusDto>, AppError> {
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.remote_owner_status()
    })
    .await?;
    Ok(Json(status))
}

/// Query parameters for paginated list endpoints.
#[derive(Debug, Clone, Deserialize, utoipa::IntoParams)]
pub struct PaginationQueryParams {
    /// Maximum items to return (1..=100, default 20)
    pub limit: Option<usize>,
    /// Opaque pagination offset cursor
    pub cursor: Option<String>,
}

#[utoipa::path(
    get,
    path = "/api/version",
    tag = "system",
    responses((status = 200, body = ApiVersionDto))
)]
async fn get_version(State(state): State<ApiState>) -> Result<Json<ApiVersionDto>, AppError> {
    let version = run_control(ControlWorkLane::Command, move || Ok(state.handle.version())).await?;
    Ok(Json(version))
}

#[utoipa::path(
    get,
    path = "/api/v1/version",
    tag = "system",
    responses((status = 200, body = ApiVersionDto))
)]
async fn get_v1_version(State(state): State<ApiState>) -> Result<Json<ApiVersionDto>, AppError> {
    let version = run_control(ControlWorkLane::Command, move || Ok(state.handle.version())).await?;
    Ok(Json(version))
}

#[utoipa::path(
    get,
    path = "/api/schema",
    tag = "system",
    responses((status = 200, body = ApiSchemaDto))
)]
async fn get_schema(State(state): State<ApiState>) -> Result<Json<ApiSchemaDto>, AppError> {
    let schema = run_control(ControlWorkLane::Command, move || Ok(state.handle.schema())).await?;
    Ok(Json(schema))
}

#[utoipa::path(
    get,
    path = "/api/v1/schema",
    tag = "system",
    responses((status = 200, body = ApiSchemaDto))
)]
async fn get_v1_schema(State(state): State<ApiState>) -> Result<Json<ApiSchemaDto>, AppError> {
    let schema = run_control(ControlWorkLane::Command, move || Ok(state.handle.schema())).await?;
    Ok(Json(schema))
}

#[utoipa::path(
    post,
    path = "/api/v1/experiments",
    tag = "experiments",
    request_body = ExperimentCreateRequest,
    responses(
        (status = 201, body = ExperimentBatchStatusDto),
        (status = 503, description = "Shared experiment run-slot capacity exhausted; no worker admitted")
    )
)]
async fn post_v1_experiments(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(mut body): Json<ExperimentCreateRequest>,
) -> Result<(StatusCode, Json<ExperimentBatchStatusDto>), AppError> {
    if body.idempotency_key.is_none() {
        body.idempotency_key = idempotency_key(&headers);
    }
    let status = run_control(ControlWorkLane::Work, move || {
        state.handle.create_experiment(body)
    })
    .await?;
    Ok((StatusCode::CREATED, Json(status)))
}

#[utoipa::path(
    get,
    path = "/api/v1/experiments",
    tag = "experiments",
    params(PaginationQueryParams),
    responses((status = 200, body = PaginatedExperimentsResponse))
)]
async fn get_v1_experiments(
    State(state): State<ApiState>,
    axum::extract::Query(params): axum::extract::Query<PaginationQueryParams>,
) -> Result<Json<PaginatedExperimentsResponse>, AppError> {
    let res = run_control(ControlWorkLane::Work, move || {
        state
            .handle
            .list_experiments(params.limit, params.cursor.as_deref())
    })
    .await?;
    Ok(Json(res))
}

#[utoipa::path(
    get,
    path = "/api/v1/experiments/{experiment_id}",
    tag = "experiments",
    params(("experiment_id" = String, Path, description = "Unique experiment identifier")),
    responses((status = 200, body = ExperimentBatchStatusDto))
)]
async fn get_v1_experiment_by_id(
    State(state): State<ApiState>,
    axum::extract::Path(experiment_id): axum::extract::Path<String>,
) -> Result<Json<ExperimentBatchStatusDto>, AppError> {
    let status = run_control(ControlWorkLane::Work, move || {
        state.handle.get_experiment(&experiment_id)
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    get,
    path = "/api/v1/experiments/{experiment_id}/runs/{run_id}/artifacts",
    tag = "experiments",
    params(
        ("experiment_id" = String, Path, description = "Exact admitted experiment identity"),
        ("run_id" = String, Path, description = "Completed run belonging to this experiment")
    ),
    responses(
        (status = 200, description = "Source-verified inventory of at most 33 files and 48 MiB, including the manifest; use each artifact ID with the existing download route", body = ExperimentRunArtifactsDto),
        (status = 400, description = "Invalid experiment or run identity"),
        (status = 404, description = "Experiment or run not found"),
        (status = 409, description = "Selected run is incomplete or its published identity changed"),
        (status = 413, description = "Artifact count, byte total or 256 KiB inventory response bound exceeded"),
        (status = 500, description = "Saved plan, final owner or artifact evidence failed verification"),
        (status = 503, description = "Bounded control work capacity is busy")
    )
)]
async fn get_v1_experiment_run_artifacts(
    State(state): State<ApiState>,
    axum::extract::Path((experiment_id, run_id)): axum::extract::Path<(String, String)>,
) -> Result<Json<ExperimentRunArtifactsDto>, AppError> {
    let inventory = run_control(ControlWorkLane::Work, move || {
        state
            .handle
            .get_experiment_run_artifacts(&experiment_id, &run_id)
    })
    .await?;
    Ok(Json(inventory))
}

/// Compare one measured endpoint across two verified completed variant cohorts.
#[derive(Debug, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct ExperimentComparisonRequest {
    /// Exact variant ID used as the control arm.
    baseline_variant: String,
    /// Distinct variant ID; differences are challenger minus baseline.
    challenger_variant: String,
    /// Canonical endpoint metric, for example `alive_agents`.
    metric: String,
}

/// MCP carries the experiment identity in its argument object rather than a URL.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct McpExperimentComparisonRequest {
    experiment_id: String,
    baseline_variant: String,
    challenger_variant: String,
    metric: String,
}

/// Compare a bounded rectangular family with one joint multiplicity correction.
#[derive(Debug, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct ExperimentComparisonFamilyRequest {
    /// Exact variant ID used as the control arm for every comparison.
    baseline_variant: String,
    /// One to seven distinct non-baseline variants, in the report's arm order.
    challenger_variants: Vec<String>,
    /// Distinct canonical endpoints, in the report's metric order.
    metrics: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct McpExperimentComparisonFamilyRequest {
    experiment_id: String,
    baseline_variant: String,
    challenger_variants: Vec<String>,
    metrics: Vec<String>,
}

// Pair and family requests share ingress capacity. The canonical control service
// separately holds its analysis lease across every transport and saved-run read.
static EXPERIMENT_COMPARISON_REQUEST_SLOT: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(1);

#[utoipa::path(
    post,
    path = "/api/v1/experiments/{experiment_id}/compare",
    tag = "experiments",
    params(("experiment_id" = String, Path, description = "Unique experiment identifier")),
    request_body = ExperimentComparisonRequest,
    responses(
        (status = 200, description = "Verified matched-seed endpoint comparison; one-pair cohorts are explicitly descriptive only", body = ExperimentComparisonDto),
        (status = 400, description = "Invalid identities, equal variants or unsupported metric"),
        (status = 404, description = "Experiment or variant not found"),
        (status = 409, description = "Incomplete cohort or unavailable endpoint metric"),
        (status = 413, description = "Request exceeds the 4 KiB body limit"),
        (status = 422, description = "Malformed request fields"),
        (status = 500, description = "Saved status or artifact evidence failed verification"),
        (status = 503, description = "Comparison capacity is already in use")
    )
)]
async fn post_v1_experiment_compare(
    State(state): State<ApiState>,
    axum::extract::Path(experiment_id): axum::extract::Path<String>,
    Json(body): Json<ExperimentComparisonRequest>,
) -> Result<Json<ExperimentComparisonDto>, AppError> {
    // Bound requests before offloading, including while the blocking pool is
    // occupied. The shared control service separately bounds actual analysis
    // across HTTP and terminal callers. Hold this permit in the worker so a
    // dropped HTTP response cannot release admission while work still runs.
    let permit = EXPERIMENT_COMPARISON_REQUEST_SLOT.try_acquire().map_err(|_| {
        AppError::service_unavailable(
            "an experiment comparison request is already waiting or running; retry after it finishes",
        )
    })?;
    let comparison = run_control(ControlWorkLane::Work, move || {
        let _permit = permit;
        state.handle.compare_experiment_variants(
            &experiment_id,
            &body.baseline_variant,
            &body.challenger_variant,
            &body.metric,
        )
    })
    .await?;
    Ok(Json(comparison))
}

#[utoipa::path(
    post,
    path = "/api/v1/experiments/{experiment_id}/compare-family",
    tag = "experiments",
    params(("experiment_id" = String, Path, description = "Unique experiment identifier")),
    request_body = ExperimentComparisonFamilyRequest,
    responses(
        (status = 200, description = "Complete verified challenger-by-metric family with joint correction and exact source provenance; single-seed results are descriptive only", body = ExperimentComparisonFamilyDto),
        (status = 400, description = "Invalid or duplicate variants/metrics, empty selection, or more than seven challengers"),
        (status = 404, description = "Experiment or selected variant not found"),
        (status = 409, description = "Incomplete cohort or unavailable endpoint metric"),
        (status = 413, description = "Request exceeds 4 KiB or response exceeds 256 KiB"),
        (status = 422, description = "Malformed request fields"),
        (status = 500, description = "Saved status or artifact evidence failed verification"),
        (status = 503, description = "Comparison capacity is already in use")
    )
)]
async fn post_v1_experiment_compare_family(
    State(state): State<ApiState>,
    axum::extract::Path(experiment_id): axum::extract::Path<String>,
    Json(body): Json<ExperimentComparisonFamilyRequest>,
) -> Result<Json<ExperimentComparisonFamilyDto>, AppError> {
    let permit = EXPERIMENT_COMPARISON_REQUEST_SLOT.try_acquire().map_err(|_| {
        AppError::service_unavailable(
            "an experiment comparison request is already waiting or running; retry after it finishes",
        )
    })?;
    let family = run_control(ControlWorkLane::Work, move || {
        let _permit = permit;
        let challengers = body
            .challenger_variants
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let metrics = body.metrics.iter().map(String::as_str).collect::<Vec<_>>();
        state.handle.compare_experiment_family(
            &experiment_id,
            &body.baseline_variant,
            &challengers,
            &metrics,
        )
    })
    .await?;
    Ok(Json(family))
}

#[utoipa::path(
    post,
    path = "/api/v1/experiments/{experiment_id}/cancel",
    tag = "experiments",
    params(("experiment_id" = String, Path, description = "Unique experiment identifier")),
    responses((status = 200, body = ExperimentBatchStatusDto))
)]
async fn post_v1_experiment_cancel(
    State(state): State<ApiState>,
    axum::extract::Path(experiment_id): axum::extract::Path<String>,
) -> Result<Json<ExperimentBatchStatusDto>, AppError> {
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.cancel_experiment(&experiment_id)
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    post,
    path = "/api/v1/experiments/{experiment_id}/resume",
    tag = "experiments",
    params(("experiment_id" = String, Path, description = "Unique experiment identifier")),
    responses(
        (status = 200, body = ExperimentBatchStatusDto),
        (status = 503, description = "Shared experiment run-slot capacity exhausted; saved job remains stopped")
    )
)]
async fn post_v1_experiment_resume(
    State(state): State<ApiState>,
    axum::extract::Path(experiment_id): axum::extract::Path<String>,
) -> Result<Json<ExperimentBatchStatusDto>, AppError> {
    let status = run_control(ControlWorkLane::Work, move || {
        state.handle.resume_experiment(&experiment_id)
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    post,
    path = "/api/v1/experiments/{experiment_id}/retry-failed",
    tag = "experiments",
    params(("experiment_id" = String, Path, description = "Unique experiment identifier")),
    request_body = ExperimentRetryFailedRequest,
    responses(
        (status = 200, description = "Failed runs admitted from verified saved owner cuts; poll status for completion", body = ExperimentBatchStatusDto),
        (status = 400, description = "Missing or malformed generation guard"),
        (status = 404, description = "Experiment not found"),
        (status = 409, description = "Observed generation changed, experiment is running, or retry evidence is unavailable"),
        (status = 413, description = "Request exceeds the 4 KiB body limit"),
        (status = 415, description = "Request body must use a JSON content type"),
        (status = 500, description = "Saved status or owner evidence failed verification"),
        (status = 503, description = "Execution capacity exhausted; failed runs remain unchanged")
    )
)]
async fn post_v1_experiment_retry_failed(
    State(state): State<ApiState>,
    axum::extract::Path(experiment_id): axum::extract::Path<String>,
    headers: HeaderMap,
    bytes: axum::body::Bytes,
) -> Result<Json<ExperimentBatchStatusDto>, AppError> {
    require_json_content_type(&headers, &bytes)?;
    if bytes.len() > 4096 {
        return Err(AppError::payload_too_large(
            "experiment failed-run retry request exceeds 4096 bytes",
        ));
    }
    if bytes.iter().find(|byte| !byte.is_ascii_whitespace()) != Some(&b'{') {
        return Err(AppError::bad_request(
            "experiment failed-run retry request must be a JSON object with expected_generation",
        ));
    }
    let body: ExperimentRetryFailedRequest = serde_json::from_slice(&bytes).map_err(|error| {
        AppError::bad_request(format!(
            "invalid experiment failed-run retry request: {error}"
        ))
    })?;
    let status = run_control(ControlWorkLane::Work, move || {
        state
            .handle
            .retry_failed_experiment(&experiment_id, body.expected_generation)
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    post,
    path = "/api/v1/checkpoints",
    tag = "checkpoints",
    request_body(content = Option<CheckpointCreateRequest>, description = "Optional checkpoint creation configuration"),
    responses((status = 201, body = CheckpointMetadataDto))
)]
async fn post_v1_checkpoints(
    State(state): State<ApiState>,
    headers: HeaderMap,
    bytes: axum::body::Bytes,
) -> Result<(StatusCode, Json<CheckpointMetadataDto>), AppError> {
    require_json_content_type(&headers, &bytes)?;
    let mut body: CheckpointCreateRequest =
        if bytes.is_empty() || bytes.iter().all(u8::is_ascii_whitespace) {
            CheckpointCreateRequest::default()
        } else {
            serde_json::from_slice(&bytes)
                .map_err(|e| AppError::bad_request(format!("invalid checkpoint request: {e}")))?
        };
    if body.idempotency_key.is_none() {
        body.idempotency_key = idempotency_key(&headers);
    }
    let meta = run_control(ControlWorkLane::Work, move || {
        state.handle.create_checkpoint(body)
    })
    .await?;
    Ok((StatusCode::CREATED, Json(meta)))
}

#[utoipa::path(
    get,
    path = "/api/v1/checkpoints",
    tag = "checkpoints",
    params(PaginationQueryParams),
    responses((status = 200, body = PaginatedCheckpointsResponse))
)]
async fn get_v1_checkpoints(
    State(state): State<ApiState>,
    axum::extract::Query(params): axum::extract::Query<PaginationQueryParams>,
) -> Result<Json<PaginatedCheckpointsResponse>, AppError> {
    let res = run_control(ControlWorkLane::Work, move || {
        state
            .handle
            .list_checkpoints(params.limit, params.cursor.as_deref())
    })
    .await?;
    Ok(Json(res))
}

#[utoipa::path(
    get,
    path = "/api/v1/checkpoints/{checkpoint_id}",
    tag = "checkpoints",
    params(("checkpoint_id" = String, Path, description = "Unique checkpoint identifier")),
    responses((status = 200, body = CheckpointMetadataDto))
)]
async fn get_v1_checkpoint_by_id(
    State(state): State<ApiState>,
    axum::extract::Path(checkpoint_id): axum::extract::Path<String>,
) -> Result<Json<CheckpointMetadataDto>, AppError> {
    let meta = run_control(ControlWorkLane::Work, move || {
        state.handle.get_checkpoint(&checkpoint_id)
    })
    .await?;
    Ok(Json(meta))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointCanvasQuery {
    session_id: String,
}

impl CheckpointCanvasQuery {
    fn session(&self) -> Result<scriptbots_runtime::HostSessionId, AppError> {
        checkpoint_query_decimal(&self.session_id, "checkpoint canvas session_id")
            .map(scriptbots_runtime::HostSessionId::new)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointReplayQuery {
    session_id: String,
    target_tick: String,
}

impl CheckpointReplayQuery {
    fn target_for(
        &self,
        handle: &ControlHandle,
    ) -> Result<(scriptbots_runtime::HostSessionId, u64), AppError> {
        let session = scriptbots_runtime::HostSessionId::new(checkpoint_query_decimal(
            &self.session_id,
            "checkpoint replay session_id",
        )?);
        let tick = checkpoint_query_decimal(&self.target_tick, "checkpoint replay target_tick")?;
        if handle.session_id() != session {
            return Err(AppError::conflict(
                "checkpoint replay host session changed; reconnect before reviewing history",
            ));
        }
        Ok((session, tick))
    }
}

#[utoipa::path(
    get,
    path = "/api/v1/replay/source",
    tag = "checkpoints",
    params(
        ("session_id" = String, Query, description = "Exact decimal session of the connected owner"),
        ("target_tick" = String, Query, description = "Exact decimal historical tick"),
        ("X-ScriptBots-Session" = Option<String>, Header, description = "Session negotiated by the remote stream")
    ),
    responses(
        (status = 200, description = "Nearest acknowledged checkpoint at or before the target; replay still verifies the artifact and interval", body = CheckpointMetadataDto),
        (status = 400, description = "Invalid session or target tick"),
        (status = 404, description = "No acknowledged source at or before that tick"),
        (status = 409, description = "The owner session changed")
    )
)]
async fn get_v1_replay_source(
    State(state): State<ApiState>,
    axum::extract::Query(query): axum::extract::Query<CheckpointReplayQuery>,
) -> Result<Json<CheckpointMetadataDto>, AppError> {
    let (_, target_tick) = query.target_for(&state.handle)?;
    let source = run_control(ControlWorkLane::Work, move || {
        state.handle.event_replay_source(target_tick)
    })
    .await?;
    Ok(Json(source))
}

fn checkpoint_query_decimal(value: &str, field: &str) -> Result<u64, AppError> {
    value
        .parse::<u64>()
        .ok()
        .filter(|parsed| parsed.to_string() == value)
        .ok_or_else(|| {
            AppError::bad_request(format!("{field} must be a canonical u64 decimal string"))
        })
}

/// Bounded saved-archive discovery; integer identities remain decimal strings.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct CheckpointArchiveResponse {
    schema: String,
    session_id: String,
    checkpoint: CheckpointMetadataDto,
    source_checksum: String,
    archive: Option<CheckpointArchiveMetadata>,
    availability: String,
    population_headroom: usize,
    items: Vec<CheckpointArchiveElite>,
    offset: usize,
    next_cursor: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct CheckpointArchiveMetadata {
    space_version: u16,
    quality_metric: String,
    total_cells: String,
    occupied_cells: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct CheckpointArchiveElite {
    cell_id: String,
    agent_uid: String,
    inserted_tick: String,
    generation: u32,
    quality: f32,
    brain_family: String,
    genome_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct CheckpointArchiveSelection {
    cell_id: String,
    agent_uid: String,
    genome_hash: String,
    source_checksum: String,
    placement_seed: String,
}

/// The admission source has the same fields as a saved descriptor, with strict
/// nested decoding so an unrecognized input cannot disappear from retry identity.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct CheckpointArchiveSource {
    checkpoint_id: String,
    tick: u64,
    agent_count: usize,
    world_digest_v1: String,
    byte_size: u64,
    checksum_blake3: String,
    checksum_sha256: String,
    schema: String,
    created_at_utc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    description: Option<String>,
}

impl From<CheckpointArchiveSource> for CheckpointMetadataDto {
    fn from(source: CheckpointArchiveSource) -> Self {
        Self {
            checkpoint_id: source.checkpoint_id,
            tick: source.tick,
            agent_count: source.agent_count,
            world_digest_v1: source.world_digest_v1,
            byte_size: source.byte_size,
            checksum_blake3: source.checksum_blake3,
            checksum_sha256: source.checksum_sha256,
            schema: source.schema,
            created_at_utc: source.created_at_utc,
            description: source.description,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct CheckpointArchiveBranchRequest {
    session_id: String,
    checkpoint: CheckpointArchiveSource,
    branch_name: String,
    ticks: u64,
    archive_selection: CheckpointArchiveSelection,
    idempotency_key: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointArchiveQuery {
    session_id: String,
    cursor: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct McpCheckpointArchiveRequest {
    checkpoint_id: String,
    session_id: String,
    cursor: Option<String>,
}

fn archive_decimal(value: &str, field: &str) -> Result<u64, ControlError> {
    value
        .parse::<u64>()
        .ok()
        .filter(|parsed| value.len() <= 20 && parsed.to_string() == value)
        .ok_or_else(|| {
            ControlError::BadRequest(format!("{field} must be a canonical u64 decimal string"))
        })
}

fn archive_session(
    handle: &ControlHandle,
    value: &str,
) -> Result<scriptbots_runtime::HostSessionId, ControlError> {
    let expected = scriptbots_runtime::HostSessionId::new(archive_decimal(value, "session_id")?);
    if handle.session_id() != expected {
        return Err(ControlError::Conflict(
            "saved archive belongs to another owner session; reconnect before using it".into(),
        ));
    }
    Ok(expected)
}

fn archive_hash(value: &str, field: &str) -> Result<[u8; 32], ControlError> {
    if value.len() != 64
        || !value.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(ControlError::BadRequest(format!(
            "{field} must contain exactly 64 lowercase hexadecimal digits"
        )));
    }
    let mut hash = [0; 32];
    for (index, byte) in hash.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
            .map_err(|error| ControlError::BadRequest(format!("{field}: {error}")))?;
    }
    Ok(hash)
}

fn archive_hex(hash: &[u8; 32]) -> String {
    hash.iter().map(|byte| format!("{byte:02x}")).collect()
}

impl CheckpointArchiveSelection {
    fn decode(&self) -> Result<scriptbots_runtime::lab_workflows::LabArchiveSelection, ControlError> {
        Ok(scriptbots_runtime::lab_workflows::LabArchiveSelection {
            cell_id: archive_decimal(&self.cell_id, "cell_id")?,
            agent_uid: archive_decimal(&self.agent_uid, "agent_uid")?,
            genome_hash: archive_hash(&self.genome_hash, "genome_hash")?,
            source_checksum: archive_hash(&self.source_checksum, "source_checksum")?,
            placement_seed: archive_decimal(&self.placement_seed, "placement_seed")?,
        })
    }
}

fn checkpoint_archive_response(
    handle: &ControlHandle,
    checkpoint_id: &str,
    session_id: &str,
    cursor: Option<&str>,
) -> Result<CheckpointArchiveResponse, ControlError> {
    use scriptbots_runtime::lab_workflows::{
        LabArchiveAvailability, LabBranchCapabilities, LabCheckpoint,
    };

    let expected_session = archive_session(handle, session_id)?;
    let (checkpoint, page) = handle.checkpoint_archive_bounded(checkpoint_id, cursor)?;
    let expected = LabCheckpoint {
        checkpoint_id: checkpoint.checkpoint_id.clone(),
        tick: checkpoint.tick,
        agent_count: checkpoint.agent_count,
        byte_size: checkpoint.byte_size,
        world_digest: checkpoint.world_digest_v1.clone(),
    };
    let capabilities = LabBranchCapabilities {
        max_ticks: MAX_CHECKPOINT_BRANCH_TICKS,
        max_population: usize::try_from(crate::branch_study::MAX_STUDY_POPULATION)
            .map_err(|error| ControlError::Serialization(error.to_string()))?,
    };
    if !page.is_valid(&capabilities)
        || page.checkpoint != expected
        || archive_hex(&page.source_checksum) != checkpoint.checksum_blake3
        || handle.session_id() != expected_session
    {
        return Err(ControlError::Conflict(
            "saved archive page differs from its exact selected source".into(),
        ));
    }
    let response = CheckpointArchiveResponse {
        schema: "scriptbots.checkpoint-archive.v1".into(),
        session_id: expected_session.get().to_string(),
        checkpoint,
        source_checksum: archive_hex(&page.source_checksum),
        archive: page.archive.map(|archive| CheckpointArchiveMetadata {
            space_version: archive.space_version,
            quality_metric: archive.quality_metric,
            total_cells: archive.total_cells.to_string(),
            occupied_cells: archive.occupied_cells,
        }),
        availability: match page.availability {
            LabArchiveAvailability::Available => "available",
            LabArchiveAvailability::RawCheckpoint => "raw_checkpoint",
            LabArchiveAvailability::Disabled => "disabled",
            LabArchiveAvailability::Empty => "empty",
            LabArchiveAvailability::PopulationLimit => "population_limit",
        }.into(),
        population_headroom: page.population_headroom,
        items: page.items.into_iter().map(|elite| CheckpointArchiveElite {
            cell_id: elite.cell_id.to_string(),
            agent_uid: elite.agent_uid.to_string(),
            inserted_tick: elite.inserted_tick.to_string(),
            generation: elite.generation,
            quality: elite.quality,
            brain_family: elite.brain_family,
            genome_hash: archive_hex(&elite.genome_hash),
        }).collect(),
        offset: page.offset,
        next_cursor: page.next_cursor,
    };
    if serde_json::to_vec(&response).map_err(|error| ControlError::Serialization(error.to_string()))?.len()
        > MAX_CHECKPOINT_BRANCH_REQUEST_BYTES
    {
        return Err(ControlError::PayloadTooLarge(
            "saved archive page exceeds its 16 KiB transport bound".into(),
        ));
    }
    Ok(response)
}

fn checkpoint_archive_branch(
    handle: &ControlHandle,
    body: CheckpointArchiveBranchRequest,
) -> Result<CheckpointBranchStatusDto, ControlError> {
    archive_session(handle, &body.session_id)?;
    let selection = body.archive_selection.decode()?;
    let checkpoint: CheckpointMetadataDto = body.checkpoint.into();
    let request = CheckpointBranchRequest {
        checkpoint_id: checkpoint.checkpoint_id.clone(),
        branch_name: body.branch_name,
        ticks: body.ticks,
        intervention: Some(crate::control::native_archive_intervention(selection)),
        intervention_delay_ticks: 0,
        idempotency_key: body.idempotency_key,
    };
    // The canonical admission stores the full source descriptor and selection
    // before execution. An exact retry can use that record after source eviction.
    handle.create_checkpoint_branch_from_archive_metadata(request, checkpoint, selection)
}

#[utoipa::path(
    get,
    path = "/api/v1/checkpoints/{checkpoint_id}/archive",
    tag = "checkpoints",
    params(
        ("checkpoint_id" = String, Path, description = "Exact saved source"),
        ("session_id" = String, Query, description = "Canonical decimal native owner session"),
        ("cursor" = Option<String>, Query, description = "Observed next cursor; pages contain at most six occupied cells")
    ),
    responses(
        (status = 200, description = "Verified saved archive and population headroom; the live owner is unchanged", body = CheckpointArchiveResponse),
        (status = 400, description = "Invalid identity or cursor"),
        (status = 404, description = "Saved source unavailable"),
        (status = 409, description = "Source or session changed"),
        (status = 503, description = "Reconstruction capacity unavailable")
    )
)]
async fn get_v1_checkpoint_archive(
    State(state): State<ApiState>,
    axum::extract::Path(checkpoint_id): axum::extract::Path<String>,
    axum::extract::Query(query): axum::extract::Query<CheckpointArchiveQuery>,
) -> Result<Response, AppError> {
    archive_session(&state.handle, &query.session_id)?;
    reconstruct_checkpoint_canvas(move || {
        checkpoint_archive_response(
            &state.handle, &checkpoint_id, &query.session_id, query.cursor.as_deref(),
        ).map_err(AppError::from)
    }).await
}

#[utoipa::path(
    post,
    path = "/api/v1/checkpoints/branches/archive",
    tag = "checkpoints",
    request_body = CheckpointArchiveBranchRequest,
    responses(
        (status = 202, description = "Independent one-elite treatment and unchanged control admitted; poll the retained branch receipt", body = CheckpointBranchStatusDto),
        (status = 400, description = "Invalid or unrecognized source, selection or request"),
        (status = 404, description = "Initial source unavailable"),
        (status = 409, description = "Source, elite, session or retry identity changed"),
        (status = 413, description = "Request exceeds 16 KiB"),
        (status = 503, description = "Study execution capacity unavailable")
    )
)]
async fn post_v1_checkpoint_archive_branch(
    State(state): State<ApiState>,
    headers: HeaderMap,
    bytes: axum::body::Bytes,
) -> Result<(StatusCode, Json<CheckpointBranchStatusDto>), AppError> {
    require_json_content_type(&headers, &bytes)?;
    if bytes.len() > MAX_CHECKPOINT_BRANCH_REQUEST_BYTES {
        return Err(AppError::payload_too_large(
            "archive study request exceeds its 16 KiB transport bound",
        ));
    }
    if bytes.iter().find(|byte| !byte.is_ascii_whitespace()) != Some(&b'{') {
        return Err(AppError::bad_request("archive study request must be a JSON object"));
    }
    let body: CheckpointArchiveBranchRequest = serde_json::from_slice(&bytes)
        .map_err(|error| AppError::bad_request(format!("invalid archive study request: {error}")))?;
    let keys = headers.get_all("Idempotency-Key");
    let mut keys = keys.iter();
    if let Some(key) = keys.next() {
        if keys.next().is_some() || key.to_str().ok() != Some(body.idempotency_key.as_str()) {
            return Err(AppError::bad_request(
                "archive study requires one Idempotency-Key header matching its original request",
            ));
        }
    }
    let status = run_control(ControlWorkLane::Work, move || {
        checkpoint_archive_branch(&state.handle, body)
    }).await?;
    Ok((StatusCode::ACCEPTED, Json(status)))
}

/// A verified saved scientific cut, distinct from a live owner publication.
/// The binary payload retains exact integer identities through the existing
/// browser decoder; its environment and agents share the saved boundary.
#[derive(Debug, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CheckpointCanvasResponse {
    schema: String,
    source_session_id: String,
    checkpoint: CheckpointMetadataDto,
    frame_base64: String,
}

/// Evidence for the returned target, without claiming an unobserved target digest.
#[derive(Debug, Serialize, Deserialize, ToSchema, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum CheckpointReplayVerification {
    SavedCut,
    CapturedInterval {
        #[serde(rename = "verifiedThroughTick")]
        verified_through_tick: String,
        #[serde(rename = "capturedCurrentDigest")]
        captured_current_digest: String,
    },
}

#[derive(Debug, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CheckpointReplayResponse {
    schema: String,
    source_session_id: String,
    checkpoint: CheckpointMetadataDto,
    target_tick: String,
    max_verification_ticks: String,
    verification: CheckpointReplayVerification,
    frame_base64: String,
}

fn checkpoint_canvas_protocol_error(
    error: scriptbots_runtime::remote::RemoteProtocolError,
) -> AppError {
    use scriptbots_runtime::remote::RemoteProtocolError;
    match error {
        bound @ (RemoteProtocolError::FrameTooLarge(_)
        | RemoteProtocolError::LimitExceeded { .. }) => {
            AppError::payload_too_large(bound.to_string())
        }
        error => AppError::internal(format!("checkpoint canvas projection failed: {error}")),
    }
}

fn checkpoint_canvas_response(
    handle: &ControlHandle,
    checkpoint_id: &str,
    expected_session: scriptbots_runtime::HostSessionId,
) -> Result<CheckpointCanvasResponse, AppError> {
    if handle.session_id() != expected_session {
        return Err(AppError::conflict(
            "checkpoint canvas host session changed; reconnect before reviewing saved worlds",
        ));
    }
    let (checkpoint, snapshot) = handle
        .checkpoint_canvas_bounded(checkpoint_id)
        .map_err(AppError::from)?;
    if snapshot.session_id != expected_session
        || snapshot.world.tick != checkpoint.tick
        || snapshot.world.agents.len() != checkpoint.agent_count
    {
        return Err(AppError::conflict(
            "checkpoint canvas does not match its requested owner and saved scientific cut",
        ));
    }
    let frame_base64 = encode_checkpoint_canvas(&snapshot)?;
    if handle.session_id() != expected_session {
        return Err(AppError::conflict(
            "checkpoint canvas host session changed during reconstruction",
        ));
    }
    Ok(CheckpointCanvasResponse {
        schema: CHECKPOINT_CANVAS_SCHEMA.to_owned(),
        source_session_id: expected_session.get().to_string(),
        checkpoint,
        frame_base64,
    })
}

fn encode_checkpoint_canvas(snapshot: &RenderSnapshot) -> Result<String, AppError> {
    use scriptbots_runtime::remote::{RemoteEnvironmentSnapshot, RemoteFramePayload};

    let environment =
        RemoteEnvironmentSnapshot::capture(snapshot).map_err(checkpoint_canvas_protocol_error)?;
    let frame = RemoteFrame {
        identity: snapshot.into(),
        playback: snapshot.playback,
        coalesced_publications: 0,
        environment: Some(Arc::new(environment)),
        payload: RemoteFramePayload::Canvas(snapshot.world.clone()),
    };
    let bytes = encode_remote_frame(&frame).map_err(checkpoint_canvas_protocol_error)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
}

fn checkpoint_replay_response(
    handle: &ControlHandle,
    checkpoint_id: &str,
    expected_session: scriptbots_runtime::HostSessionId,
    target_tick: u64,
) -> Result<CheckpointReplayResponse, AppError> {
    use scriptbots_runtime::lab_workflows::LabReplayVerification;

    let (checkpoint, review) = handle
        .replay_canvas_from_checkpoint_bounded(expected_session, checkpoint_id, target_tick)
        .map_err(AppError::from)?;
    if review.snapshot.session_id != expected_session
        || review.snapshot.world.tick != target_tick
        || review.checkpoint_id != checkpoint_id
        || review.base_tick != checkpoint.tick
    {
        return Err(AppError::conflict(
            "checkpoint replay differs from its selected source or requested target",
        ));
    }
    let verification = match review.verification {
        LabReplayVerification::SavedCut => CheckpointReplayVerification::SavedCut,
        LabReplayVerification::CapturedInterval {
            verified_through_tick,
            captured_current_digest,
        } => CheckpointReplayVerification::CapturedInterval {
            verified_through_tick: verified_through_tick.to_string(),
            captured_current_digest,
        },
    };
    let response = replay_observation(checkpoint, &review.snapshot, verification)?;
    if handle.session_id() != expected_session {
        return Err(AppError::conflict(
            "checkpoint replay host session changed during reconstruction",
        ));
    }
    Ok(response)
}

fn replay_observation(
    checkpoint: CheckpointMetadataDto,
    snapshot: &RenderSnapshot,
    verification: CheckpointReplayVerification,
) -> Result<CheckpointReplayResponse, AppError> {
    Ok(CheckpointReplayResponse {
        schema: CHECKPOINT_REPLAY_SCHEMA.to_owned(),
        source_session_id: snapshot.session_id.get().to_string(),
        checkpoint,
        target_tick: snapshot.world.tick.to_string(),
        max_verification_ticks: crate::control::MAX_EVENT_REVIEW_TICKS.to_string(),
        verification,
        frame_base64: encode_checkpoint_canvas(snapshot)?,
    })
}

/// Re-execute a portable interval without a host and encode the selected tick
/// in the same bounded observation format that the browser Lab already opens.
pub fn portable_replay_observation(package: &[u8], target_tick: u64) -> anyhow::Result<Vec<u8>> {
    let review = crate::control::seek_portable_replay(package, target_tick)?;
    let observation = portable_observation(review, Some(target_tick))
        .map_err(|error| anyhow::anyhow!(error.message))?;
    checkpoint_json_bytes(&observation).map_err(|error| anyhow::anyhow!(error.message))
}

fn portable_observation(
    review: crate::control::PortableReplayReview,
    target_tick: Option<u64>,
) -> Result<CheckpointReplayResponse, AppError> {
    let tick = target_tick.unwrap_or(review.checkpoint.tick);
    if review.snapshot.session_id != review.session_id || review.snapshot.world.tick != tick {
        return Err(AppError::conflict(
            "reconstructed snapshot differs from the portable replay source or target",
        ));
    }
    let verification = if tick == review.checkpoint.tick {
        CheckpointReplayVerification::SavedCut
    } else {
        CheckpointReplayVerification::CapturedInterval {
            verified_through_tick: review.verified_through_tick.to_string(),
            captured_current_digest: review.captured_current_digest,
        }
    };
    replay_observation(review.checkpoint, &review.snapshot, verification)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PortableReplayQuery {
    target_tick: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DetachedReplayResponse {
    schema: &'static str,
    package_sha256: String,
    verified_through_tick: String,
    captured_current_digest: String,
    observation: CheckpointReplayResponse,
}

#[utoipa::path(
    post,
    path = "/api/v1/replay/package",
    tag = "checkpoints",
    params(("target_tick" = Option<String>, Query, description = "Canonical decimal target, defaulting to the saved cut")),
    request_body(content = String, content_type = "application/json", description = "Original portable replay package, at most 32 MiB"),
    responses(
        (status = 200, description = "Detached world observation, package checksum and verified interval endpoint"),
        (status = 400, description = "Invalid recording or target"),
        (status = 413, description = "Upload or reconstructed frame exceeds its bound"),
        (status = 503, description = "Reconstruction slot busy or deadline exceeded")
    )
)]
async fn post_v1_replay_package(
    axum::extract::Query(query): axum::extract::Query<PortableReplayQuery>,
    request: Request,
) -> Result<Response, AppError> {
    let tick = query
        .target_tick
        .as_deref()
        .map(|value| checkpoint_query_decimal(value, "portable replay target_tick"))
        .transpose()?;
    // Reserve capacity before buffering the upload. Slow senders and cancelled
    // callers share the existing reconstruction lane with catalog-backed reads.
    let permit = checkpoint_reconstruction_slot()?;
    let bytes = tokio::time::timeout(
        CHECKPOINT_CANVAS_TIMEOUT,
        axum::body::to_bytes(
            request.into_body(),
            crate::control::MAX_PORTABLE_REPLAY_BYTES,
        ),
    )
    .await
    .map_err(|_| AppError::service_unavailable("portable replay upload timed out"))?
    .map_err(|_| {
        AppError::payload_too_large("could not read portable replay within the 32 MiB bound")
    })?;
    reconstruct_with_slot(permit, move || {
        let review = crate::control::PortableReplayReview::from_package(&bytes, tick)?;
        checkpoint_json_bytes(&DetachedReplayResponse {
            schema: "scriptbots.detached-replay.v1",
            package_sha256: crate::control::compute_sha256(&bytes),
            verified_through_tick: review.verified_through_tick.to_string(),
            captured_current_digest: review.captured_current_digest.clone(),
            observation: portable_observation(review, tick)?,
        })
    })
    .await
}

#[utoipa::path(
    get,
    path = "/api/v1/checkpoints/{checkpoint_id}/canvas",
    tag = "checkpoints",
    params(
        ("checkpoint_id" = String, Path, description = "Unique saved checkpoint identifier"),
        ("session_id" = String, Query, description = "Required exact canonical decimal session of the connected live owner"),
        ("X-ScriptBots-Session" = Option<String>, Header, description = "Exact canonical decimal host session negotiated by the remote stream")
    ),
    responses(
        (status = 200, description = "Read-only reconstructed science and bounded environment in a base64 SBWS canvas frame; not an original host publication or a live-owner replacement", body = CheckpointCanvasResponse),
        (status = 400, description = "Invalid identity or corrupt saved artifact"),
        (status = 404, description = "Checkpoint unavailable"),
        (status = 409, description = "Owner or saved-source identity changed"),
        (status = 413, description = "Source or canvas exceeds reconstruction or transport bounds"),
        (status = 500, description = "Saved science could not be projected or encoded"),
        (status = 503, description = "Reconstruction capacity or deadline unavailable")
    )
)]
async fn get_v1_checkpoint_canvas(
    State(state): State<ApiState>,
    axum::extract::Path(checkpoint_id): axum::extract::Path<String>,
    axum::extract::Query(query): axum::extract::Query<CheckpointCanvasQuery>,
) -> Result<Response, AppError> {
    let expected_session = query.session()?;
    if state.handle.session_id() != expected_session {
        return Err(AppError::conflict(
            "checkpoint canvas host session changed; reconnect before reviewing saved worlds",
        ));
    }
    reconstruct_checkpoint_canvas(move || {
        checkpoint_canvas_response(&state.handle, &checkpoint_id, expected_session)
    })
    .await
}

#[utoipa::path(
    get,
    path = "/api/v1/checkpoints/{checkpoint_id}/replay",
    tag = "checkpoints",
    params(
        ("checkpoint_id" = String, Path, description = "Explicitly selected saved checkpoint; a newer source is never substituted"),
        ("session_id" = String, Query, description = "Required canonical decimal session of the connected owner"),
        ("target_tick" = String, Query, description = "Required canonical decimal u64 target at or after the saved cut"),
        ("X-ScriptBots-Session" = Option<String>, Header, description = "Exact host session negotiated by the remote stream")
    ),
    responses(
        (status = 200, description = "Historical canvas with source metadata and saved-cut or captured-current interval verification; the live owner is unchanged", body = CheckpointReplayResponse),
        (status = 400, description = "Invalid target, unavailable input history, corrupt source or verification interval too long"),
        (status = 404, description = "Checkpoint unavailable"),
        (status = 409, description = "Owner or saved-source identity changed"),
        (status = 413, description = "Source, reconstructed world or response exceeds its admission bound"),
        (status = 500, description = "Historical science could not be projected or encoded"),
        (status = 503, description = "Shared reconstruction capacity or deadline unavailable")
    )
)]
async fn get_v1_checkpoint_replay(
    State(state): State<ApiState>,
    axum::extract::Path(checkpoint_id): axum::extract::Path<String>,
    axum::extract::Query(query): axum::extract::Query<CheckpointReplayQuery>,
) -> Result<Response, AppError> {
    let (expected_session, target_tick) = query.target_for(&state.handle)?;
    reconstruct_checkpoint_canvas(move || {
        checkpoint_replay_response(&state.handle, &checkpoint_id, expected_session, target_tick)
    })
    .await
}

#[utoipa::path(
    get,
    path = "/api/v1/checkpoints/{checkpoint_id}/replay-package",
    tag = "checkpoints",
    params(
        ("checkpoint_id" = String, Path, description = "Saved source checkpoint"),
        ("session_id" = String, Query, description = "Canonical decimal owner session"),
        ("X-ScriptBots-Session" = Option<String>, Header, description = "Negotiated owner session")
    ),
    responses(
        (status = 200, description = "Verified portable scientific checkpoint, recorded inputs and endpoint digest as JSON"),
        (status = 400, description = "The interval cannot be reconstructed from retained inputs"),
        (status = 404, description = "Saved checkpoint unavailable"),
        (status = 409, description = "Owner or source identity changed"),
        (status = 413, description = "Portable replay exceeds its resource bounds"),
        (status = 503, description = "Reconstruction capacity or deadline unavailable")
    )
)]
async fn get_v1_checkpoint_replay_package(
    State(state): State<ApiState>,
    axum::extract::Path(checkpoint_id): axum::extract::Path<String>,
    axum::extract::Query(query): axum::extract::Query<CheckpointCanvasQuery>,
) -> Result<Response, AppError> {
    let expected_session = query.session()?;
    if state.handle.session_id() != expected_session {
        return Err(AppError::conflict("replay package source session changed"));
    }
    reconstruct_checkpoint_bytes(move || {
        let bytes = state
            .handle
            .export_portable_replay(expected_session, &checkpoint_id)?;
        if state.handle.session_id() != expected_session {
            return Err(AppError::conflict(
                "replay package source session changed during export",
            ));
        }
        Ok(bytes)
    })
    .await
}

/// Saved-cut and interval reads share one worker/byte/deadline budget. A caller
/// disappearing cannot admit another reconstruction while this one still runs.
async fn reconstruct_checkpoint_canvas<T>(
    reconstruct: impl FnOnce() -> Result<T, AppError> + Send + 'static,
) -> Result<Response, AppError>
where
    T: Serialize + Send + 'static,
{
    reconstruct_checkpoint_bytes(move || checkpoint_json_bytes(&reconstruct()?)).await
}

fn checkpoint_json_bytes(response: &impl Serialize) -> Result<Vec<u8>, AppError> {
    let bytes = serde_json::to_vec(response)
        .map_err(|error| AppError::internal(format!("checkpoint canvas encoding: {error}")))?;
    if bytes.len() > MAX_CHECKPOINT_CANVAS_RESPONSE_BYTES {
        return Err(AppError::payload_too_large(
            "checkpoint canvas response exceeds its 12 MiB transport bound",
        ));
    }
    Ok(bytes)
}

async fn reconstruct_checkpoint_bytes(
    reconstruct: impl FnOnce() -> Result<Vec<u8>, AppError> + Send + 'static,
) -> Result<Response, AppError> {
    // Reject overload before queueing a blocking task. A cancelled request must
    // not release capacity while its non-cancellable reconstruction still runs.
    reconstruct_with_slot(checkpoint_reconstruction_slot()?, reconstruct).await
}

fn checkpoint_reconstruction_slot() -> Result<tokio::sync::SemaphorePermit<'static>, AppError> {
    CHECKPOINT_CANVAS_SLOTS.try_acquire().map_err(|_| {
        AppError::service_unavailable(
            "a checkpoint canvas is still being reconstructed; retry when it completes",
        )
    })
}

async fn reconstruct_with_slot(
    permit: tokio::sync::SemaphorePermit<'static>,
    reconstruct: impl FnOnce() -> Result<Vec<u8>, AppError> + Send + 'static,
) -> Result<Response, AppError> {
    let mut reconstruction = AbortOnDrop(tokio::task::spawn_blocking(move || {
        let _permit = permit;
        reconstruct()
    }));
    let bytes = tokio::time::timeout(CHECKPOINT_CANVAS_TIMEOUT, &mut reconstruction.0)
        .await
        .map_err(|_| {
            AppError::service_unavailable(
                "checkpoint canvas deadline exceeded; running reconstruction retains its slot until it finishes",
            )
        })?
        .map_err(|error| AppError::internal(format!("checkpoint canvas worker failed: {error}")))??;
    Ok((
        [
            (axum::http::header::CONTENT_TYPE, "application/json"),
            (axum::http::header::CACHE_CONTROL, "no-store"),
        ],
        bytes,
    )
        .into_response())
}

#[utoipa::path(
    get,
    path = "/api/v1/checkpoints/branches",
    tag = "checkpoints",
    params(PaginationQueryParams),
    responses(
        (status = 200, description = "Bounded admitted-study history, including recovered terminal receipts; this does not resume a study or reverify its artifacts", body = PaginatedCheckpointBranchesResponse),
        (status = 400, description = "Invalid pagination cursor"),
        (status = 409, description = "Retained study identities conflict")
    )
)]
async fn get_v1_checkpoint_branches(
    State(state): State<ApiState>,
    axum::extract::Query(params): axum::extract::Query<PaginationQueryParams>,
) -> Result<Json<PaginatedCheckpointBranchesResponse>, AppError> {
    let page = run_control(ControlWorkLane::Work, move || {
        state
            .handle
            .list_checkpoint_branches(params.limit, params.cursor.as_deref())
    })
    .await?;
    Ok(Json(page))
}

#[utoipa::path(
    post,
    path = "/api/v1/checkpoints/branches",
    tag = "checkpoints",
    request_body = CheckpointBranchRequest,
    responses(
        (status = 202, description = "Observed branch job state; admission does not prove completion", body = CheckpointBranchStatusDto),
        (status = 400, description = "Malformed or out-of-bounds request"),
        (status = 404, description = "Source checkpoint not found"),
        (status = 409, description = "Retry identity conflicts with its original request"),
        (status = 413, description = "Request exceeds the branch byte limit"),
        (status = 503, description = "Execution capacity unavailable")
    )
)]
async fn post_v1_checkpoint_branches(
    State(state): State<ApiState>,
    headers: HeaderMap,
    bytes: axum::body::Bytes,
) -> Result<(StatusCode, Json<CheckpointBranchStatusDto>), AppError> {
    require_json_content_type(&headers, &bytes)?;
    if bytes.len() > MAX_CHECKPOINT_BRANCH_REQUEST_BYTES {
        return Err(AppError::payload_too_large(format!(
            "checkpoint branch request exceeds {MAX_CHECKPOINT_BRANCH_REQUEST_BYTES} bytes"
        )));
    }
    if bytes.iter().find(|byte| !byte.is_ascii_whitespace()) != Some(&b'{') {
        return Err(AppError::bad_request(
            "checkpoint branch request must be a JSON object",
        ));
    }
    let body: CheckpointBranchRequest = serde_json::from_slice(&bytes).map_err(|error| {
        AppError::bad_request(format!("invalid checkpoint branch request: {error}"))
    })?;
    let header_keys = headers.get_all("Idempotency-Key");
    let mut keys = header_keys.iter();
    if let Some(key) = keys.next() {
        if keys.next().is_some() {
            return Err(AppError::bad_request(
                "checkpoint branch requests accept only one Idempotency-Key header",
            ));
        }
        let key = key
            .to_str()
            .map_err(|_| AppError::bad_request("Idempotency-Key header must contain valid text"))?;
        if key != body.idempotency_key {
            return Err(AppError::bad_request(
                "Idempotency-Key header differs from the checkpoint branch request key",
            ));
        }
    }
    let status = run_control(ControlWorkLane::Work, move || {
        state.handle.create_checkpoint_branch(body)
    })
    .await?;
    Ok((StatusCode::ACCEPTED, Json(status)))
}

#[utoipa::path(
    get,
    path = "/api/v1/checkpoints/branches/{branch_id}",
    tag = "checkpoints",
    params(("branch_id" = String, Path, description = "Managed checkpoint branch job identifier")),
    responses(
        (status = 200, body = CheckpointBranchStatusDto),
        (status = 404, description = "Branch job not found")
    )
)]
async fn get_v1_checkpoint_branch(
    State(state): State<ApiState>,
    axum::extract::Path(branch_id): axum::extract::Path<String>,
) -> Result<Json<CheckpointBranchStatusDto>, AppError> {
    let status = run_control(ControlWorkLane::Work, move || {
        state.handle.get_checkpoint_branch(&branch_id)
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    get,
    path = "/api/v1/checkpoints/branches/{branch_id}/artifacts",
    tag = "checkpoints",
    params(
        ("branch_id" = String, Path, description = "Completed managed checkpoint branch job"),
        PaginationQueryParams,
        ("X-ScriptBots-Session" = Option<String>, Header, description = "Exact canonical decimal host session negotiated by the remote stream")
    ),
    responses(
        (status = 200, body = PaginatedArtifactsResponse, description = "Actual retained study files published after every branch bundle verifies"),
        (status = 400, body = ErrorResponse),
        (status = 404, body = ErrorResponse, description = "Branch job not found"),
        (status = 409, body = ErrorResponse, description = "Branch is not complete or the requested host session changed")
    )
)]
async fn get_v1_checkpoint_branch_artifacts(
    State(state): State<ApiState>,
    axum::extract::Path(branch_id): axum::extract::Path<String>,
    axum::extract::Query(params): axum::extract::Query<PaginationQueryParams>,
) -> Result<Json<PaginatedArtifactsResponse>, AppError> {
    let artifacts = run_control(ControlWorkLane::Work, move || {
        state.handle.list_checkpoint_branch_artifacts(
            &branch_id,
            params.limit,
            params.cursor.as_deref(),
        )
    })
    .await?;
    Ok(Json(artifacts))
}

#[utoipa::path(
    post,
    path = "/api/v1/checkpoints/branches/{branch_id}/cancel",
    tag = "checkpoints",
    params(("branch_id" = String, Path, description = "Managed checkpoint branch job identifier")),
    responses(
        (status = 200, description = "Observed state; cancelling is a request, cancelled is an observed stop", body = CheckpointBranchStatusDto),
        (status = 404, description = "Branch job not found")
    )
)]
async fn post_v1_checkpoint_branch_cancel(
    State(state): State<ApiState>,
    axum::extract::Path(branch_id): axum::extract::Path<String>,
) -> Result<Json<CheckpointBranchStatusDto>, AppError> {
    let status = run_control(ControlWorkLane::Command, move || {
        state.handle.cancel_checkpoint_branch(&branch_id)
    })
    .await?;
    Ok(Json(status))
}

#[utoipa::path(
    get,
    path = "/api/v1/artifacts",
    tag = "artifacts",
    params(PaginationQueryParams),
    responses((status = 200, body = PaginatedArtifactsResponse))
)]
async fn get_v1_artifacts(
    State(state): State<ApiState>,
    axum::extract::Query(params): axum::extract::Query<PaginationQueryParams>,
) -> Result<Json<PaginatedArtifactsResponse>, AppError> {
    let res = run_control(ControlWorkLane::Work, move || {
        state
            .handle
            .list_artifacts(params.limit, params.cursor.as_deref())
    })
    .await?;
    Ok(Json(res))
}

#[utoipa::path(
    get,
    path = "/api/v1/artifacts/{artifact_id}",
    tag = "artifacts",
    params(("artifact_id" = String, Path, description = "Unique artifact identifier")),
    responses((status = 200, body = ArtifactMetadataDto))
)]
async fn get_v1_artifact_by_id(
    State(state): State<ApiState>,
    axum::extract::Path(artifact_id): axum::extract::Path<String>,
) -> Result<Json<ArtifactMetadataDto>, AppError> {
    let meta = run_control(ControlWorkLane::Work, move || {
        state.handle.get_artifact(&artifact_id)
    })
    .await?;
    Ok(Json(meta))
}

#[utoipa::path(
    get,
    path = "/api/v1/artifacts/{artifact_id}/download",
    tag = "artifacts",
    params(("artifact_id" = String, Path, description = "Unique artifact identifier")),
    responses((status = 200, description = "Stream artifact binary payload bytes"))
)]
async fn get_v1_artifact_download(
    State(state): State<ApiState>,
    axum::extract::Path(artifact_id): axum::extract::Path<String>,
) -> Result<Response, AppError> {
    let (meta, bytes) = run_control(ControlWorkLane::Work, move || {
        state.handle.read_artifact_bytes(&artifact_id)
    })
    .await?;
    let response = Response::builder()
        .status(StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, meta.content_type)
        .header(
            axum::http::header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{}\"", meta.filename),
        )
        .header(axum::http::header::CONTENT_LENGTH, bytes.len())
        .header("ETag", format!("\"{}\"", meta.checksum_blake3))
        .header("X-Scriptbots-Checksum-Blake3", meta.checksum_blake3)
        .header("X-Scriptbots-Checksum-Sha256", meta.checksum_sha256)
        .body(axum::body::Body::from(bytes))
        .map_err(|e| AppError::internal(e.to_string()))?;
    Ok(response)
}

fn prepare_rest_server(
    handle: ControlHandle,
    config: &ControlServerConfig,
    reserved: ReservedControlListener,
) -> Result<PreparedRestServer> {
    let state = ApiState {
        handle,
        scenario: config.scenario.clone(),
        presented_frame: Arc::clone(&config.presented_frame),
    };
    let mut openapi = ApiDoc::openapi();
    openapi.info.version = env!("CARGO_PKG_VERSION").to_string();

    // Every browser Lab operation shares the owner-session fence before its
    // handler can admit work, cancel a worker, read artifacts or run analysis.
    let lab_router = Router::new()
        .route(
            "/api/control/step-batches",
            post(post_step_batch).layer(DefaultBodyLimit::max(MAX_WS_CONTROL_MESSAGE_BYTES)),
        )
        .route("/api/control/step-batches/{batch_id}", get(get_step_batch))
        .route(
            "/api/control/step-batches/{batch_id}/advance",
            post(post_step_batch_advance)
                .layer(DefaultBodyLimit::max(MAX_WS_CONTROL_MESSAGE_BYTES)),
        )
        // Experiments lifecycle
        .route(
            "/api/v1/experiments",
            post(post_v1_experiments).get(get_v1_experiments),
        )
        .route(
            "/api/v1/experiments/{experiment_id}",
            get(get_v1_experiment_by_id),
        )
        .route(
            "/api/v1/experiments/{experiment_id}/compare",
            post(post_v1_experiment_compare).layer(DefaultBodyLimit::max(4096)),
        )
        .route(
            "/api/v1/experiments/{experiment_id}/compare-family",
            post(post_v1_experiment_compare_family).layer(DefaultBodyLimit::max(4096)),
        )
        .route(
            "/api/v1/experiments/{experiment_id}/runs/{run_id}/artifacts",
            get(get_v1_experiment_run_artifacts),
        )
        .route(
            "/api/v1/experiments/{experiment_id}/cancel",
            post(post_v1_experiment_cancel),
        )
        .route(
            "/api/v1/experiments/{experiment_id}/resume",
            post(post_v1_experiment_resume),
        )
        .route(
            "/api/v1/experiments/{experiment_id}/retry-failed",
            post(post_v1_experiment_retry_failed).layer(DefaultBodyLimit::max(4096)),
        )
        .route(
            "/api/v1/checkpoints",
            post(post_v1_checkpoints).get(get_v1_checkpoints),
        )
        .route(
            "/api/v1/checkpoints/{checkpoint_id}",
            get(get_v1_checkpoint_by_id),
        )
        .route(
            "/api/v1/checkpoints/{checkpoint_id}/archive",
            get(get_v1_checkpoint_archive),
        )
        .route(
            "/api/v1/checkpoints/branches/archive",
            post(post_v1_checkpoint_archive_branch)
                .layer(DefaultBodyLimit::max(MAX_CHECKPOINT_BRANCH_REQUEST_BYTES)),
        )
        .route(
            "/api/v1/checkpoints/{checkpoint_id}/canvas",
            get(get_v1_checkpoint_canvas),
        )
        .route(
            "/api/v1/checkpoints/{checkpoint_id}/replay",
            get(get_v1_checkpoint_replay),
        )
        .route(
            "/api/v1/checkpoints/{checkpoint_id}/replay-package",
            get(get_v1_checkpoint_replay_package),
        )
        .route("/api/v1/replay/source", get(get_v1_replay_source))
        .route("/api/v1/replay/package", post(post_v1_replay_package))
        .route(
            "/api/v1/checkpoints/branches",
            post(post_v1_checkpoint_branches)
                .get(get_v1_checkpoint_branches)
                .layer(DefaultBodyLimit::max(MAX_CHECKPOINT_BRANCH_REQUEST_BYTES)),
        )
        .route(
            "/api/v1/checkpoints/branches/{branch_id}",
            get(get_v1_checkpoint_branch),
        )
        .route(
            "/api/v1/checkpoints/branches/{branch_id}/artifacts",
            get(get_v1_checkpoint_branch_artifacts),
        )
        .route(
            "/api/v1/checkpoints/branches/{branch_id}/cancel",
            post(post_v1_checkpoint_branch_cancel),
        )
        .route("/api/narrative/runs", get(get_narrative_runs))
        .route("/api/narrative/islands", get(get_narrative_islands))
        .route("/api/narrative/population", get(get_narrative_population))
        .route("/api/narrative/search", get(get_narrative_search))
        .route("/api/narrative/around/{tick}", get(get_narrative_around))
        .route("/api/v1/owner/status", get(get_v1_owner_status))
        .route("/api/v1/artifacts", get(get_v1_artifacts))
        .route(
            "/api/v1/artifacts/{artifact_id}",
            get(get_v1_artifact_by_id),
        )
        .route(
            "/api/v1/artifacts/{artifact_id}/download",
            get(get_v1_artifact_download),
        )
        .route_layer(middleware::from_fn_with_state(
            state.handle.session_id(),
            enforce_lab_session,
        ));

    let api_router = Router::new()
        .route("/api/knobs", get(get_knobs))
        .route("/api/config", get(get_config).patch(patch_config))
        .route("/api/knobs/apply", post(apply_updates))
        // Tick summaries (JSON one-shot and SSE stream)
        .route("/api/ticks/latest", get(get_latest_tick_summary))
        .route("/api/ticks/stream", get(stream_ticks_sse))
        .route("/api/ws/stream", get(stream_ticks_ws))
        // Screenshots
        .route("/api/screenshot/ascii", get(screenshot_ascii))
        .route("/api/screenshot/png", get(screenshot_png))
        .route("/api/ticks/ndjson", get(stream_ticks_ndjson))
        .route("/api/hydrology", get(get_hydrology_snapshot))
        // Event tail and scoreboard
        .route("/api/events/tail", get(get_events_tail))
        .route("/api/scoreboard", get(get_scoreboard))
        .route("/api/agents/debug", get(get_agents_debug))
        .route("/api/agents/inspect", get(get_agent_inspection))
        .route("/api/agents/brain", get(get_brain_activity))
        .route("/api/agents/genome", get(get_genome_inspection))
        .route("/api/selection", post(post_selection).get(get_selection))
        .route("/api/interventions", get(get_interventions))
        // Scenario identity and presets
        .route("/api/scenario", get(get_scenario))
        .route("/api/presets", get(list_presets))
        .route("/api/presets/apply", post(apply_preset))
        .route("/api/config/audit", get(get_config_audit))
        // Simulation playback & status controls
        .route("/api/pause", post(post_pause))
        .route("/api/resume", post(post_resume))
        .route("/api/step", post(post_step))
        .route("/api/speed", post(post_speed))
        .route("/api/status", get(get_status))
        // Direct simulation control commands
        .route("/api/control/pause", post(post_control_pause))
        .route("/api/control/resume", post(post_control_resume))
        .route("/api/control/step", post(post_control_step))
        .route("/api/control/speed", post(post_control_speed))
        .route("/api/control/shutdown", post(post_control_shutdown))
        .route("/api/control/status/{command_id}", get(get_control_status))
        // Procedural map generation and application controls
        .route("/api/v1/map/generate", post(post_map_generate))
        .route(
            "/api/v1/map/apply",
            post(post_map_apply).layer(DefaultBodyLimit::max(32 * 1024 * 1024)),
        )
        // Interventions control commands
        .route("/api/control/intervene", post(post_control_intervene))
        .route(
            "/api/control/browser-intervention",
            post(post_browser_intervention).layer(axum::extract::DefaultBodyLimit::max(4096)),
        )
        .route(
            "/api/control/browser-intervention/{command_id}",
            get(get_browser_intervention_status),
        )
        .route(
            "/api/interventions/browser",
            get(get_browser_intervention_history),
        )
        .route("/api/interventions", post(post_control_intervene))
        // Version and schema discovery
        .route("/api/version", get(get_version))
        .route("/api/v1/version", get(get_v1_version))
        .route("/api/schema", get(get_schema))
        .route("/api/v1/schema", get(get_v1_schema))
        .merge(lab_router)
        .with_state(state);

    let swagger_router: Router<_> = SwaggerUi::new(config.swagger_path.clone())
        .url("/api-docs/openapi.json", openapi)
        .into();

    let router = Router::new().merge(api_router).merge(swagger_router).layer(
        middleware::from_fn_with_state(
            ControlHttpPolicy::for_listener(config, reserved.address),
            enforce_control_http_policy,
        ),
    );

    let listener = tokio::net::TcpListener::from_std(reserved.listener)
        .context("failed to adopt reserved REST listener")?;

    Ok(PreparedRestServer {
        address: reserved.address,
        listener,
        router,
    })
}

async fn serve_prepared_rest_server(
    prepared: PreparedRestServer,
    shutdown: watch::Receiver<bool>,
) -> Result<()> {
    info!(address = %prepared.address, "REST control server listening");
    let mut shutdown_signal = shutdown.clone();
    axum::serve(prepared.listener, prepared.router)
        .with_graceful_shutdown(async move {
            let _ = shutdown_signal.wait_for(|stop| *stop).await;
        })
        .await
        .context("REST control server errored")
}

async fn prepare_mcp_server(
    handle: ControlHandle,
    config: &ControlServerConfig,
    reserved: ReservedControlListener,
) -> Result<PreparedMcpServer> {
    info!(address = %reserved.address, "Preparing MCP HTTP server");
    let builder = register_control_tools(
        ServerBuilder::new("scriptbots-control", env!("CARGO_PKG_VERSION")),
        handle,
    );

    let server = Arc::new(builder.build());
    let context_runtime = Arc::new(
        asupersync::runtime::RuntimeBuilder::current_thread()
            .enable_platform_reactor(false)
            .build()
            .context("failed to build the MCP request-context runtime")?,
    );
    let session = Arc::new(Mutex::new(Session::new(
        server.info().clone(),
        server.capabilities().clone(),
    )));
    let (notifications_tx, _) = tokio::sync::broadcast::channel::<JsonRpcRequest>(128);
    let tx_for_sender = notifications_tx.clone();
    let notification_sender: NotificationSender = Arc::new(move |request: JsonRpcRequest| {
        debug!(
            method = %request.method,
            "MCP broadcasting notification to SSE clients"
        );
        let _ = tx_for_sender.send(request);
    });
    let request_sender = RequestSender::new(
        Arc::new(PendingRequests::new()),
        Arc::new(|_message: &_| {
            Err("MCP HTTP transport does not support server-to-client requests".into())
        }),
    );

    let router = Router::new()
        .route("/mcp", post(handle_mcp_http_request))
        .route("/mcp/notify", post(handle_mcp_http_notification))
        .route("/mcp/events", get(handle_mcp_http_events))
        .route("/health", get(handle_mcp_http_health))
        .with_state(McpHttpState {
            server,
            context_runtime,
            session,
            notification_sender,
            request_sender,
            notifications_tx,
        })
        .layer(middleware::from_fn_with_state(
            ControlHttpPolicy::for_listener(config, reserved.address),
            enforce_control_http_policy,
        ));
    let listener = tokio::net::TcpListener::from_std(reserved.listener)
        .context("failed to adopt reserved MCP HTTP listener")?;

    Ok(PreparedMcpServer {
        address: reserved.address,
        listener,
        router,
    })
}

/// Register the complete MCP control-tool roster onto `builder`.
///
/// Split out of [`prepare_mcp_server`] so the roster can be asserted without
/// binding a socket: this list is hand-maintained beside `ControlToolKind`, and a
/// variant that dispatches but is never registered here is simply an MCP tool that
/// does not exist. That is the same silent drift that removed eight routes from the
/// published OpenAPI document (bd-01dg), so `mcp_tool_roster_is_complete` pins it.
fn register_control_tools(builder: ServerBuilder, handle: ControlHandle) -> ServerBuilder {
    let mut builder = builder.middleware(StepArgumentsMiddleware);

    let identity = json!({"type": "string", "pattern": "^(0|[1-9][0-9]{0,19})$"});
    let digest = json!({"type": "string", "pattern": "^[0-9a-f]{64}$"});
    for (name, description, schema, kind) in [
        (
            "replay_capabilities",
            "Read the live owner session, current completed tick and maximum source-to-current replay interval. Use checkpoint_list to find the exact saved checkpoint and replay_review to reconstruct it.",
            json!({"type":"object","additionalProperties":false}),
            ControlToolKind::ReplayCapabilities,
        ),
        (
            "replay_review",
            "Reconstruct an exact tick from an explicitly named checkpoint and verify the selected source. If present=true, queue the reconstructed world for the native Bevy view and poll get_native_view using presentation_request_id. Use set_native_view with page=world to return live. No replay advances or replaces the live owner.",
            json!({"type":"object","properties": {
                "checkpoint_id":{"type":"string","minLength":1,"maxLength":MAX_CHECKPOINT_BRANCH_ID_BYTES},
                "session_id":identity, "target_tick":identity, "present":{"type":"boolean","default":false}
            },"required":["checkpoint_id","session_id","target_tick"],"additionalProperties":false}),
            ControlToolKind::ReplayReview,
        ),
        (
            "artifact_export_destination",
            "Read the application-configured local export directory and owner session. Discover an artifact and its exact checksums with artifact_get or artifact_list before calling artifact_export.",
            json!({"type":"object","additionalProperties":false}),
            ControlToolKind::ArtifactExportDestination,
        ),
        (
            "artifact_export",
            "Export a retained artifact into a unique capsule beneath the application-configured directory. Echo the discovered directory, session and both catalog checksums. Returns verified file and manifest paths. The request_id is exclusive and a repeat never overwrites a capsule.",
            json!({"type":"object","properties": {
                "artifact_id":{"type":"string","minLength":1,"maxLength":MAX_CHECKPOINT_BRANCH_ID_BYTES},
                "session_id":identity,"checksum_blake3":digest,"checksum_sha256":digest,
                "export_directory":{"type":"string","minLength":1,"maxLength":4096},
                "request_id":{"type":"string","minLength":1,"maxLength":128,"pattern":"^[A-Za-z0-9_-]+$"}
            },"required":["artifact_id","session_id","checksum_blake3","checksum_sha256","export_directory","request_id"],"additionalProperties":false}),
            ControlToolKind::ArtifactExport,
        ),
        (
            "get_observatory",
            "Read the live ecosystem from one publication. Cohorts measure eight living traits by diet, generation and age, with distributions, measured counts, cohort-versus-rest rank and overlap, and stable creature representatives. Analysis includes condition, reserve, spatial and recent-shift comparisons. Atlas provides current habitat profiles. Watch includes retained generation trends, parent and founder lines, anomaly references and current contributors. Never advances the simulation.",
            json!({"type":"object", "properties":{"window":{"type":"integer","minimum":1,"maximum":scriptbots_runtime::observatory::MAX_WINDOW,"default":480}},"additionalProperties":false}),
            ControlToolKind::GetObservatory,
        ),
        (
            "get_native_view",
            "Read the observed Bevy page, camera, Observatory range and source-bound atlas/time selection, creature inspector, display, fast-forward, audio, replay and latest applied or rejected request. Timeline previous_tick and next_tick select retained buckets without advancing science. Inspector state separates the requested genome offset from the displayed sample and reports owner detail and brain activation provenance/readiness independently. Returns available=false in server-only mode or before a native view starts.",
            json!({"type":"object","additionalProperties":false}),
            ControlToolKind::GetNativeView,
        ),
        (
            "set_native_view",
            "Navigate the Bevy window or set its camera, overlays, display, fast-forward or audio. Observatory selection uses the session_id from get_native_view and requires a current sampled Observatory; pin a retained time bucket, choose a habitat layer/region or visit it in World without changing science. Inspector navigation uses the observed session_id and agent_uid; choose a scientific section and one-based page, or request an aligned bounded genome node slice on the first Genome page. Poll get_native_view for the returned request_id in applied_request or rejected_request; genome reads and camera smoothing can finish after application. Set fast_forward=true for the live dock's Fast-forward action, false for Show field. Choose page=world to leave a modal or saved view.",
            json!({"type":"object","properties":{
                "page":{"enum":["world","observatory","lab","checkpoints","timeline"]},
                "history_window":{"type":"integer","minimum":1,"maximum":scriptbots_runtime::observatory::MAX_WINDOW},
                "observatory_mode":{"enum":["cohorts","analysis","lineages","history","evidence"]},
                "observatory_signal":{"enum":["health","energy"]},
                "cohort_selection":{"type":"object","additionalProperties":false,
                    "required":["partition","group","trait_key"],"properties":{
                        "partition":{"enum":["diet","generation","age"]},
                        "group":{"type":"integer","minimum":0,"maximum":4},
                        "trait_key":{"enum":["health","reserve","speed","spike","plant_bias","age","joint_stress","boost"]},
                        "bin":{"type":"integer","minimum":0,"maximum":11}
                    }},
                "observatory_selection":{"type":"object","additionalProperties":false,
                    "required":["session_id"],"properties":{
                        "session_id":identity,
                        "layer":{"enum":["crowding","forage","stress","movement"]},
                        "region":{"oneOf":[
                            {"type":"object","required":["mode"],"additionalProperties":false,
                                "properties":{"mode":{"const":"automatic"}}},
                            {"type":"object","required":["mode","index"],"additionalProperties":false,
                                "properties":{"mode":{"const":"region"},"index":{"type":"integer","minimum":0,
                                    "maximum":scriptbots_runtime::observatory::ATLAS_COLUMNS * scriptbots_runtime::observatory::ATLAS_ROWS - 1}}}
                        ]},
                        "timeline":{"oneOf":[
                            {"type":"object","required":["mode"],"additionalProperties":false,
                                "properties":{"mode":{"const":"latest"}}},
                            {"type":"object","required":["mode","tick"],"additionalProperties":false,
                                "properties":{"mode":{"const":"tick"},"tick":identity}}
                        ]},
                        "visit":{"type":"boolean","default":false}
                    }},
                "inspector":{"type":"object","additionalProperties":false,
                    "required":["session_id","agent_uid","section"],"properties":{
                        "session_id":identity,"agent_uid":identity,
                        "section":{"enum":["life","senses","actions","body","genome","brain"]},
                        "page":{"type":"integer","minimum":1},
                        "genome_offset":{"type":"integer","minimum":0,
                            "multipleOf":scriptbots_runtime::channel::INSPECTOR_GENOME_PAGE_SIZE}
                    }},
                "preset":{"enum":["overhead","isometric","low"]},
                "yaw":{"type":"number"},"pitch":{"type":"number","minimum":-1.55,"maximum":-0.05},
                "distance":{"type":"number","minimum":40,"maximum":6000},
                "focus":{"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2},
                "follow":{"enum":["off","selected","oldest"]},"frame":{"enum":["world","selection"]},
                "diagnostics":{"type":"boolean"},"settings":{"type":"boolean"},
                "fast_forward":{"type":"boolean"},
                "display":{"type":"object","minProperties":1,"additionalProperties":false,"properties":{
                    "quality":{"enum":["potato","low","medium","high","ultra"]},
                    "palette":{"enum":["natural","deuteranopia","protanopia","tritanopia","high_contrast"]},
                    "tonemap":{"enum":["aces","agx","tony"]},
                    "exposure":{"type":"number","minimum":-5,"maximum":5},
                    "auto_exposure":{"type":"boolean"},"dashboard":{"type":"boolean"}
                }},
                "sound":{"type":"object","minProperties":1,"additionalProperties":false,"properties":{
                    "enabled":{"type":"boolean"},"master":{"type":"integer","minimum":0,"maximum":10},
                    "drone":{"type":"integer","minimum":0,"maximum":2},"births":{"type":"integer","minimum":0,"maximum":2},
                    "deaths":{"type":"integer","minimum":0,"maximum":2},"combat":{"type":"integer","minimum":0,"maximum":2},
                    "mute_on_background":{"type":"boolean"}
                }}
            },"minProperties":1,"additionalProperties":false}),
            ControlToolKind::SetNativeView,
        ),
        (
            "list_creatures",
            "List a bounded page of living creatures with stable UIDs, positions, health and energy. For another page, use next_offset and the returned revision, or pause first if the revision keeps changing. Pass uid, session_id and epoch to inspect_creature. Use agent_id for update_selection.",
            json!({"type":"object", "properties":{"limit":{"type":"integer","minimum":1,"maximum":100,"default":32},"offset":{"type":"integer","minimum":0},"revision":identity},"additionalProperties":false}),
            ControlToolKind::ListCreatures,
        ),
        (
            "inspect_creature",
            "Read a living creature from the scientific owner. Use uid, session_id and epoch from list_creatures. Choose state (default), brain, or genome. Genome offsets select bounded canonical pages. Refresh creature identities after a session or epoch change.",
            json!({"type":"object", "properties":{"uid":identity,"session_id":identity,"epoch":identity,"view":{"enum":["state","brain","genome"]},"locus_offset":{"type":"integer","minimum":0,"maximum":65536},"delta_offset":{"type":"integer","minimum":0,"maximum":65536}},"required":["uid","session_id","epoch"],"additionalProperties":false}),
            ControlToolKind::InspectCreature,
        ),
        (
            "get_selection",
            "Read the current applied world selection. Returns the raw agent IDs and observed publication revision.",
            json!({"type":"object","additionalProperties":false}),
            ControlToolKind::GetSelection,
        ),
        (
            "update_selection",
            "Replace, add to, or clear world selection. Use raw agent_id values from list_creatures, not stable UIDs. The receipt reports admission; poll get_command_status or read get_selection for the applied state.",
            json!({"type":"object","properties":{"mode":{"enum":["replace","add","clear"]},"agent_ids":{"type":"array","maxItems":256,"items":identity},"idempotency_key":{"type":"string","minLength":1,"maxLength":128}},"required":["mode"],"additionalProperties":false}),
            ControlToolKind::UpdateSelection,
        ),
        (
            "creature_action",
            "Admit one creature operation on the owner. Spawn takes a diet value from 0 to 1; crossover and adjust_mutation take stable UIDs from list_creatures. Reuse the same idempotency key and payload after an uncertain response. Poll get_command_status for application.",
            json!({"type":"object","properties":{
                "action":{"oneOf":[
                    {"type":"object","properties":{"kind":{"const":"spawn"},"herbivore_tendency":{"type":"number","minimum":0,"maximum":1}},"required":["kind","herbivore_tendency"],"additionalProperties":false},
                    {"type":"object","properties":{"kind":{"const":"crossover"},"parent_a":identity,"parent_b":identity},"required":["kind","parent_a","parent_b"],"additionalProperties":false},
                    {"type":"object","properties":{"kind":{"const":"adjust_mutation"},"uid":identity,"delta_primary":{"type":"number"},"delta_secondary":{"type":"number"}},"required":["kind","uid","delta_primary","delta_secondary"],"additionalProperties":false}
                ]},
                "idempotency_key":{"type":"string","minLength":1,"maxLength":128}
            },"required":["action"],"additionalProperties":false}),
            ControlToolKind::CreatureAction,
        ),
    ] {
        builder = register_tool(builder, name, description, schema, kind, handle.clone());
    }

    builder = register_tool(
        builder,
        "list_presets",
        "List available scenario presets",
        json!({"type": "object", "additionalProperties": false}),
        ControlToolKind::ListPresets,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "apply_preset",
        "Apply a named scenario preset",
        json!({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": false
        }),
        ControlToolKind::ApplyPreset,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "list_knobs",
        "List all exposed configuration knobs",
        json!({"type": "object", "additionalProperties": false}),
        ControlToolKind::ListKnobs,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "get_config",
        "Fetch the entire simulation configuration",
        json!({"type": "object", "additionalProperties": false}),
        ControlToolKind::GetConfig,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "apply_updates",
        "Apply one or more knob updates by path",
        json!({
            "type": "object",
            "properties": {
                "updates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["path", "value"],
                        "properties": {
                            "path": {"type": "string"},
                            "value": {}
                        },
                        "additionalProperties": false
                    }
                }
            },
            "required": ["updates"],
            "additionalProperties": false
        }),
        ControlToolKind::ApplyUpdates,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "apply_patch",
        "Merge a JSON object patch into the configuration",
        json!({
            "type": "object",
            "properties": {
                "patch": {"type": "object"}
            },
            "required": ["patch"],
            "additionalProperties": false
        }),
        ControlToolKind::ApplyPatch,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "pause",
        "Pause the simulation",
        json!({
            "type": "object",
            "properties": {"idempotency_key": {"type": "string", "minLength": 1, "maxLength": 1024}},
            "additionalProperties": false
        }),
        ControlToolKind::Pause,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "resume",
        "Resume the simulation",
        json!({
            "type": "object",
            "properties": {"idempotency_key": {"type": "string", "minLength": 1, "maxLength": 1024}},
            "additionalProperties": false
        }),
        ControlToolKind::Resume,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "step",
        "Submit one scientific step; use create_step_batch and advance_step_batch for retained multi-step progress",
        json!({
            "type": "object",
            "properties": {
                "count": {"type": "integer", "minimum": 1, "maximum": 1},
                "idempotency_key": {"type": "string", "minLength": 1, "maxLength": 1024}
            },
            "additionalProperties": false
        }),
        ControlToolKind::Step,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "create_step_batch",
        "Reserve a process-scoped step batch without advancing science; resume execution only by its returned batch_id",
        json!({
            "type": "object",
            "properties": {
                "count": {"type": "integer", "minimum": 1, "maximum": MAX_STEP_BATCH},
                "idempotency_key": {"type": "string", "minLength": 1, "maxLength": 1024}
            },
            "required": ["count"],
            "additionalProperties": false
        }),
        ControlToolKind::CreateStepBatch,
        handle.clone(),
    );
    builder = register_tool(
        builder,
        "advance_step_batch",
        "Advance the exact retained batch within a bounded work budget; unknown identities are never recreated",
        json!({
            "type": "object",
            "properties": {
                "batch_id": {"type": "string", "minLength": 1, "maxLength": MAX_STEP_BATCH_ID_BYTES}
            },
            "required": ["batch_id"],
            "additionalProperties": false
        }),
        ControlToolKind::AdvanceStepBatch,
        handle.clone(),
    );
    builder = register_tool(
        builder,
        "get_step_batch",
        "Read bounded retained step receipts and partial progress without submitting any step",
        json!({
            "type": "object",
            "properties": {
                "batch_id": {"type": "string", "minLength": 1, "maxLength": MAX_STEP_BATCH_ID_BYTES},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_STEP_BATCH_PAGE_SIZE,
                    "default": MAX_STEP_BATCH_PAGE_SIZE}
            },
            "required": ["batch_id"],
            "additionalProperties": false
        }),
        ControlToolKind::GetStepBatch,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "set_speed",
        "Set the simulation speed (target TPS)",
        json!({
            "type": "object",
            "properties": {
                "speed": {"type": "number"},
                "idempotency_key": {"type": "string", "minLength": 1, "maxLength": 1024}
            },
            "required": ["speed"],
            "additionalProperties": false
        }),
        ControlToolKind::SetSpeed,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "get_status",
        "Retrieve current simulation status (tick, agent count, pause state, revision)",
        json!({"type": "object", "additionalProperties": false}),
        ControlToolKind::GetStatus,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "shutdown",
        "Request graceful simulation shutdown",
        json!({"type": "object", "additionalProperties": false}),
        ControlToolKind::Shutdown,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "get_command_status",
        "Look up status of a command by ID",
        json!({
            "type": "object",
            "properties": {
                "command_id": {"type": "string"}
            },
            "required": ["command_id"],
            "additionalProperties": false
        }),
        ControlToolKind::GetCommandStatus,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "map_generate",
        "Generate a procedural map artifact using rule tiles or a bounded periodic exemplar",
        json!({
            "type": "object",
            "properties": {
                "width": {"type": "integer", "minimum": 1},
                "height": {"type": "integer", "minimum": 1},
                "cell_size": {"type": "integer", "minimum": 1},
                "seed": {"type": "integer"},
                "tileset": {"type": "object"},
                "sample": {"type": "object", "description": format!("SamplePatternSpec; mutually exclusive with tileset; at most {} exemplar cells", scriptbots_core::MAX_SAMPLE_CELLS)}
            },
            "additionalProperties": false
        }),
        ControlToolKind::MapGenerate,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "map_apply",
        "Apply a procedural map artifact with retain, reposition or recorded culling policy and an optional scientific revision guard",
        json!({
            "type": "object",
            "properties": {
                "artifact": {
                    "description": "Map artifact as a JSON object, file path, raw JSON string, or hex-encoded postcard"
                },
                "existing_agent_policy": {"type": "string",
                    "enum": <MapApplyAgentPolicy as clap::ValueEnum>::value_variants(),
                    "default": MapApplyAgentPolicy::default()},
                "expected_scientific_revision": {"type": "integer", "minimum": 0,
                    "description": "Owner scientific revision from get_status; omission is unguarded"},
                "idempotency_key": {"type": "string"}
            },
            "required": ["artifact"],
            "additionalProperties": false
        }),
        ControlToolKind::MapApply,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "intervene",
        "Apply an intervention (drought, embargo, meteor, bloom, terrain paint, cohort injection, closed world) to the simulation",
        json!({
            "type": "object",
            "properties": {
                "intervention": {
                    "description": "Intervention definition object with kind and parameters"
                },
                "surface": {
                    "type": "string",
                    "description": "Originating surface (gpu, tui, rest, mcp, cli, script)"
                },
                "actor": {
                    "type": "string",
                    "description": "Actor identity"
                },
                "idempotency_key": {"type": "string"}
            },
            "required": ["intervention"],
            "additionalProperties": false
        }),
        ControlToolKind::Intervene,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "narrative_runs",
        "Discover validated stored run IDs for historical narrative queries; metadata alone does not establish events, completion or durability",
        json!({
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": crate::narrative_search::MAX_NARRATIVE_RUN_CATALOG_LIMIT,
                    "default": crate::narrative_search::DEFAULT_NARRATIVE_RUN_CATALOG_LIMIT
                },
                "cursor": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{16}:[0-9a-f]{32}$",
                    "description": "Exclusive descending timestamp/run-ID key returned as next_cursor by the previous page"
                }
            },
            "additionalProperties": false
        }),
        ControlToolKind::NarrativeRuns,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "narrative_islands",
        "Discover configured or observed islands in one recorded run, with retained row counts and tick ranges; this does not certify completion or durability",
        json!({
            "type": "object",
            "properties": {
                "run_id": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{32}$",
                    "description": "Canonical nonzero stored run ID; required for multi-run databases"
                },
                "after_island_id": {
                    "type": "integer", "minimum": 0, "maximum": u32::MAX,
                    "description": "Exclusive ascending island ID returned as next_after_island_id"
                },
                "limit": {
                    "type": "integer", "minimum": 1,
                    "maximum": crate::narrative_search::MAX_NARRATIVE_ISLAND_CATALOG_LIMIT,
                    "default": crate::narrative_search::DEFAULT_NARRATIVE_ISLAND_CATALOG_LIMIT
                }
            },
            "additionalProperties": false
        }),
        ControlToolKind::NarrativeIslands,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "narrative_population",
        "Read latest or historical population, birth, death, energy and health summaries for one explicit run and island. Optional through_tick is an inclusive upper tick bound; follow next_through_tick to inspect older observations. Rows preserve actual ticks and cadence gaps; truncated means older summaries were observed. Each page reads current retained evidence without advancing science or certifying complete history or durability.",
        json!({
            "type": "object",
            "properties": {
                "run_id": { "type": "string", "pattern": "^[0-9a-f]{32}$",
                    "description": "Required canonical nonzero stored run ID" },
                "island_id": { "type": "integer", "minimum": 0, "maximum": u32::MAX },
                "limit": { "type": "integer", "minimum": 1,
                    "maximum": crate::narrative_search::MAX_NARRATIVE_POPULATION_LIMIT,
                    "default": crate::narrative_search::DEFAULT_NARRATIVE_POPULATION_LIMIT },
                "through_tick": { "type": "string", "pattern": "^(0|[1-9][0-9]{0,19})$",
                    "description": "Optional inclusive maximum recorded tick as canonical decimal u64; omit for latest, or copy next_through_tick to read the next older window" }
            },
            "required": ["run_id", "island_id"],
            "additionalProperties": false
        }),
        ControlToolKind::NarrativePopulation,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "narrative_search",
        "Search simulation narrative events across a run or within one island using full-text BM25 index or in-memory fallback",
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Full-text query string (e.g. population, extinction, drought)"
                },
                "run_id": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{32}$",
                    "description": "Stored run ID; required for multi-run databases. Explicit selection never uses live memory."
                },
                "island_id": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": u32::MAX,
                    "description": "Optional island ID; requires stored events. Omit to search every island in the selected run or unattributed live events."
                },
                "from_tick": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional inclusive start tick"
                },
                "to_tick": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional exclusive end tick"
                },
                "limit": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 4096,
                    "description": "Max events to return (default 32, max 4096)"
                }
            },
            "required": ["query"],
            "additionalProperties": false
        }),
        ControlToolKind::NarrativeSearch,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "narrative_around",
        "Retrieve a chronological window of simulation narrative events across a run or within one island around a specific tick",
        json!({
            "type": "object",
            "properties": {
                "tick": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Center tick to retrieve events around"
                },
                "run_id": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{32}$",
                    "description": "Stored run ID; required for multi-run databases. Explicit selection never uses live memory."
                },
                "island_id": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": u32::MAX,
                    "description": "Optional island ID; requires stored events. Omit to include every island in the selected run or unattributed live events."
                },
                "window": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 10000,
                    "description": "Half-window size in ticks (default 100, max 10000)"
                }
            },
            "required": ["tick"],
            "additionalProperties": false
        }),
        ControlToolKind::NarrativeAround,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "get_version",
        "Retrieve simulation version, build git commit, rustc version, and capability flags",
        json!({"type": "object", "additionalProperties": false}),
        ControlToolKind::GetVersion,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "get_schema",
        "Retrieve system API schema, available REST routes, and registered MCP tool roster",
        json!({"type": "object", "additionalProperties": false}),
        ControlToolKind::GetSchema,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "experiment_create",
        "Create a matched-seed batch experiment with brain-family arms and ordered timed configuration interventions",
        json!({
            "type": "object",
            "properties": {
                "experiment_id": {"type": "string"},
                "description": {"type": "string"},
                "variants": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["variant_id", "brain_family"],
                        "properties": {
                            "variant_id": {"type": "string"},
                            "brain_family": {"type": "string"},
                            "config_overrides": {"type": "object"},
                            "interventions": {
                                "type": "array",
                                "maxItems": crate::experiment_runner::MAX_EXPERIMENT_INTERVENTIONS,
                                "description": format!(
                                    "Ordered patches at completed-tick boundaries before ticks_per_run; each nonempty patch is at most {} canonical JSON bytes and may change exposed numeric live configuration knobs",
                                    crate::experiment_runner::MAX_EXPERIMENT_INTERVENTION_PATCH_BYTES
                                ),
                                "items": {
                                    "type": "object",
                                    "required": ["tick", "set"],
                                    "properties": {
                                        "tick": {"type": "integer", "minimum": 0},
                                        "set": {"type": "object", "minProperties": 1}
                                    },
                                    "additionalProperties": false
                                }
                            }
                        },
                        "additionalProperties": false
                    }
                },
                "seeds": {
                    "type": "array",
                    "items": {"type": "integer"}
                },
                "ticks_per_run": {"type": "integer"},
                "max_concurrency": {"type": "integer"},
                "idempotency_key": {"type": "string"}
            },
            "required": ["variants", "seeds"],
            "additionalProperties": false
        }),
        ControlToolKind::ExperimentCreate,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "experiment_list",
        "List experiments with bounded pagination",
        json!({
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                "cursor": {"type": "string"}
            },
            "additionalProperties": false
        }),
        ControlToolKind::ExperimentList,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "experiment_status",
        "Look up full status and run records for an experiment by ID",
        json!({
            "type": "object",
            "properties": {
                "experiment_id": {"type": "string"}
            },
            "required": ["experiment_id"],
            "additionalProperties": false
        }),
        ControlToolKind::ExperimentStatus,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "experiment_run_artifacts",
        "Discover every downloadable file for one completed experiment run. Verifies its exact plan, run identity, artifact bytes and restored final owner without inspecting companion run files. Returns at most 33 files and a 256 KiB inventory; use artifact_get for metadata or the REST artifact download route for verified bytes. Does not advance the live world or modify experiment status.",
        json!({
            "type": "object",
            "properties": {
                "experiment_id": {
                    "type": "string", "minLength": 1,
                    "maxLength": crate::experiment_runner::MAX_RUN_COMPONENT_BYTES
                },
                "run_id": {
                    "type": "string", "minLength": 1,
                    "maxLength": crate::experiment_runner::MAX_RUN_COMPONENT_BYTES,
                    "description": "Exact completed run ID from this experiment's observed status"
                }
            },
            "required": ["experiment_id", "run_id"],
            "additionalProperties": false
        }),
        ControlToolKind::ExperimentRunArtifacts,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "experiment_compare",
        "Compare one final-state metric across two completed matched-seed variants. Revalidates every retained bundle and final owner checkpoint. Differences are challenger minus baseline; one seed is descriptive only. Does not advance or modify the live world. Retry a busy result after the active comparison finishes.",
        json!({
            "type": "object",
            "properties": {
                "experiment_id": {
                    "type": "string", "minLength": 1,
                    "maxLength": crate::experiment_runner::MAX_RUN_COMPONENT_BYTES
                },
                "baseline_variant": {
                    "type": "string", "minLength": 1,
                    "maxLength": crate::experiment_runner::MAX_RUN_COMPONENT_BYTES
                },
                "challenger_variant": {
                    "type": "string", "minLength": 1,
                    "maxLength": crate::experiment_runner::MAX_RUN_COMPONENT_BYTES,
                    "description": "A distinct variant in the same experiment"
                },
                "metric": {
                    "type": "string",
                    "enum": crate::experiment_runner::EXPERIMENT_ENDPOINT_METRICS,
                    "description": "Observed endpoint at the declared final tick; unavailable metrics are refused"
                }
            },
            "required": ["experiment_id", "baseline_variant", "challenger_variant", "metric"],
            "additionalProperties": false
        }),
        ControlToolKind::ExperimentCompare,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "experiment_compare_family",
        "Compare every selected completed variant and endpoint against one baseline. Revalidates each selected saved bundle once, then analyzes the entire challenger-by-metric matrix with one joint Benjamini-Hochberg family. Returns exact plan, generation, seed and inference metadata in at most 256 KiB; one seed is descriptive only. Missing metrics refuse the whole family. Does not advance science or change experiment status.",
        json!({
            "type": "object",
            "properties": {
                "experiment_id": {
                    "type": "string", "minLength": 1,
                    "maxLength": crate::experiment_runner::MAX_RUN_COMPONENT_BYTES
                },
                "baseline_variant": {
                    "type": "string", "minLength": 1,
                    "maxLength": crate::experiment_runner::MAX_RUN_COMPONENT_BYTES
                },
                "challenger_variants": {
                    "type": "array", "minItems": 1,
                    "maxItems": crate::control::MAX_EXPERIMENT_COMPARISON_CHALLENGERS,
                    "uniqueItems": true,
                    "items": {
                        "type": "string", "minLength": 1,
                        "maxLength": crate::experiment_runner::MAX_RUN_COMPONENT_BYTES
                    },
                    "description": "Distinct non-baseline variants, in report arm order"
                },
                "metrics": {
                    "type": "array", "minItems": 1,
                    "maxItems": crate::experiment_runner::EXPERIMENT_ENDPOINT_METRICS.len(),
                    "uniqueItems": true,
                    "items": {
                        "type": "string",
                        "enum": crate::experiment_runner::EXPERIMENT_ENDPOINT_METRICS
                    },
                    "description": "Distinct endpoint metrics, in report metric order; every requested cell must be available"
                }
            },
            "required": ["experiment_id", "baseline_variant", "challenger_variants", "metrics"],
            "additionalProperties": false
        }),
        ControlToolKind::ExperimentCompareFamily,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "experiment_cancel",
        "Cancel an active or pending experiment",
        json!({
            "type": "object",
            "properties": {
                "experiment_id": {"type": "string"}
            },
            "required": ["experiment_id"],
            "additionalProperties": false
        }),
        ControlToolKind::ExperimentCancel,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "experiment_resume",
        "Resume a cancelled experiment",
        json!({
            "type": "object",
            "properties": {
                "experiment_id": {"type": "string"}
            },
            "required": ["experiment_id"],
            "additionalProperties": false
        }),
        ControlToolKind::ExperimentResume,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "experiment_retry_failed",
        "Explicitly retry failed experiment runs from verified saved owner cuts, retaining failure evidence. Pass the observed status generation; poll experiment_status for completion.",
        json!({
            "type": "object",
            "properties": {
                "experiment_id": {"type": "string"},
                "expected_generation": {"type": "integer", "minimum": 0}
            },
            "required": ["experiment_id", "expected_generation"],
            "additionalProperties": false
        }),
        ControlToolKind::ExperimentRetryFailed,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "checkpoint_create",
        "Create a simulation checkpoint from current world state and persist as artifact",
        json!({
            "type": "object",
            "properties": {
                "description": {"type": "string"},
                "idempotency_key": {"type": "string"}
            },
            "additionalProperties": false
        }),
        ControlToolKind::CheckpointCreate,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "checkpoint_list",
        "List saved simulation checkpoints with bounded pagination",
        json!({
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                "cursor": {"type": "string"}
            },
            "additionalProperties": false
        }),
        ControlToolKind::CheckpointList,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "checkpoint_status",
        "Look up checkpoint metadata by ID",
        json!({
            "type": "object",
            "properties": {
                "checkpoint_id": {"type": "string"}
            },
            "required": ["checkpoint_id"],
            "additionalProperties": false
        }),
        ControlToolKind::CheckpointStatus,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "checkpoint_archive",
        "Inspect up to six occupied cells in one exact saved behavioral archive, including quality metric, original UID, genome hash and population headroom. This read does not advance the live owner. Reuse the returned next_cursor to page the same source.",
        json!({
            "type": "object",
            "properties": {
                "checkpoint_id": {"type": "string", "minLength": 1, "maxLength": MAX_CHECKPOINT_BRANCH_ID_BYTES},
                "session_id": {"type": "string", "pattern": "^(0|[1-9][0-9]{0,19})$"},
                "cursor": {"type": "string", "maxLength": 20}
            },
            "required": ["checkpoint_id", "session_id"],
            "additionalProperties": false
        }),
        ControlToolKind::CheckpointArchive,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "checkpoint_branch_archive_create",
        "Compare one inspected archived brain with an unchanged control from the same saved checkpoint. Immediate one-agent whole-world seeded injection uses fresh evaluator state, a new body and diet tendency 0.5; historical body, age and energy are not restored. Retain the exact full source descriptor, selection and idempotency key for uncertain retries. Admission does not prove completion.",
        json!({
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "pattern": "^(0|[1-9][0-9]{0,19})$"},
                "checkpoint": {
                    "type": "object",
                    "properties": {
                        "checkpoint_id": {"type": "string", "minLength": 1, "maxLength": MAX_CHECKPOINT_BRANCH_ID_BYTES},
                        "tick": {"type": "integer", "minimum": 0},
                        "agent_count": {"type": "integer", "minimum": 0},
                        "world_digest_v1": {"type": "string"},
                        "byte_size": {"type": "integer", "minimum": 1},
                        "checksum_blake3": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                        "checksum_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                        "schema": {"type": "string"},
                        "created_at_utc": {"type": "string"},
                        "description": {"type": ["string", "null"], "maxLength": 4096}
                    },
                    "required": ["checkpoint_id", "tick", "agent_count", "world_digest_v1", "byte_size",
                        "checksum_blake3", "checksum_sha256", "schema", "created_at_utc"],
                    "additionalProperties": false
                },
                "branch_name": {"type": "string", "minLength": 1, "maxLength": MAX_CHECKPOINT_BRANCH_NAME_BYTES,
                    "pattern": "^[A-Za-z0-9_-]+$"},
                "ticks": {"type": "integer", "minimum": 1, "maximum": MAX_CHECKPOINT_BRANCH_TICKS},
                "archive_selection": {
                    "type": "object",
                    "properties": {
                        "cell_id": {"type": "string", "pattern": "^(0|[1-9][0-9]{0,19})$"},
                        "agent_uid": {"type": "string", "pattern": "^(0|[1-9][0-9]{0,19})$"},
                        "genome_hash": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                        "source_checksum": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                        "placement_seed": {"type": "string", "pattern": "^(0|[1-9][0-9]{0,19})$"}
                    },
                    "required": ["cell_id", "agent_uid", "genome_hash", "source_checksum", "placement_seed"],
                    "additionalProperties": false
                },
                "idempotency_key": {"type": "string", "minLength": 1, "maxLength": MAX_CHECKPOINT_BRANCH_KEY_BYTES}
            },
            "required": ["session_id", "checkpoint", "branch_name", "ticks", "archive_selection", "idempotency_key"],
            "additionalProperties": false,
            "description": format!("The entire serialized request must fit {MAX_CHECKPOINT_BRANCH_REQUEST_BYTES} bytes; unknown source and selection fields are refused.")
        }),
        ControlToolKind::CheckpointArchiveBranchCreate,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "checkpoint_branch_list",
        "Discover admitted checkpoint studies, including recovered completed and stopped receipts, with bounded pagination. Reading history never resumes science or reconstructs a treatment request; download artifacts separately to verify retained bytes.",
        json!({
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                "cursor": {"type": "string"}
            },
            "additionalProperties": false
        }),
        ControlToolKind::CheckpointBranchList,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "checkpoint_branch_create",
        "Run a bounded independent future from a saved checkpoint, preserving the live owner. With an intervention, compare matched control and treatment futures; intervention_delay_ticks selects the completed boundary after the saved cut (default 0, strictly less than ticks). Reuse the exact idempotency key and payload after an uncertain response. Admission is not completion; poll checkpoint_branch_status and download artifact_id only after completion.",
        json!({
            "type": "object",
            "properties": {
                "checkpoint_id": {
                    "type": "string", "minLength": 1,
                    "maxLength": MAX_CHECKPOINT_BRANCH_ID_BYTES,
                    "pattern": "^[A-Za-z0-9_-]+$"
                },
                "branch_name": {
                    "type": "string", "minLength": 1,
                    "maxLength": MAX_CHECKPOINT_BRANCH_NAME_BYTES,
                    "pattern": "^[A-Za-z0-9_-]+$"
                },
                "ticks": {
                    "type": "integer", "minimum": 1,
                    "maximum": MAX_CHECKPOINT_BRANCH_TICKS,
                    "description": "Additional scientific ticks from the saved cut"
                },
                "intervention_delay_ticks": {
                    "type": "integer", "minimum": 0,
                    "maximum": MAX_CHECKPOINT_BRANCH_TICKS - 1,
                    "default": 0,
                    "description": "Completed transitions from the saved cut before treatment; must be less than ticks and nonzero requires intervention. Application precedes the next transition."
                },
                "intervention": {
                    "description": "Optional existing StudyIntervention; ConfigPatch uses its config object as params. Service validates parameters against the actual saved world.",
                    "anyOf": [
                        {"type": "null"},
                        {
                            "type": "object",
                            "properties": {
                                "type": {"type": "string", "enum": [
                                    "Drought", "ResourceShock", "TemperatureShift",
                                    "ClosedWorld", "Cooperation", "Core", "ConfigPatch"
                                ]},
                                "params": {"type": "object"}
                            },
                            "required": ["type", "params"],
                            "additionalProperties": false
                        }
                    ]
                },
                "idempotency_key": {
                    "type": "string", "minLength": 1,
                    "maxLength": MAX_CHECKPOINT_BRANCH_KEY_BYTES
                }
            },
            "required": ["checkpoint_id", "branch_name", "ticks", "idempotency_key"],
            "additionalProperties": false,
            "description": format!("Serialized request must fit {MAX_CHECKPOINT_BRANCH_REQUEST_BYTES} bytes; identifier/key limits are UTF-8 byte limits.")
        }),
        ControlToolKind::CheckpointBranchCreate,
        handle.clone(),
    );

    for (name, description, kind) in [
        (
            "checkpoint_branch_status",
            "Read observed managed checkpoint branch state. world_digest_v1 identifies the source checkpoint; only completed jobs expose their report artifact.",
            ControlToolKind::CheckpointBranchStatus,
        ),
        (
            "checkpoint_branch_cancel",
            "Request cooperative cancellation of a managed checkpoint branch. Cancelling is not proof that it has stopped; poll the observed status.",
            ControlToolKind::CheckpointBranchCancel,
        ),
    ] {
        builder = register_tool(
            builder,
            name,
            description,
            json!({
                "type": "object",
                "properties": {
                    "branch_id": {
                        "type": "string", "minLength": 1,
                        "maxLength": MAX_CHECKPOINT_BRANCH_ID_BYTES,
                        "pattern": "^[A-Za-z0-9_-]+$"
                    }
                },
                "required": ["branch_id"],
                "additionalProperties": false
            }),
            kind,
            handle.clone(),
        );
    }

    builder = register_tool(
        builder,
        "artifact_list",
        "List registered run artifacts and bundles with bounded pagination",
        json!({
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                "cursor": {"type": "string"}
            },
            "additionalProperties": false
        }),
        ControlToolKind::ArtifactList,
        handle.clone(),
    );

    builder = register_tool(
        builder,
        "artifact_get",
        "Get metadata for an artifact by ID",
        json!({
            "type": "object",
            "properties": {
                "artifact_id": {"type": "string"}
            },
            "required": ["artifact_id"],
            "additionalProperties": false
        }),
        ControlToolKind::ArtifactGet,
        handle,
    );

    builder
}

/// FastMCP's optional argument decoder treats explicit null as absence. Reject
/// malformed step arguments before that normalization can turn them into a tick.
struct StepArgumentsMiddleware;

impl Middleware for StepArgumentsMiddleware {
    fn on_request(
        &self,
        _ctx: &fastmcp_rust::McpContext,
        request: &JsonRpcRequest,
    ) -> McpResult<MiddlewareDecision> {
        if request.method == "tools/call"
            && let Some(params) = request.params.as_ref().and_then(Value::as_object)
            && params.get("name").and_then(Value::as_str) == Some("step")
            && params
                .get("arguments")
                .is_some_and(|value| !value.is_object())
        {
            return Err(McpError::new(
                McpErrorCode::InvalidParams,
                "step arguments must be a JSON object",
            ));
        }
        Ok(MiddlewareDecision::Continue)
    }
}

fn register_tool(
    builder: ServerBuilder,
    name: &str,
    description: &str,
    schema: Value,
    kind: ControlToolKind,
    handle: ControlHandle,
) -> ServerBuilder {
    debug_assert_eq!(ControlToolKind::from_name(name), Some(kind));
    builder.tool(ControlTool {
        handle,
        kind,
        name: name.to_string(),
        description: description.to_string(),
        schema,
    })
}

/// Shared per-process MCP HTTP state: one negotiated session guarded by
/// `dispatch_request_concurrent`. FastMCP retains the session mutex while a
/// handler runs because tool annotations do not guarantee mutation safety.
/// Separate work/command admission preserves capacity, not execution priority
/// over another request already holding this same session mutex.
#[derive(Clone)]
struct McpHttpState {
    server: Arc<Server>,
    // Owns the authority used by synchronous legacy dispatch. This runtime is
    // not driven as a background executor; registered control tools perform
    // synchronous calls through ControlHandle and do not spawn Asupersync tasks.
    context_runtime: Arc<asupersync::runtime::Runtime>,
    session: Arc<Mutex<Session>>,
    notification_sender: NotificationSender,
    request_sender: RequestSender,
    notifications_tx: tokio::sync::broadcast::Sender<JsonRpcRequest>,
}

impl McpHttpState {
    fn request_cx(&self) -> Cx {
        Cx::current().unwrap_or_else(|| {
            self.context_runtime
                .request_cx_with_budget(asupersync::types::Budget::INFINITE)
        })
    }
}

/// Dispatch one JSON-RPC request through the real fastmcp router.
///
/// Requests carrying an `id` receive a JSON-RPC response; notifications (no
/// `id`) are accepted with HTTP 202 and never produce a response body. The
/// registered control-tool roster is reachable exactly as MCP clients
/// expect: `initialize`, `tools/list`, then `tools/call`.
async fn handle_mcp_http_request(
    State(state): State<McpHttpState>,
    Json(request): Json<JsonRpcRequest>,
) -> Response {
    dispatch_mcp_http_request(state, request, &MCP_DISPATCH_SLOTS).await
}

async fn dispatch_mcp_http_request(
    state: McpHttpState,
    request: JsonRpcRequest,
    slots: &ControlWorkSlots,
) -> Response {
    let method = request.method.clone();
    let id = request.id.clone();
    let lane = mcp_request_work_lane(&request);
    let cx = state.request_cx();
    // FastMCP dispatch and its session mutex are synchronous. Capture the
    // caller's context before moving that work off the HTTP async worker.
    match slots
        .run(lane, move || {
            Ok(state.server.dispatch_request_concurrent(
                &cx,
                &state.session,
                request,
                &state.notification_sender,
                &state.request_sender,
            ))
        })
        .await
    {
        Ok(Some(message)) => Json(message).into_response(),
        Ok(None) => {
            if let Some(request_id) = id {
                let (code, message) = if method == "initialize" {
                    (
                        -32602,
                        "Unsupported protocol version; supported versions: [\"2024-11-05\"]",
                    )
                } else {
                    (
                        -32600,
                        "Invalid Request: unhandled or rejected by MCP server",
                    )
                };
                let err_response = serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {
                        "code": code,
                        "message": message
                    }
                });
                Json(err_response).into_response()
            } else {
                StatusCode::ACCEPTED.into_response()
            }
        }
        Err(error) => {
            warn!(?error, "MCP HTTP dispatch task failed");
            if error.status == StatusCode::SERVICE_UNAVAILABLE {
                return if let Some(request_id) = id {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(json!({
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "error": {
                                "code": -32000,
                                "message": error.message,
                                "data": {"kind": "capacity", "retryable": true, "operation_started": false}
                            }
                        })),
                    ).into_response()
                } else {
                    // A refused notification was not accepted for dispatch.
                    StatusCode::SERVICE_UNAVAILABLE.into_response()
                };
            }
            if let Some(request_id) = id {
                Json(json!({
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32603, "message": "MCP dispatch task failed"}
                }))
                .into_response()
            } else {
                StatusCode::INTERNAL_SERVER_ERROR.into_response()
            }
        }
    }
}

async fn handle_mcp_http_notification(
    State(state): State<McpHttpState>,
    Json(notification): Json<JsonRpcRequest>,
) -> Response {
    if notification.id.is_some() || !notification.method.starts_with("notifications/") {
        return StatusCode::BAD_REQUEST.into_response();
    }
    handle_mcp_http_request(State(state), Json(notification)).await
}

async fn handle_mcp_http_events(
    State(state): State<McpHttpState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    // Send initial MCP SSE endpoint event informing client where to POST JSON-RPC requests.
    let endpoint_event = Ok(Event::default().event("endpoint").data("/mcp"));
    let initial_stream = futures_util::stream::once(async move { endpoint_event });

    // Broadcast stream for server-initiated notifications.
    let rx = state.notifications_tx.subscribe();
    let notif_stream = futures_util::stream::unfold(rx, |mut rx| async move {
        match rx.recv().await {
            Ok(request) => {
                let json = serde_json::to_string(&request).unwrap_or_default();
                let event = Event::default().event("message").data(json);
                Some((Ok::<Event, Infallible>(event), rx))
            }
            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                let event = Event::default().event("gap").data(r#"{"gap":true}"#);
                Some((Ok::<Event, Infallible>(event), rx))
            }
            Err(tokio::sync::broadcast::error::RecvError::Closed) => None,
        }
    });

    let combined = initial_stream.chain(notif_stream);
    Sse::new(combined).keep_alive(
        axum::response::sse::KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keep-alive"),
    )
}

async fn handle_mcp_http_health() -> Json<Value> {
    Json(json!({
        "status": "healthy",
        "transport": "http",
    }))
}

async fn serve_prepared_mcp_server(
    prepared: PreparedMcpServer,
    shutdown: watch::Receiver<bool>,
) -> Result<()> {
    info!(address = %prepared.address, "MCP HTTP server listening");
    let mut shutdown_signal = shutdown.clone();
    axum::serve(prepared.listener, prepared.router)
        .with_graceful_shutdown(async move {
            let _ = shutdown_signal.wait_for(|stop| *stop).await;
        })
        .await
        .context("MCP HTTP control server errored")
}

#[derive(Clone)]
struct ControlTool {
    handle: ControlHandle,
    kind: ControlToolKind,
    name: String,
    description: String,
    schema: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McpCheckpointBranchPageRequest {
    limit: Option<usize>,
    cursor: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McpCheckpointBranchIdRequest {
    branch_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McpExperimentRetryFailedRequest {
    experiment_id: String,
    expected_generation: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McpExperimentRunArtifactsRequest {
    experiment_id: String,
    run_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McpStepBatchIdentity {
    batch_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McpStepBatchPage {
    batch_id: String,
    #[serde(default)]
    offset: u64,
    #[serde(default = "default_step_batch_page_limit")]
    limit: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ControlToolKind {
    ReplayCapabilities,
    ReplayReview,
    ArtifactExportDestination,
    ArtifactExport,
    GetObservatory,
    GetNativeView,
    SetNativeView,
    ListCreatures,
    InspectCreature,
    GetSelection,
    UpdateSelection,
    CreatureAction,
    ListPresets,
    ApplyPreset,
    ListKnobs,
    GetConfig,
    ApplyUpdates,
    ApplyPatch,
    Pause,
    Resume,
    Step,
    CreateStepBatch,
    AdvanceStepBatch,
    GetStepBatch,
    SetSpeed,
    GetStatus,
    Shutdown,
    GetCommandStatus,
    MapGenerate,
    MapApply,
    Intervene,
    NarrativeSearch,
    NarrativeAround,
    NarrativeRuns,
    NarrativeIslands,
    NarrativePopulation,
    GetVersion,
    GetSchema,
    ExperimentCreate,
    ExperimentList,
    ExperimentStatus,
    ExperimentRunArtifacts,
    ExperimentCompare,
    ExperimentCompareFamily,
    ExperimentCancel,
    ExperimentResume,
    ExperimentRetryFailed,
    CheckpointCreate,
    CheckpointList,
    CheckpointStatus,
    CheckpointArchive,
    CheckpointArchiveBranchCreate,
    CheckpointBranchCreate,
    CheckpointBranchList,
    CheckpointBranchStatus,
    CheckpointBranchCancel,
    ArtifactList,
    ArtifactGet,
}

impl ControlToolKind {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "replay_capabilities" => Self::ReplayCapabilities,
            "replay_review" => Self::ReplayReview,
            "artifact_export_destination" => Self::ArtifactExportDestination,
            "artifact_export" => Self::ArtifactExport,
            "get_observatory" => Self::GetObservatory,
            "get_native_view" => Self::GetNativeView,
            "set_native_view" => Self::SetNativeView,
            "list_creatures" => Self::ListCreatures,
            "inspect_creature" => Self::InspectCreature,
            "get_selection" => Self::GetSelection,
            "update_selection" => Self::UpdateSelection,
            "creature_action" => Self::CreatureAction,
            "list_presets" => Self::ListPresets,
            "apply_preset" => Self::ApplyPreset,
            "list_knobs" => Self::ListKnobs,
            "get_config" => Self::GetConfig,
            "apply_updates" => Self::ApplyUpdates,
            "apply_patch" => Self::ApplyPatch,
            "pause" => Self::Pause,
            "resume" => Self::Resume,
            "step" => Self::Step,
            "create_step_batch" => Self::CreateStepBatch,
            "advance_step_batch" => Self::AdvanceStepBatch,
            "get_step_batch" => Self::GetStepBatch,
            "set_speed" => Self::SetSpeed,
            "get_status" => Self::GetStatus,
            "shutdown" => Self::Shutdown,
            "get_command_status" => Self::GetCommandStatus,
            "map_generate" => Self::MapGenerate,
            "map_apply" => Self::MapApply,
            "intervene" => Self::Intervene,
            "narrative_search" => Self::NarrativeSearch,
            "narrative_around" => Self::NarrativeAround,
            "narrative_runs" => Self::NarrativeRuns,
            "narrative_islands" => Self::NarrativeIslands,
            "narrative_population" => Self::NarrativePopulation,
            "get_version" => Self::GetVersion,
            "get_schema" => Self::GetSchema,
            "experiment_create" => Self::ExperimentCreate,
            "experiment_list" => Self::ExperimentList,
            "experiment_status" => Self::ExperimentStatus,
            "experiment_run_artifacts" => Self::ExperimentRunArtifacts,
            "experiment_compare" => Self::ExperimentCompare,
            "experiment_compare_family" => Self::ExperimentCompareFamily,
            "experiment_cancel" => Self::ExperimentCancel,
            "experiment_resume" => Self::ExperimentResume,
            "experiment_retry_failed" => Self::ExperimentRetryFailed,
            "checkpoint_create" => Self::CheckpointCreate,
            "checkpoint_list" => Self::CheckpointList,
            "checkpoint_status" => Self::CheckpointStatus,
            "checkpoint_archive" => Self::CheckpointArchive,
            "checkpoint_branch_archive_create" => Self::CheckpointArchiveBranchCreate,
            "checkpoint_branch_create" => Self::CheckpointBranchCreate,
            "checkpoint_branch_list" => Self::CheckpointBranchList,
            "checkpoint_branch_status" => Self::CheckpointBranchStatus,
            "checkpoint_branch_cancel" => Self::CheckpointBranchCancel,
            "artifact_list" => Self::ArtifactList,
            "artifact_get" => Self::ArtifactGet,
            _ => return None,
        })
    }

    const fn work_lane(self) -> ControlWorkLane {
        match self {
            Self::ApplyPreset
            | Self::ApplyUpdates
            | Self::ApplyPatch
            | Self::Pause
            | Self::Resume
            | Self::Step
            | Self::CreateStepBatch
            | Self::AdvanceStepBatch
            | Self::GetStepBatch
            | Self::SetSpeed
            | Self::GetStatus
            | Self::Shutdown
            | Self::GetCommandStatus
            | Self::Intervene
            | Self::GetVersion
            | Self::GetSchema
            | Self::GetNativeView
            | Self::SetNativeView
            | Self::ReplayCapabilities
            | Self::ArtifactExportDestination
            | Self::GetSelection
            | Self::UpdateSelection
            | Self::CreatureAction
            | Self::ExperimentCancel
            | Self::CheckpointBranchCancel => ControlWorkLane::Command,
            Self::ListPresets
            | Self::GetObservatory
            | Self::ReplayReview
            | Self::ArtifactExport
            | Self::ListCreatures
            | Self::InspectCreature
            | Self::ListKnobs
            | Self::GetConfig
            | Self::MapGenerate
            | Self::MapApply
            | Self::NarrativeSearch
            | Self::NarrativeAround
            | Self::NarrativeRuns
            | Self::NarrativeIslands
            | Self::NarrativePopulation
            | Self::ExperimentCreate
            | Self::ExperimentList
            | Self::ExperimentStatus
            | Self::ExperimentRunArtifacts
            | Self::ExperimentCompare
            | Self::ExperimentCompareFamily
            | Self::ExperimentResume
            | Self::ExperimentRetryFailed
            | Self::CheckpointCreate
            | Self::CheckpointList
            | Self::CheckpointStatus
            | Self::CheckpointArchive
            | Self::CheckpointArchiveBranchCreate
            | Self::CheckpointBranchCreate
            | Self::CheckpointBranchList
            | Self::CheckpointBranchStatus
            | Self::ArtifactList
            | Self::ArtifactGet => ControlWorkLane::Work,
        }
    }
}

fn mcp_request_work_lane(request: &JsonRpcRequest) -> ControlWorkLane {
    match request.method.as_str() {
        "initialize" | "notifications/initialized" | "ping" | "tools/list" => {
            ControlWorkLane::Command
        }
        "tools/call" => request
            .params
            .as_ref()
            .and_then(|params| params.get("name"))
            .and_then(Value::as_str)
            .and_then(ControlToolKind::from_name)
            .map_or(ControlWorkLane::Work, ControlToolKind::work_lane),
        _ => ControlWorkLane::Work,
    }
}

impl ToolHandler for ControlTool {
    fn definition(&self) -> fastmcp_rust::Tool {
        fastmcp_rust::Tool {
            name: self.name.clone(),
            description: Some(self.description.clone()),
            input_schema: self.schema.clone(),
            annotations: None,
            icon: None,
            version: None,
            tags: Vec::new(),
            output_schema: None,
        }
    }

    fn call(&self, _ctx: &fastmcp_rust::McpContext, arguments: Value) -> McpResult<Vec<Content>> {
        // Includes stdio/direct callers. The dispatch budget is distinct, so
        // HTTP never recursively acquires the same limited permit. This scope
        // owns admission through the joined large-stack worker and formatting.
        let _permit = CONTROL_WORK_SLOTS
            .try_admit(self.kind.work_lane())
            .map_err(|error| McpError::new(McpErrorCode::ToolExecutionError, error.message))?;
        if matches!(
            self.kind,
            ControlToolKind::Step
                | ControlToolKind::GetObservatory
                | ControlToolKind::ReplayCapabilities
                | ControlToolKind::ReplayReview
                | ControlToolKind::ArtifactExportDestination
                | ControlToolKind::ArtifactExport
                | ControlToolKind::GetNativeView
                | ControlToolKind::SetNativeView
                | ControlToolKind::ListCreatures
                | ControlToolKind::InspectCreature
                | ControlToolKind::GetSelection
                | ControlToolKind::UpdateSelection
                | ControlToolKind::CreatureAction
                | ControlToolKind::CreateStepBatch
                | ControlToolKind::AdvanceStepBatch
                | ControlToolKind::GetStepBatch
                | ControlToolKind::ExperimentRunArtifacts
                | ControlToolKind::ExperimentCompare
                | ControlToolKind::ExperimentRetryFailed
                | ControlToolKind::CheckpointArchive
                | ControlToolKind::CheckpointArchiveBranchCreate
                | ControlToolKind::CheckpointBranchCreate
                | ControlToolKind::CheckpointBranchList
                | ControlToolKind::CheckpointBranchStatus
                | ControlToolKind::CheckpointBranchCancel
                | ControlToolKind::NarrativeRuns
                | ControlToolKind::NarrativeIslands
                | ControlToolKind::NarrativePopulation
        ) && !arguments.is_object()
        {
            return Err(McpError::new(
                McpErrorCode::InvalidParams,
                format!("{} arguments must be a JSON object", self.name),
            ));
        }
        let arguments = arguments.as_object().cloned().unwrap_or_default();
        match self.kind {
            ControlToolKind::ReplayCapabilities
            | ControlToolKind::ReplayReview
            | ControlToolKind::ArtifactExportDestination
            | ControlToolKind::ArtifactExport => self.lab_view_tool(Value::Object(arguments)),
            ControlToolKind::GetObservatory
            | ControlToolKind::GetNativeView
            | ControlToolKind::SetNativeView
            | ControlToolKind::ListCreatures
            | ControlToolKind::InspectCreature
            | ControlToolKind::GetSelection
            | ControlToolKind::UpdateSelection
            | ControlToolKind::CreatureAction => self.observatory_tool(Value::Object(arguments)),
            ControlToolKind::ListPresets => {
                let presets: Vec<&'static str> =
                    PresetKind::all().iter().map(|p| p.as_str()).collect();
                make_tool_result(presets)
            }
            ControlToolKind::ApplyPreset => {
                let name_value =
                    arguments
                        .get("name")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| {
                            McpError::new(McpErrorCode::InvalidParams, "missing 'name' field")
                        })?;
                let kind = PresetKind::from_name(name_value).ok_or_else(|| {
                    McpError::new(
                        McpErrorCode::InvalidParams,
                        format!("unknown preset: {}", name_value),
                    )
                })?;
                let handle = self.handle.clone();
                let status = run_control_mcp_sync(move || handle.apply_patch(kind.patch()))?;
                make_tool_result(status)
            }
            ControlToolKind::ListKnobs => {
                let handle = self.handle.clone();
                let knobs = run_control_mcp_sync(move || handle.list_knobs())?;
                make_tool_result(knobs)
            }
            ControlToolKind::GetConfig => {
                let handle = self.handle.clone();
                let snapshot = run_control_mcp_sync(move || handle.snapshot())?;
                make_tool_result(snapshot)
            }
            ControlToolKind::ApplyUpdates => {
                let updates_value = arguments.get("updates").ok_or_else(|| {
                    McpError::new(McpErrorCode::InvalidParams, "missing 'updates' field")
                })?;
                let updates: Vec<KnobUpdate> = serde_json::from_value(updates_value.clone())
                    .map_err(|err| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid updates payload: {err}"),
                        )
                    })?;
                if updates.is_empty() {
                    return Err(McpError::new(
                        McpErrorCode::InvalidParams,
                        "updates cannot be empty",
                    ));
                }
                let handle = self.handle.clone();
                let status = run_control_mcp_sync(move || handle.apply_updates(&updates))?;
                make_tool_result(status)
            }
            ControlToolKind::ApplyPatch => {
                let patch_value = arguments.get("patch").cloned().ok_or_else(|| {
                    McpError::new(McpErrorCode::InvalidParams, "missing 'patch' field")
                })?;
                if !patch_value.is_object() {
                    return Err(McpError::new(
                        McpErrorCode::InvalidParams,
                        "patch must be a JSON object",
                    ));
                }
                let handle = self.handle.clone();
                let status = run_control_mcp_sync(move || handle.apply_patch(patch_value))?;
                make_tool_result(status)
            }
            // These four returned the REQUEST echoed back as though it were the
            // result: `{"paused": true}` restated what was asked for, and
            // `{"stepped": count}` / `{"speed": speed}` echoed the caller's own
            // arguments. None of it was observed — a fabricated confirmation
            // reads exactly like a real one, and the receipt that could have
            // answered honestly was built and discarded (bd-2z0.4.9). This also
            // left the GetCommandStatus tool below able to look up ids that no
            // other tool ever handed out.
            ControlToolKind::Pause => {
                let key = mcp_idempotency_key(&arguments);
                let handle = self.handle.clone();
                let status = run_control_mcp_sync(move || handle.pause(key.as_deref()))?;
                make_tool_result(status)
            }
            ControlToolKind::Resume => {
                let key = mcp_idempotency_key(&arguments);
                let handle = self.handle.clone();
                let status = run_control_mcp_sync(move || handle.resume(key.as_deref()))?;
                make_tool_result(status)
            }
            ControlToolKind::Step => {
                if arguments
                    .keys()
                    .any(|key| key != "count" && key != "idempotency_key")
                {
                    return Err(McpError::new(
                        McpErrorCode::InvalidParams,
                        "step accepts only count and idempotency_key",
                    ));
                }
                let count = match arguments.get("count") {
                    None => 1,
                    Some(value) => value.as_u64().ok_or_else(|| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            "count must be a positive integer",
                        )
                    })?,
                };
                if count > 1 {
                    return Err(McpError::new(
                        McpErrorCode::InvalidParams,
                        SINGLE_STEP_REQUIRED_MESSAGE,
                    ));
                }
                if let Some(value) = arguments.get("idempotency_key")
                    && !value.as_str().is_some_and(|key| {
                        let key = key.trim();
                        !key.is_empty() && key.len() <= 1024
                    })
                {
                    return Err(McpError::new(
                        McpErrorCode::InvalidParams,
                        "idempotency_key must contain 1..=1024 bytes",
                    ));
                }
                let key = mcp_idempotency_key(&arguments);
                let handle = self.handle.clone();
                let status =
                    run_control_mcp_sync(move || handle.step_count(count, key.as_deref()))?;
                make_tool_result(status)
            }
            ControlToolKind::CreateStepBatch => {
                let request: CreateStepBatchRequestBody =
                    serde_json::from_value(Value::Object(arguments)).map_err(|error| {
                        McpError::new(McpErrorCode::InvalidParams, error.to_string())
                    })?;
                let handle = self.handle.clone();
                let batch = run_control_mcp_sync(move || {
                    handle.create_step_batch(request.count, request.idempotency_key.as_deref())
                })?;
                make_tool_result(batch)
            }
            ControlToolKind::AdvanceStepBatch => {
                let request: McpStepBatchIdentity =
                    serde_json::from_value(Value::Object(arguments)).map_err(|error| {
                        McpError::new(McpErrorCode::InvalidParams, error.to_string())
                    })?;
                let handle = self.handle.clone();
                let batch =
                    run_control_mcp_sync(move || handle.advance_step_batch(&request.batch_id))?;
                make_tool_result(batch)
            }
            ControlToolKind::GetStepBatch => {
                let request: McpStepBatchPage = serde_json::from_value(Value::Object(arguments))
                    .map_err(|error| {
                        McpError::new(McpErrorCode::InvalidParams, error.to_string())
                    })?;
                let handle = self.handle.clone();
                let batch = run_control_mcp_sync(move || {
                    handle.step_batch_status(&request.batch_id, request.offset, request.limit)
                })?;
                make_tool_result(batch)
            }
            ControlToolKind::SetSpeed => {
                let speed = arguments
                    .get("speed")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| {
                        McpError::new(McpErrorCode::InvalidParams, "missing 'speed' parameter")
                    })? as f32;
                let key = mcp_idempotency_key(&arguments);
                let handle = self.handle.clone();
                let status = run_control_mcp_sync(move || handle.set_speed(speed, key.as_deref()))?;
                make_tool_result(status)
            }
            ControlToolKind::GetStatus => {
                let handle = self.handle.clone();
                let status = run_control_mcp_sync(move || handle.status())?;
                make_tool_result(status)
            }
            ControlToolKind::Shutdown => {
                let handle = self.handle.clone();
                let status = run_control_mcp_sync(move || handle.shutdown())?;
                make_tool_result(status)
            }
            ControlToolKind::GetCommandStatus => {
                let command_id = arguments
                    .get("command_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            "missing 'command_id' parameter",
                        )
                    })?
                    .to_string();
                let handle = self.handle.clone();
                let status = run_control_mcp_sync(move || handle.command_status(&command_id))?;
                make_tool_result(status)
            }
            ControlToolKind::MapGenerate => {
                let req: MapGenerateRequestBody = serde_json::from_value(Value::Object(arguments))
                    .map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid map generate request payload: {error}"),
                        )
                    })?;
                let generator_config = req.generator_config().map_err(|error| {
                    McpError::new(McpErrorCode::InvalidParams, error.to_string())
                })?;
                let handle = self.handle.clone();
                let artifact = run_control_mcp_sync(move || {
                    let (def_w, def_h, def_cell) = handle
                        .read_snapshot()
                        .map(|s| {
                            (
                                s.layers.terrain.width,
                                s.layers.terrain.height,
                                s.layers.terrain.cell_size,
                            )
                        })
                        .unwrap_or((100, 100, 50));
                    let width = req.width.unwrap_or(def_w);
                    let height = req.height.unwrap_or(def_h);
                    let seed = req.seed.unwrap_or(0x5a4f_4d41);
                    handle.generate_map(
                        width,
                        height,
                        req.cell_size.or(Some(def_cell)),
                        seed,
                        generator_config,
                    )
                })?;
                make_tool_result(artifact)
            }
            ControlToolKind::MapApply => {
                let key = mcp_idempotency_key(&arguments);
                let req: MapApplyRequestBody = serde_json::from_value(Value::Object(arguments))
                    .map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid map apply request: {error}"),
                        )
                    })?;
                let artifact = parse_map_artifact(&req.artifact).map_err(|e| {
                    McpError::new(
                        McpErrorCode::InvalidParams,
                        format!("invalid map artifact: {e}"),
                    )
                })?;
                let id_key = key.as_deref();
                let handle = self.handle.clone();
                let status = run_control_mcp_sync(move || {
                    handle.apply_map(
                        artifact,
                        req.existing_agent_policy.into(),
                        req.expected_scientific_revision,
                        id_key,
                    )
                })?;
                make_tool_result(status)
            }
            ControlToolKind::Intervene => {
                let intervention_val = arguments.get("intervention").ok_or_else(|| {
                    McpError::new(
                        McpErrorCode::InvalidParams,
                        "missing 'intervention' parameter",
                    )
                })?;
                let req_body = InterveneRequestBody {
                    intervention: intervention_val.clone(),
                    surface: arguments
                        .get("surface")
                        .and_then(|s| s.as_str())
                        .map(|s| s.to_owned())
                        .or_else(|| Some("mcp".to_owned())),
                    actor: arguments
                        .get("actor")
                        .and_then(|a| a.as_str())
                        .map(|s| s.to_owned())
                        .or_else(|| Some("mcp_client".to_owned())),
                    idempotency_key: mcp_idempotency_key(&arguments),
                };
                let cmd = parse_intervention_command(&req_body).map_err(|e| {
                    McpError::new(
                        McpErrorCode::InvalidParams,
                        format!("invalid intervention specification: {e}"),
                    )
                })?;
                let key = mcp_idempotency_key(&arguments);
                let id_key = key.as_deref();
                let handle = self.handle.clone();
                let status = run_control_mcp_sync(move || handle.intervene(cmd, id_key))?;
                make_tool_result(status)
            }
            ControlToolKind::NarrativeRuns => {
                let query: NarrativeRunCatalogQuery =
                    serde_json::from_value(Value::Object(arguments)).map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid narrative_runs parameters: {error}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let page = run_control_mcp_sync(move || handle.narrative_runs(query))?;
                make_tool_result(page)
            }
            ControlToolKind::NarrativePopulation => {
                let query: NarrativePopulationQuery =
                    serde_json::from_value(Value::Object(arguments)).map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid narrative_population parameters: {error}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let page = run_control_mcp_sync(move || handle.narrative_population(query))?;
                make_tool_result(page)
            }
            ControlToolKind::NarrativeIslands => {
                let query: NarrativeIslandCatalogQuery =
                    serde_json::from_value(Value::Object(arguments)).map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid narrative_islands parameters: {error}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let page = run_control_mcp_sync(move || handle.narrative_islands(query))?;
                make_tool_result(page)
            }
            ControlToolKind::NarrativeSearch => {
                let query: NarrativeSearchQuery = serde_json::from_value(Value::Object(arguments))
                    .map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid narrative_search parameters: {error}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let hits = run_control_mcp_sync(move || handle.narrative_search(query))?;
                make_tool_result(hits)
            }
            ControlToolKind::NarrativeAround => {
                let query: NarrativeAroundQuery = serde_json::from_value(Value::Object(arguments))
                    .map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid narrative_around parameters: {error}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let hits = run_control_mcp_sync(move || handle.narrative_around(query))?;
                make_tool_result(hits)
            }
            ControlToolKind::GetVersion => {
                let handle = self.handle.clone();
                let version = run_control_mcp_sync(move || Ok(handle.version()))?;
                make_tool_result(version)
            }
            ControlToolKind::GetSchema => {
                let handle = self.handle.clone();
                let schema = run_control_mcp_sync(move || Ok(handle.schema()))?;
                make_tool_result(schema)
            }
            ControlToolKind::ExperimentCreate => {
                let req: ExperimentCreateRequest = serde_json::from_value(Value::Object(arguments))
                    .map_err(|e| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid experiment_create parameters: {e}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let res = run_control_mcp_sync(move || handle.create_experiment(req))?;
                make_tool_result(res)
            }
            ControlToolKind::ExperimentList => {
                let limit = arguments
                    .get("limit")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize);
                let cursor = arguments
                    .get("cursor")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
                let handle = self.handle.clone();
                let res = run_control_mcp_sync(move || {
                    handle.list_experiments(limit, cursor.as_deref())
                })?;
                make_tool_result(res)
            }
            ControlToolKind::ExperimentStatus => {
                let experiment_id = arguments
                    .get("experiment_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        McpError::new(McpErrorCode::InvalidParams, "missing 'experiment_id' field")
                    })?
                    .to_string();
                let handle = self.handle.clone();
                let res = run_control_mcp_sync(move || handle.get_experiment(&experiment_id))?;
                make_tool_result(res)
            }
            ControlToolKind::ExperimentRunArtifacts => {
                let request: McpExperimentRunArtifactsRequest =
                    serde_json::from_value(Value::Object(arguments)).map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid experiment_run_artifacts parameters: {error}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let inventory = run_control_mcp_sync(move || {
                    handle.get_experiment_run_artifacts(&request.experiment_id, &request.run_id)
                })?;
                make_tool_result(inventory)
            }
            ControlToolKind::ExperimentCompare => {
                let request: McpExperimentComparisonRequest =
                    serde_json::from_value(Value::Object(arguments)).map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid experiment_compare parameters: {error}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let comparison = run_control_mcp_sync(move || {
                    handle.compare_experiment_variants(
                        &request.experiment_id,
                        &request.baseline_variant,
                        &request.challenger_variant,
                        &request.metric,
                    )
                })?;
                make_tool_result(comparison)
            }
            ControlToolKind::ExperimentCompareFamily => {
                let request: McpExperimentComparisonFamilyRequest =
                    serde_json::from_value(Value::Object(arguments)).map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid experiment_compare_family parameters: {error}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let family = run_control_mcp_sync(move || {
                    let challengers = request
                        .challenger_variants
                        .iter()
                        .map(String::as_str)
                        .collect::<Vec<_>>();
                    let metrics = request
                        .metrics
                        .iter()
                        .map(String::as_str)
                        .collect::<Vec<_>>();
                    handle.compare_experiment_family(
                        &request.experiment_id,
                        &request.baseline_variant,
                        &challengers,
                        &metrics,
                    )
                })?;
                make_tool_result(family)
            }
            ControlToolKind::ExperimentCancel => {
                let experiment_id = arguments
                    .get("experiment_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        McpError::new(McpErrorCode::InvalidParams, "missing 'experiment_id' field")
                    })?
                    .to_string();
                let handle = self.handle.clone();
                let res = run_control_mcp_sync(move || handle.cancel_experiment(&experiment_id))?;
                make_tool_result(res)
            }
            ControlToolKind::ExperimentResume => {
                let experiment_id = arguments
                    .get("experiment_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        McpError::new(McpErrorCode::InvalidParams, "missing 'experiment_id' field")
                    })?
                    .to_string();
                let handle = self.handle.clone();
                let res = run_control_mcp_sync(move || handle.resume_experiment(&experiment_id))?;
                make_tool_result(res)
            }
            ControlToolKind::ExperimentRetryFailed => {
                let request: McpExperimentRetryFailedRequest =
                    serde_json::from_value(Value::Object(arguments)).map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid experiment_retry_failed parameters: {error}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let status = run_control_mcp_sync(move || {
                    handle.retry_failed_experiment(
                        &request.experiment_id,
                        request.expected_generation,
                    )
                })?;
                make_tool_result(status)
            }
            ControlToolKind::CheckpointCreate => {
                let req: CheckpointCreateRequest = serde_json::from_value(Value::Object(arguments))
                    .map_err(|e| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid checkpoint_create parameters: {e}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let res = run_control_mcp_sync(move || handle.create_checkpoint(req))?;
                make_tool_result(res)
            }
            ControlToolKind::CheckpointList => {
                let limit = arguments
                    .get("limit")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize);
                let cursor = arguments
                    .get("cursor")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
                let handle = self.handle.clone();
                let res = run_control_mcp_sync(move || {
                    handle.list_checkpoints(limit, cursor.as_deref())
                })?;
                make_tool_result(res)
            }
            ControlToolKind::CheckpointStatus => {
                let checkpoint_id = arguments
                    .get("checkpoint_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        McpError::new(McpErrorCode::InvalidParams, "missing 'checkpoint_id' field")
                    })?
                    .to_string();
                let handle = self.handle.clone();
                let res = run_control_mcp_sync(move || handle.get_checkpoint(&checkpoint_id))?;
                make_tool_result(res)
            }
            ControlToolKind::CheckpointBranchList => {
                let request: McpCheckpointBranchPageRequest =
                    serde_json::from_value(Value::Object(arguments)).map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid checkpoint_branch_list parameters: {error}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let page = run_control_mcp_sync(move || {
                    handle.list_checkpoint_branches(request.limit, request.cursor.as_deref())
                })?;
                make_tool_result(page)
            }
            ControlToolKind::CheckpointArchive => {
                let request: McpCheckpointArchiveRequest =
                    serde_json::from_value(Value::Object(arguments)).map_err(|error| {
                        McpError::new(McpErrorCode::InvalidParams, format!("invalid saved archive query: {error}"))
                    })?;
                let handle = self.handle.clone();
                let page = run_control_mcp_sync(move || {
                    let _permit = CHECKPOINT_CANVAS_SLOTS.try_acquire().map_err(|_| {
                        ControlError::ExperimentCapacity("saved-source reconstruction is busy; retry later".into())
                    })?;
                    checkpoint_archive_response(
                        &handle, &request.checkpoint_id, &request.session_id, request.cursor.as_deref(),
                    )
                })?;
                make_tool_result(page)
            }
            ControlToolKind::CheckpointArchiveBranchCreate => {
                let bytes = serde_json::to_vec(&arguments).map_err(|error| {
                    McpError::new(McpErrorCode::InvalidParams, format!("invalid archive study: {error}"))
                })?;
                if bytes.len() > MAX_CHECKPOINT_BRANCH_REQUEST_BYTES {
                    return Err(McpError::new(McpErrorCode::InvalidParams, "archive study request exceeds 16 KiB"));
                }
                let request: CheckpointArchiveBranchRequest = serde_json::from_slice(&bytes).map_err(|error| {
                    McpError::new(McpErrorCode::InvalidParams, format!("invalid archive study: {error}"))
                })?;
                let handle = self.handle.clone();
                let status = run_control_mcp_sync(move || checkpoint_archive_branch(&handle, request))?;
                make_tool_result(status)
            }
            ControlToolKind::CheckpointBranchCreate => {
                let request: CheckpointBranchRequest =
                    serde_json::from_value(Value::Object(arguments)).map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid checkpoint_branch_create parameters: {error}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let status =
                    run_control_mcp_sync(move || handle.create_checkpoint_branch(request))?;
                make_tool_result(status)
            }
            ControlToolKind::CheckpointBranchStatus | ControlToolKind::CheckpointBranchCancel => {
                let request: McpCheckpointBranchIdRequest =
                    serde_json::from_value(Value::Object(arguments)).map_err(|error| {
                        McpError::new(
                            McpErrorCode::InvalidParams,
                            format!("invalid checkpoint branch identity: {error}"),
                        )
                    })?;
                let handle = self.handle.clone();
                let cancel = matches!(self.kind, ControlToolKind::CheckpointBranchCancel);
                let status = run_control_mcp_sync(move || {
                    if cancel {
                        handle.cancel_checkpoint_branch(&request.branch_id)
                    } else {
                        handle.get_checkpoint_branch(&request.branch_id)
                    }
                })?;
                make_tool_result(status)
            }
            ControlToolKind::ArtifactList => {
                let limit = arguments
                    .get("limit")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize);
                let cursor = arguments
                    .get("cursor")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
                let handle = self.handle.clone();
                let res = run_control_mcp_sync(move || {
                    let cursor_ref = cursor.as_deref();
                    handle.list_artifacts(limit, cursor_ref)
                })?;
                make_tool_result(res)
            }
            ControlToolKind::ArtifactGet => {
                let artifact_id = arguments
                    .get("artifact_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        McpError::new(McpErrorCode::InvalidParams, "missing 'artifact_id' field")
                    })?
                    .to_string();
                let handle = self.handle.clone();
                let res = run_control_mcp_sync(move || handle.get_artifact(&artifact_id))?;
                make_tool_result(res)
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayReviewArgs {
    checkpoint_id: String,
    session_id: String,
    target_tick: String,
    #[serde(default)]
    present: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArtifactExportArgs {
    artifact_id: String,
    session_id: String,
    checksum_blake3: String,
    checksum_sha256: String,
    export_directory: String,
    request_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservatoryArgs {
    window: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreatureListArgs {
    limit: Option<usize>,
    #[serde(default)]
    offset: usize,
    revision: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "snake_case")]
enum CreatureView {
    #[default]
    State,
    Brain,
    Genome,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreatureInspectionArgs {
    uid: String,
    session_id: String,
    epoch: String,
    #[serde(default)]
    view: CreatureView,
    #[serde(default)]
    locus_offset: usize,
    #[serde(default)]
    delta_offset: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McpSelectionArgs {
    mode: SelectionModeDto,
    #[serde(default)]
    agent_ids: Vec<String>,
    idempotency_key: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreatureActionArgs {
    action: CreatureAction,
    idempotency_key: Option<String>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum CreatureAction {
    Spawn {
        herbivore_tendency: f32,
    },
    Crossover {
        parent_a: String,
        parent_b: String,
    },
    AdjustMutation {
        uid: String,
        delta_primary: f32,
        delta_secondary: f32,
    },
}

fn invalid_tool_args(message: &str) -> McpError {
    McpError::new(McpErrorCode::InvalidParams, message)
}

fn typed_tool_args<T: serde::de::DeserializeOwned>(value: Value) -> McpResult<T> {
    serde_json::from_value(value).map_err(|error| invalid_tool_args(&error.to_string()))
}

fn decimal_identity(value: &str) -> McpResult<scriptbots_core::AgentUid> {
    scriptbots_runtime::inspector::parse_agent_uid(value)
        .ok_or_else(|| invalid_tool_args("expected a canonical unsigned decimal identity string"))
}

fn validate_creature_key(key: Option<&str>) -> McpResult<()> {
    if key.is_some_and(|key| key.trim().is_empty() || key.len() > 128) {
        return Err(invalid_tool_args(
            "idempotency_key must contain 1–128 UTF-8 bytes",
        ));
    }
    Ok(())
}

impl ControlTool {
    fn lab_view_tool(&self, arguments: Value) -> McpResult<Vec<Content>> {
        let handle = self.handle.clone();
        match self.kind {
            ControlToolKind::ReplayCapabilities => {
                require_empty_tool_args(&arguments)?;
                let live = handle.read_snapshot().map_err(map_control_error)?;
                make_tool_result(json!({
                    "session_id": live.session_id.get().to_string(),
                    "observed_tick": live.world.tick.to_string(),
                    "max_verification_ticks": crate::control::MAX_EVENT_REVIEW_TICKS.to_string(),
                }))
            }
            ControlToolKind::ReplayReview => {
                let args: ReplayReviewArgs = typed_tool_args(arguments)?;
                let session = scriptbots_runtime::HostSessionId::new(
                    decimal_identity(&args.session_id)?.get(),
                );
                let target = decimal_identity(&args.target_tick)?.get();
                #[cfg(feature = "bevy_render")]
                let display = if args.present {
                    let view = handle
                        .native_view()
                        .map_err(map_control_error)?
                        .ok_or_else(|| {
                            McpError::new(
                                McpErrorCode::ToolExecutionError,
                                "start the Bevy window to present a replay",
                            )
                        })?;
                    let navigation = view.replay_navigation().ok_or_else(|| {
                        McpError::new(McpErrorCode::ToolExecutionError, "the native view is starting; retry after get_native_view reports available")
                    })?;
                    Some((view, navigation))
                } else {
                    None
                };
                #[cfg(not(feature = "bevy_render"))]
                if args.present {
                    return Err(McpError::new(
                        McpErrorCode::ToolExecutionError,
                        "this build has no Bevy window for replay presentation",
                    ));
                }
                let permit = CHECKPOINT_CANVAS_SLOTS.try_acquire().map_err(|_| {
                    McpError::new(
                        McpErrorCode::ToolExecutionError,
                        "a checkpoint is being reconstructed; retry when it completes",
                    )
                })?;
                let (checkpoint, review) = run_control_mcp_sync(move || {
                    let _permit = permit;
                    handle.replay_canvas_from_checkpoint_bounded(
                        session,
                        &args.checkpoint_id,
                        target,
                    )
                })?;
                if review.snapshot.session_id != session
                    || review.snapshot.world.tick != target
                    || review.checkpoint_id != checkpoint.checkpoint_id
                    || review.base_tick != checkpoint.tick
                {
                    return Err(map_control_error(ControlError::Conflict(
                        "reconstructed replay identity differs from the request".into(),
                    )));
                }
                use scriptbots_runtime::lab_workflows::LabReplayVerification;
                let verification = match &review.verification {
                    LabReplayVerification::SavedCut => json!({"kind":"saved_cut"}),
                    LabReplayVerification::CapturedInterval {
                        verified_through_tick,
                        captured_current_digest,
                    } => json!({
                        "kind":"captured_interval", "verified_through_tick":verified_through_tick.to_string(),
                        "captured_current_digest":captured_current_digest,
                    }),
                };
                #[cfg(feature = "bevy_render")]
                let request_id = display
                    .map(|(view, navigation)| {
                        use scriptbots_runtime::lab_workflows::{
                            LabReplayReview, LabReplaySummary,
                        };
                        view.submit_replay(
                            LabReplayReview {
                                summary: LabReplaySummary {
                                    session_id: session,
                                    checkpoint: crate::renderer::project_lab_checkpoint(
                                        checkpoint.clone(),
                                    ),
                                    target_tick: target,
                                    verification: review.verification,
                                },
                                snapshot: review.snapshot,
                            },
                            navigation,
                        )
                        .map_err(|reason| McpError::new(McpErrorCode::ToolExecutionError, reason))
                    })
                    .transpose()?;
                #[cfg(not(feature = "bevy_render"))]
                let request_id: Option<u64> = None;
                make_tool_result(json!({
                    "session_id":session.get().to_string(), "checkpoint":checkpoint,
                    "target_tick":target.to_string(), "verification":verification,
                    "presentation_request_id":request_id,
                }))
            }
            ControlToolKind::ArtifactExportDestination => {
                require_empty_tool_args(&arguments)?;
                make_tool_result(json!({
                    "session_id":handle.session_id().get().to_string(),
                    "export_directory":handle.lab_export_directory().map_err(map_control_error)?,
                }))
            }
            ControlToolKind::ArtifactExport => {
                let args: ArtifactExportArgs = typed_tool_args(arguments)?;
                if args.request_id.len() > 128
                    || !scriptbots_runtime::lab_workflows::artifact_export_request_identity_is_valid(
                        &args.request_id,
                    )
                {
                    return Err(invalid_tool_args(
                        "request_id must contain 1–128 ASCII letters, digits, hyphens or underscores",
                    ));
                }
                let session = scriptbots_runtime::HostSessionId::new(
                    decimal_identity(&args.session_id)?.get(),
                );
                let receipt = run_control_mcp_sync(move || {
                    let directory = handle.lab_export_directory()?;
                    if session != handle.session_id() || args.export_directory != directory {
                        return Err(ControlError::Conflict("owner or configured export directory changed; refresh artifact_export_destination".into()));
                    }
                    let observed = handle.get_artifact(&args.artifact_id)?;
                    if observed.checksum_blake3 != args.checksum_blake3
                        || observed.checksum_sha256 != args.checksum_sha256
                    {
                        return Err(ControlError::Conflict(
                            "artifact checksums changed; refresh artifact_get".into(),
                        ));
                    }
                    let artifact = crate::renderer::project_lab_artifact(observed);
                    handle.export_lab_artifact(&args.request_id, session, &artifact, directory)
                })?;
                make_tool_result(json!({
                    "request_id":receipt.request_id, "session_id":receipt.session_id.get().to_string(),
                    "artifact":receipt.artifact, "export_directory":receipt.export_directory,
                    "output_path":receipt.output_path, "manifest_path":receipt.manifest_path,
                }))
            }
            _ => Err(McpError::new(
                McpErrorCode::InternalError,
                "incorrect Lab tool dispatch",
            )),
        }
    }

    fn observatory_tool(&self, arguments: Value) -> McpResult<Vec<Content>> {
        let handle = self.handle.clone();
        match self.kind {
            ControlToolKind::GetNativeView => {
                require_empty_tool_args(&arguments)?;
                #[cfg(feature = "bevy_render")]
                if let Some(view) = handle.native_view().map_err(map_control_error)?
                    && let Some(state) = view.latest()
                {
                    return make_tool_result(json!({"available":true,"state":state}));
                }
                make_tool_result(json!({"available":false}))
            }
            ControlToolKind::SetNativeView => {
                #[cfg(feature = "bevy_render")]
                if let Some(view) = handle.native_view().map_err(map_control_error)? {
                    let update = typed_tool_args(arguments)?;
                    let request_id = view.submit(update).map_err(|reason| {
                        McpError::new(McpErrorCode::ToolExecutionError, reason)
                    })?;
                    return make_tool_result(json!({"request_id": request_id, "state":"admitted"}));
                }
                Err(McpError::new(
                    McpErrorCode::ToolExecutionError,
                    "start the Bevy window to use native view controls",
                ))
            }
            ControlToolKind::GetObservatory => {
                use scriptbots_runtime::observatory::{MAX_WINDOW, Observatory};
                let args: ObservatoryArgs = typed_tool_args(arguments)?;
                let window = args.window.unwrap_or(480);
                if !(1..=MAX_WINDOW).contains(&window) {
                    return Err(invalid_tool_args(
                        "window must be between 1 and 2048 completed ticks",
                    ));
                }
                let snapshot = handle.read_snapshot().map_err(map_control_error)?;
                make_tool_result(Observatory::read_with_events(
                    &snapshot,
                    window,
                    &handle.event_hub(),
                ))
            }
            ControlToolKind::ListCreatures => {
                let args: CreatureListArgs = typed_tool_args(arguments)?;
                let limit = args.limit.unwrap_or(32);
                if !(1..=100).contains(&limit) || (args.offset > 0 && args.revision.is_none()) {
                    return Err(invalid_tool_args(
                        "limit must be 1–100; an offset requires the previous page's revision",
                    ));
                }
                let snapshot = handle.read_snapshot().map_err(map_control_error)?;
                let revision = snapshot.revision.get();
                if let Some(expected) = args.revision.as_deref()
                    && decimal_identity(expected)?.get() != revision
                {
                    return Err(map_control_error(ControlError::Conflict(
                        "creature list revision changed; start again, or pause and page the new revision".into(),
                    )));
                }
                let agents = &snapshot.world.agents;
                let creatures: Vec<_> = agents
                    .iter()
                    .skip(args.offset)
                    .take(limit)
                    .map(|agent| {
                        json!({
                            "uid":agent.uid.get().to_string(), "agent_id":agent.id.to_string(),
                            "position":agent.position, "health":agent.health, "energy":agent.energy,
                            "age":agent.age, "generation":agent.generation.0,
                            "herbivore_tendency":agent.herbivore_tendency,
                        })
                    })
                    .collect();
                let next = args.offset.saturating_add(creatures.len());
                make_tool_result(json!({
                    "revision":revision.to_string(), "session_id":snapshot.session_id.get().to_string(),
                    "epoch":snapshot.world.epoch.to_string(), "tick":snapshot.world.tick,
                    "population":agents.len(), "creatures":creatures,
                    "next_offset":(next < agents.len()).then_some(next),
                }))
            }
            ControlToolKind::InspectCreature => {
                let args: CreatureInspectionArgs = typed_tool_args(arguments)?;
                let uid = decimal_identity(&args.uid)?;
                let session_id = decimal_identity(&args.session_id)?.get();
                let epoch = decimal_identity(&args.epoch)?.get();
                if !matches!(args.view, CreatureView::Genome)
                    && (args.locus_offset != 0 || args.delta_offset != 0)
                {
                    return Err(invalid_tool_args(
                        "genome pagination applies only to view=genome",
                    ));
                }
                match args.view {
                    CreatureView::State => {
                        let detail = run_control_mcp_sync(move || {
                            handle.inspect_agent(uid, session_id, epoch)
                        })?;
                        let detail = detail.ok_or_else(|| {
                            McpError::new(
                                McpErrorCode::ToolExecutionError,
                                "creature is no longer present; call list_creatures",
                            )
                        })?;
                        make_tool_result(detail)
                    }
                    CreatureView::Brain => make_tool_result(run_control_mcp_sync(move || {
                        handle.inspect_brain_activity(uid, session_id, epoch)
                    })?),
                    CreatureView::Genome => {
                        scriptbots_runtime::inspector::validate_genome_page_offsets(
                            args.locus_offset,
                            args.delta_offset,
                        )
                        .map_err(|_| {
                            invalid_tool_args(
                                "genome offsets must be valid canonical locus and difference pages",
                            )
                        })?;
                        make_tool_result(run_control_mcp_sync(move || {
                            handle.inspect_genome_page(
                                uid,
                                session_id,
                                epoch,
                                args.locus_offset,
                                args.delta_offset,
                            )
                        })?)
                    }
                }
            }
            ControlToolKind::GetSelection => {
                require_empty_tool_args(&arguments)?;
                let selected = handle.current_selection().map_err(map_control_error)?;
                make_tool_result(json!({
                    "revision":selected.revision.to_string(), "selected_count":selected.selected_count,
                    "selected_agent_ids":selected.selected_agent_ids.iter().map(u64::to_string).collect::<Vec<_>>(),
                    "last_applied_command":selected.last_applied_command,
                }))
            }
            ControlToolKind::UpdateSelection => {
                let args: McpSelectionArgs = typed_tool_args(arguments)?;
                validate_creature_key(args.idempotency_key.as_deref())?;
                let clears = matches!(args.mode, SelectionModeDto::Clear);
                if args.agent_ids.len() > 256 || clears != args.agent_ids.is_empty() {
                    return Err(invalid_tool_args(
                        "clear takes no agent_ids; replace and add require 1–256 raw agent_ids",
                    ));
                }
                let agent_ids = args
                    .agent_ids
                    .iter()
                    .map(|id| decimal_identity(id).map(scriptbots_core::AgentUid::get))
                    .collect::<McpResult<_>>()?;
                let update = SelectionUpdateRequestBody {
                    mode: args.mode,
                    agent_ids,
                    state: None,
                }
                .into();
                make_tool_result(run_control_mcp_sync(move || {
                    handle.update_selection(update, args.idempotency_key.as_deref())
                })?)
            }
            ControlToolKind::CreatureAction => {
                use scriptbots_core::ControlCommand;
                let args: CreatureActionArgs = typed_tool_args(arguments)?;
                validate_creature_key(args.idempotency_key.as_deref())?;
                let command = match args.action {
                    CreatureAction::Spawn { herbivore_tendency } => {
                        if !(0.0..=1.0).contains(&herbivore_tendency) {
                            return Err(invalid_tool_args(
                                "herbivore_tendency must be between 0 and 1",
                            ));
                        }
                        ControlCommand::SpawnAgent { herbivore_tendency }
                    }
                    CreatureAction::Crossover { parent_a, parent_b } => {
                        ControlCommand::SpawnCrossover {
                            parent_a: decimal_identity(&parent_a)?,
                            parent_b: decimal_identity(&parent_b)?,
                        }
                    }
                    CreatureAction::AdjustMutation {
                        uid,
                        delta_primary,
                        delta_secondary,
                    } => ControlCommand::AdjustAgentMutationRates {
                        agent_uid: decimal_identity(&uid)?,
                        delta_primary,
                        delta_secondary,
                    },
                };
                make_tool_result(run_control_mcp_sync(move || {
                    handle.submit_control_command_with_key(command, args.idempotency_key.as_deref())
                })?)
            }
            _ => Err(McpError::new(
                McpErrorCode::InternalError,
                "incorrect tool dispatch",
            )),
        }
    }
}

fn require_empty_tool_args(arguments: &Value) -> McpResult<()> {
    if !arguments.as_object().is_some_and(serde_json::Map::is_empty) {
        return Err(invalid_tool_args(
            "this tool accepts an empty argument object",
        ));
    }
    Ok(())
}

fn make_tool_result<T>(value: T) -> McpResult<Vec<Content>>
where
    T: Serialize,
{
    let pretty = serde_json::to_string_pretty(&value).map_err(|err| {
        McpError::new(
            McpErrorCode::InternalError,
            format!("failed to format result: {err}"),
        )
    })?;

    Ok(vec![Content::text(pretty)])
}

fn run_control_mcp_sync<T, F>(operation: F) -> Result<T, McpError>
where
    F: FnOnce() -> Result<T, ControlError> + Send,
    T: Send,
{
    std::thread::scope(|s| {
        std::thread::Builder::new()
            .name("scriptbots-mcp-control".to_owned())
            .stack_size(CONTROL_RUNTIME_THREAD_STACK_BYTES)
            .spawn_scoped(s, operation)
            .map_err(|error| {
                McpError::new(
                    McpErrorCode::InternalError,
                    format!("failed to spawn control operation thread: {error}"),
                )
            })?
            .join()
            .map_err(|panic| {
                McpError::new(
                    McpErrorCode::InternalError,
                    format!("control operation thread panicked: {panic:?}"),
                )
            })?
            .map_err(map_control_error)
    })
}

/// MCP twin of [`run_control`] with the original typed control-error mapping.
#[allow(dead_code)]
async fn run_control_mcp<T, F>(operation: F) -> Result<T, McpError>
where
    F: FnOnce() -> Result<T, ControlError> + Send + 'static,
    T: Send + 'static,
{
    let permit = CONTROL_WORK_SLOTS
        .try_admit(ControlWorkLane::Work)
        .map_err(|error| McpError::new(McpErrorCode::ToolExecutionError, error.message))?;
    let mut task = AbortOnDrop(tokio::task::spawn_blocking(move || {
        let _permit = permit;
        operation()
    }));
    (&mut task.0)
        .await
        .map_err(|join_error| {
            McpError::new(
                McpErrorCode::InternalError,
                format!("control operation task failed: {join_error}"),
            )
        })?
        .map_err(map_control_error)
}

fn map_control_error(err: ControlError) -> McpError {
    tracing::warn!(error = %err, "MCP control operation failed");
    match err {
        ControlError::ExperimentShuttingDown => McpError::new(
            McpErrorCode::ToolExecutionError,
            ControlError::ExperimentShuttingDown.to_string(),
        ),
        ControlError::ExperimentWorkerFailed(message) => {
            McpError::new(McpErrorCode::ToolExecutionError, message)
        }
        capacity @ (ControlError::ExperimentCapacity(_) | ControlError::StepBatchCapacity(_)) => {
            // Capacity is a retryable tool execution failure. FastMCP returns
            // its actionable text with isError=true, while InternalError would
            // become a masked protocol failure.
            McpError::new(McpErrorCode::ToolExecutionError, capacity.to_string())
        }
        busy @ ControlError::ExperimentComparisonBusy => {
            McpError::new(McpErrorCode::ToolExecutionError, busy.to_string())
        }
        ControlError::CheckpointCapacity(message)
        | ControlError::CheckpointRetentionUnavailable(message) => {
            McpError::new(McpErrorCode::InternalError, message)
        }
        ControlError::NotFound(msg) => McpError::new(McpErrorCode::InvalidParams, msg),
        ControlError::BadRequest(msg) => McpError::new(McpErrorCode::InvalidParams, msg),
        ControlError::PayloadTooLarge(msg) => McpError::new(McpErrorCode::InvalidParams, msg),
        // The request decoded and satisfied the tool schema, but conflicts with
        // retained application state (for example an admitted retry identity).
        // MCP reports this business-logic refusal as an actionable tool result;
        // malformed arguments still use the protocol error above.
        ControlError::Conflict(msg) => McpError::new(McpErrorCode::ToolExecutionError, msg),
        ControlError::UnknownPath(path) => McpError::new(
            McpErrorCode::InvalidParams,
            format!("unknown knob path: {path}"),
        ),
        ControlError::InvalidPatch(msg) => McpError::new(McpErrorCode::InvalidParams, msg),
        ControlError::Serialization(msg) => McpError::new(McpErrorCode::InternalError, msg),
        ControlError::Host(
            error @ scriptbots_runtime::HostAccessError::CommandIdCollision { .. },
        ) => McpError::new(McpErrorCode::InvalidParams, error.to_string()),
        ControlError::Host(error) => McpError::new(McpErrorCode::InternalError, error.to_string()),
        ControlError::Lock => {
            McpError::new(McpErrorCode::InternalError, "world state is unavailable")
        }
        ControlError::CommandQueueFull => McpError::new(
            McpErrorCode::InternalError,
            "command queue is full; retry shortly",
        ),
        ControlError::CommandQueueClosed => {
            McpError::new(McpErrorCode::InternalError, "command queue is closed")
        }
        ControlError::NarrativeSearch(err) => match err {
            crate::narrative_search::NarrativeSearchError::StorageUnavailable(msg) => {
                McpError::new(McpErrorCode::InternalError, msg)
            }
            crate::narrative_search::NarrativeSearchError::Storage(
                StorageError::RunSelectionRequired,
            ) => McpError::invalid_params("database contains multiple runs; supply run_id"),
            crate::narrative_search::NarrativeSearchError::Storage(StorageError::RunNotFound(
                run_id,
            )) => McpError::invalid_params(format!("run {run_id} does not exist")),
            crate::narrative_search::NarrativeSearchError::Storage(err) => {
                McpError::new(McpErrorCode::InternalError, err.to_string())
            }
            error @ crate::narrative_search::NarrativeSearchError::CatalogResponseTooLarge {
                ..
            } => McpError::new(McpErrorCode::ToolExecutionError, error.to_string()),
            crate::narrative_search::NarrativeSearchError::CatalogEncoding(message)
            | crate::narrative_search::NarrativeSearchError::InvalidIslandCatalogResponse(
                message,
            )
            | crate::narrative_search::NarrativeSearchError::InvalidPopulationResponse(message) => {
                McpError::new(McpErrorCode::InternalError, message)
            }
            other => McpError::new(McpErrorCode::InvalidParams, other.to_string()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::APPLICATION_STATE_ADMITTED;
    use scriptbots_core::{ScriptBotsConfig, WorldState};
    use serial_test::serial;
    use std::{
        collections::BTreeSet,
        ffi::OsString,
        io::{Read, Write},
        net::{TcpListener, TcpStream},
        path::Path,
        sync::atomic::{AtomicBool, Ordering},
    };

    #[test]
    fn narrative_database_errors_remain_masked() {
        let storage_error = StorageError::InvalidData {
            context: "runs.run_id",
            reason: "database metadata is corrupt".into(),
        };
        let error = map_control_error(
            crate::narrative_search::NarrativeSearchError::Storage(storage_error).into(),
        );
        assert_eq!(error.code, McpErrorCode::InternalError);
        assert_eq!(error.masked(true).message, "Internal server error");
    }

    /// Reject statement-style receipt discards in production transport code.
    ///
    /// This is a GUARD over a shape, not a fix for one site. The same defect
    /// had appeared independently on three surfaces and each one looked like a
    /// local oversight until they were counted together: four REST endpoints
    /// answering a hardcoded `success: true`, four MCP tools echoing the
    /// caller's own arguments back as the result, and a CLI printing
    /// "✔ Simulation paused" off an HTTP 2xx. Meanwhile both MCP and the CLI
    /// shipped a command-status lookup for ids that no command ever returned
    /// (bd-2z0.4.9).
    ///
    /// This line-oriented guard covers calls beginning with either dispatcher;
    /// it does not parse arbitrary Rust expressions or establish application.
    /// A control call whose line both starts
    /// the statement and ends it with `;` bound nothing — the receipt went
    /// nowhere. Bound calls continue onto an expression, so they do not match.
    #[test]
    fn no_control_command_discards_its_receipt() {
        let (source, _) = include_str!("servers.rs")
            .split_once("\n#[cfg(test)]\nmod tests {")
            .expect("production source must end before this test module");
        // Assembled at runtime: a source-scanning test that spells out its own
        // needle matches itself and passes forever.
        let openers = [
            format!("run_control({}::Command, move || ", "ControlWorkLane"),
            format!("run_control({}::Work, move || ", "ControlWorkLane"),
            format!("run_control_mcp_sync(move || {}.", "handle"),
        ];
        let bound_openers: Vec<String> = openers
            .iter()
            .map(|opener| format!("let status = {opener}"))
            .collect();
        let receipt_forms = |candidate: &str| {
            let lines: Vec<&str> = candidate.lines().map(str::trim).collect();
            let bound_continuation = |index: usize, line: &str| {
                index > 0
                    && lines[index - 1] == "let status ="
                    && openers.iter().any(|opener| line.starts_with(opener))
            };
            let bound = lines.iter().enumerate().any(|(index, line)| {
                bound_openers.iter().any(|opener| line.starts_with(opener))
                    || bound_continuation(index, line)
            });
            let discarded = lines.iter().enumerate().any(|(index, line)| {
                openers.iter().any(|opener| line.starts_with(opener))
                    && line.ends_with(';')
                    && !bound_continuation(index, line)
            });
            (bound, discarded)
        };

        assert_eq!(
            receipt_forms(source),
            (true, false),
            "production must contain bound receipts and no statement-style discard"
        );

        // Deleting every observed binding must invalidate the positive control.
        // The test module is excluded, so its own assertions cannot keep it green.
        let source_lines: Vec<&str> = source.lines().collect();
        let deleted = source_lines
            .iter()
            .enumerate()
            .filter(|(index, line)| {
                let line = line.trim();
                let next_is_call = source_lines.get(*index + 1).is_some_and(|next| {
                    openers.iter().any(|opener| next.trim().starts_with(opener))
                });
                let follows_binding =
                    *index > 0 && source_lines[*index - 1].trim() == "let status =";
                !bound_openers.iter().any(|opener| line.starts_with(opener))
                    && !(line == "let status =" && next_is_call)
                    && !(follows_binding && openers.iter().any(|opener| line.starts_with(opener)))
            })
            .map(|(_, line)| *line)
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(receipt_forms(&deleted), (false, false));

        for opener in &openers {
            let wrapped = format!("let status =\n    {opener}pause(None))?;");
            assert_eq!(receipt_forms(&wrapped), (true, false));
            let discarded = format!("{opener}pause(None))?;");
            assert_eq!(receipt_forms(&discarded), (false, true));
        }

        // A genuine discard must fail even when valid production bindings remain.
        for opener in &openers {
            let discarded = format!("{source}\n{opener}pause(None));");
            assert_eq!(receipt_forms(&discarded), (true, true));
            let split_binding = format!("let status =\n    {opener}pause(None))?;");
            assert_eq!(receipt_forms(&split_binding), (true, false));
            let split_discard = format!("let status = unrelated();\n{opener}pause(None))?;");
            assert_eq!(receipt_forms(&split_discard), (false, true));
        }
        assert_eq!(
            receipt_forms(""),
            (false, false),
            "empty production cannot satisfy the guard"
        );
    }

    /// Both transports must read a key, and both must treat blank as absent.
    ///
    /// The header and the MCP argument are separate extractors, so nothing but
    /// a test stops them drifting apart — and a key wired on one transport but
    /// not another is the which-control-did-you-use inconsistency this work
    /// keeps removing (bd-k7nq).
    #[test]
    fn every_transport_reads_an_idempotency_key_the_same_way() {
        let mut headers = HeaderMap::new();
        assert_eq!(idempotency_key(&headers), None, "no header is no key");

        headers.insert("Idempotency-Key", "  ".parse().expect("blank header"));
        assert_eq!(
            idempotency_key(&headers),
            None,
            "a blank key must be absent, not an empty-string key that every unkeyed retry \
             would collide on"
        );

        headers.insert("Idempotency-Key", " abc-123 ".parse().expect("header"));
        assert_eq!(
            idempotency_key(&headers).as_deref(),
            Some("abc-123"),
            "surrounding whitespace must be trimmed, or the same key sent twice would not match"
        );

        let mut args = serde_json::Map::new();
        assert_eq!(mcp_idempotency_key(&args), None);
        args.insert("idempotency_key".into(), Value::from("   "));
        assert_eq!(
            mcp_idempotency_key(&args),
            None,
            "MCP must apply the same blank-is-absent rule as HTTP"
        );
        args.insert("idempotency_key".into(), Value::from(" abc-123 "));
        assert_eq!(
            mcp_idempotency_key(&args).as_deref(),
            Some("abc-123"),
            "MCP and HTTP must derive the SAME key from the same client intent"
        );

        // Non-string values are absent, not coerced: a numeric key silently
        // stringified would collide across clients that never agreed on a type.
        args.insert("idempotency_key".into(), Value::from(7));
        assert_eq!(mcp_idempotency_key(&args), None);
    }

    fn handle() -> (ControlHandle, crate::control::tests::TestHost) {
        let host = test_host();
        (host.handle(), host)
    }

    fn test_host() -> crate::control::tests::TestHost {
        crate::control::tests::TestHost::spawn(
            WorldState::new(ScriptBotsConfig {
                rng_seed: Some(42),
                ..ScriptBotsConfig::default()
            })
            .expect("world"),
        )
    }

    fn unused_loopback_address() -> SocketAddr {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("reserve test port");
        let address = listener.local_addr().expect("reserved test address");
        drop(listener);
        address
    }

    fn two_unused_loopback_addresses() -> (SocketAddr, SocketAddr) {
        let first = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("reserve first test port");
        let second = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("reserve second test port");
        let addresses = (
            first.local_addr().expect("first test address"),
            second.local_addr().expect("second test address"),
        );
        drop((first, second));
        addresses
    }

    fn http_get(address: SocketAddr, path: &str) -> String {
        let mut stream = TcpStream::connect(address).expect("connect HTTP test client");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("set HTTP test timeout");
        write!(
            stream,
            "GET {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n\r\n"
        )
        .expect("write HTTP test request");
        let mut response = String::new();
        stream
            .read_to_string(&mut response)
            .expect("read HTTP test response");
        response
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one real HTTP experiment distinguishes admission, queue application, effect, retry and source refusal"
    )]
    fn browser_intervention_http_retains_identity_and_observes_later_ecological_effect() {
        let host = crate::control::tests::TestHost::spawn(
            WorldState::new(ScriptBotsConfig {
                world_width: 80,
                world_height: 80,
                food_cell_size: 40,
                closed: true,
                population_minimum: 0,
                population_spawn_interval: 0,
                persistence_interval: 0,
                rng_seed: Some(17),
                ..ScriptBotsConfig::default()
            })
            .unwrap(),
        );
        let source = host.handle().read_snapshot().unwrap();
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_enabled: true,
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            allowed_origins: vec!["https://lab.example".to_owned()],
            ..ControlServerConfig::default()
        })
        .unwrap();
        let address = reservation.rest_address().unwrap();
        let (runtime, _) = reservation.launch(host.port.clone(), false).unwrap();
        let post = |body: &Value, origin: &str| {
            let body = serde_json::to_string(body).unwrap();
            let mut stream = TcpStream::connect(address).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            write!(stream, "POST /api/control/browser-intervention HTTP/1.1\r\nHost: {address}\r\nOrigin: {origin}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            response
        };
        let decode = |response: &str| -> Value {
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
        };
        let request = serde_json::json!({
            "requestId": "web-intervention-http-regression",
            "sessionId": source.session_id.get().to_string(),
            "epoch": source.world.epoch.to_string(),
            "expectedControlRevision": source.revisions.control.get().to_string(),
            "intervention": {"kind": "drought", "region": {"shape": "all"}, "ticks": 5, "growth_scale": 0.0}
        });
        let before = host.port.scientific_digest_v1().unwrap();
        assert!(post(&request, "https://unlisted.example").starts_with("HTTP/1.1 403"));
        let mut wrong_source = request.clone();
        wrong_source["sessionId"] = Value::from("0");
        assert!(post(&wrong_source, "https://lab.example").starts_with("HTTP/1.1 409"));
        let mut oversized = request.clone();
        oversized["requestId"] = Value::from("x".repeat(4097));
        assert!(post(&oversized, "https://lab.example").starts_with("HTTP/1.1 413"));
        assert_eq!(host.port.scientific_digest_v1().unwrap(), before);
        assert_eq!(
            host.handle().read_snapshot().unwrap().revisions,
            source.revisions
        );

        let admitted = post(&request, "https://lab.example");
        assert!(admitted.starts_with("HTTP/1.1 200"), "{admitted}");
        let admitted = decode(&admitted);
        let command_id = admitted["commandId"].as_str().unwrap();
        let queued = host.wait_finished(command_id);
        assert_eq!(queued.application_state, "applied");
        assert_eq!(queued.journal_state, "committed_volatile");
        let status_path = format!(
            "/api/control/browser-intervention/{command_id}?session_id={}",
            source.session_id.get()
        );
        let observed = decode(&http_get(address, &status_path));
        assert_eq!(observed["applicationState"], "applied");
        assert_eq!(observed["applicationBoundary"]["tick"], "0");
        assert_eq!(observed["journalState"], "committed_volatile");
        let history_path = format!(
            "/api/interventions/browser?session_id={}&epoch=0&after_seq=0&limit=32",
            source.session_id.get()
        );
        let before_step = decode(&http_get(address, &history_path));
        assert!(before_step["records"].as_array().unwrap().is_empty());

        host.wait_applied(&host.handle().step().unwrap());
        let after_step = decode(&http_get(address, &history_path));
        assert_eq!(after_step["records"].as_array().unwrap().len(), 1);
        assert_eq!(after_step["records"][0]["kind"], "drought");
        assert_eq!(after_step["records"][0]["tick"], "1");
        assert_eq!(after_step["records"][0]["cellsAffected"], "4");
        let retry = decode(&post(&request, "https://lab.example"));
        assert_eq!(retry["commandId"], admitted["commandId"]);
        assert_eq!(retry["admissionSequence"], admitted["admissionSequence"]);
        assert_eq!(
            retry["applicationBoundary"],
            observed["applicationBoundary"]
        );
        let mut conflict = request;
        conflict["intervention"]["ticks"] = Value::from(7);
        assert!(post(&conflict, "https://lab.example").starts_with("HTTP/1.1 409"));
        assert_eq!(host.handle().read_snapshot().unwrap().world.tick, 1);
        assert_eq!(
            host.handle()
                .read_snapshot()
                .unwrap()
                .applied_interventions
                .len(),
            1
        );
        let unknown = http_get(
            address,
            &format!(
                "/api/control/browser-intervention/00000000000000000000000000000000?session_id={}",
                source.session_id.get()
            ),
        );
        assert!(unknown.starts_with("HTTP/1.1 404"), "{unknown}");
        assert!(unknown.contains("admission remains unknown"));
        runtime.shutdown().unwrap();
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one HTTP owner observation covers source binding, CORS refusals and unchanged science"
    )]
    fn creature_inspection_http_reads_owner_and_enforces_source_and_origin() {
        let mut world = WorldState::new(ScriptBotsConfig {
            rng_seed: Some(91),
            persistence_interval: 0,
            world_width: 200,
            world_height: 200,
            food_cell_size: 20,
            population_minimum: 0,
            population_spawn_interval: 0,
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        let id = world
            .try_spawn_agent(scriptbots_core::AgentData::default())
            .unwrap();
        let uid = world.agent_uid(id).unwrap();
        let host = crate::control::tests::TestHost::spawn(world);
        let before = host.port.scientific_digest_v1().unwrap();
        let source = host.handle().read_snapshot().unwrap();
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_enabled: true,
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            allowed_origins: vec!["https://lab.example".to_owned()],
            ..ControlServerConfig::default()
        })
        .unwrap();
        let address = reservation.rest_address().unwrap();
        let (runtime, _) = reservation.launch(host.port.clone(), false).unwrap();
        let request = |endpoint: &str, query: &str, origin: &str| {
            let mut stream = TcpStream::connect(address).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            write!(stream, "GET /api/agents/{endpoint}?{query} HTTP/1.1\r\nHost: {address}\r\nOrigin: {origin}\r\nConnection: close\r\n\r\n").unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            response
        };
        let query = format!(
            "uid={uid}&session_id={}&epoch={}",
            source.session_id.get(),
            source.world.epoch
        );
        let response = request("inspect", &query, "https://lab.example");
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(
            response
                .to_ascii_lowercase()
                .contains("access-control-allow-origin: https://lab.example")
        );
        let (_, body) = response.split_once("\r\n\r\n").unwrap();
        let detail: Value = serde_json::from_str(body).unwrap();
        assert_eq!(detail["schema"], "scriptbots.agent-inspection.v1");
        assert_eq!(detail["uid"], uid.to_string());
        assert_eq!(
            detail["source"]["sessionId"],
            source.session_id.get().to_string()
        );
        assert_eq!(detail["source"]["epoch"], source.world.epoch.to_string());
        assert_eq!(detail["source"]["tick"], source.world.tick.to_string());
        assert_eq!(
            detail["sensors"].as_array().unwrap().len(),
            scriptbots_core::INPUT_SIZE
        );
        assert_eq!(detail["outputs"][6]["name"], "boost");
        assert!(!detail.as_object().unwrap().contains_key("foodDelta"));
        for (query, code) in [
            (format!("uid={uid}&session_id=0&epoch=0"), "409"),
            (
                format!("uid={uid}&session_id={}&epoch=1", source.session_id.get()),
                "409",
            ),
            (
                format!(
                    "uid={}&session_id={}&epoch=1",
                    u64::MAX,
                    source.session_id.get()
                ),
                "409",
            ),
            (
                format!(
                    "uid={}&session_id={}&epoch=0",
                    u64::MAX,
                    source.session_id.get()
                ),
                "404",
            ),
            (
                format!("uid=01&session_id={}&epoch=0", source.session_id.get()),
                "400",
            ),
        ] {
            let refusal = request("inspect", &query, "https://lab.example");
            assert!(
                refusal.starts_with(&format!("HTTP/1.1 {code}")),
                "{refusal}"
            );
            assert!(
                refusal
                    .to_ascii_lowercase()
                    .contains("access-control-allow-origin: https://lab.example")
            );
        }
        let forbidden = request("inspect", &query, "https://unlisted.example");
        assert!(forbidden.starts_with("HTTP/1.1 403"), "{forbidden}");
        let activity = request("brain", &query, "https://lab.example");
        assert!(activity.starts_with("HTTP/1.1 200"), "{activity}");
        let activity: Value =
            serde_json::from_str(activity.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(activity["schema"], "scriptbots.brain-activity.v1");
        assert_eq!(activity["status"], "unavailable");
        assert_eq!(activity["reason"], "unbound_brain");
        assert_eq!(activity["source"], detail["source"]);
        for (query, code) in [
            (
                format!(
                    "uid={}&session_id={}&epoch=1",
                    u64::MAX,
                    source.session_id.get()
                ),
                "409",
            ),
            (
                format!("uid=01&session_id={}&epoch=0", source.session_id.get()),
                "400",
            ),
            (
                format!(
                    "uid={}&session_id={}&epoch=0",
                    u64::MAX,
                    source.session_id.get()
                ),
                "200",
            ),
        ] {
            let reply = request("brain", &query, "https://lab.example");
            assert!(reply.starts_with(&format!("HTTP/1.1 {code}")), "{reply}");
            assert!(
                reply
                    .to_ascii_lowercase()
                    .contains("access-control-allow-origin: https://lab.example")
            );
            if code == "200" {
                let absent: Value =
                    serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1).unwrap();
                assert_eq!(absent["reason"], "missing_agent");
                assert_eq!(absent["uid"], u64::MAX.to_string());
            }
        }
        assert!(request("brain", &query, "https://unlisted.example").starts_with("HTTP/1.1 403"));
        assert_eq!(host.port.scientific_digest_v1().unwrap(), before);
        assert_eq!(
            host.handle().read_snapshot().unwrap().revision,
            source.revision
        );
        runtime.shutdown().unwrap();
    }

    fn http_post_json(address: SocketAddr, path: &str, body: &Value) -> String {
        let body = serde_json::to_string(body).expect("serialize HTTP test body");
        let mut stream = TcpStream::connect(address).expect("connect HTTP test client");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("set HTTP test timeout");
        write!(
            stream,
            "POST {path} HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .expect("write HTTP test request");
        let mut response = String::new();
        stream
            .read_to_string(&mut response)
            .expect("read HTTP test response");
        response
    }

    const CONTROL_ENVIRONMENT_VARIABLES: &[&str] = &[
        "SCRIPTBOTS_EXPERIMENT_RUN_SLOTS",
        "SCRIPTBOTS_CONTROL_REST_ADDR",
        "SCRIPTBOTS_CONTROL_SWAGGER_PATH",
        "SCRIPTBOTS_CONTROL_REST_ENABLED",
        "SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR",
        "SCRIPTBOTS_CONTROL_MCP",
        "SCRIPTBOTS_CONTROL_ALLOWED_AUTHORITIES",
        "SCRIPTBOTS_CONTROL_ALLOWED_ORIGINS",
    ];

    struct ControlEnvironmentGuard(Vec<(&'static str, Option<OsString>)>);

    impl ControlEnvironmentGuard {
        fn cleared() -> Self {
            let saved = CONTROL_ENVIRONMENT_VARIABLES
                .iter()
                .copied()
                .map(|name| (name, env::var_os(name)))
                .collect();
            for &name in CONTROL_ENVIRONMENT_VARIABLES {
                // SAFETY: serial tests isolate these process-global environment changes.
                unsafe { env::remove_var(name) };
            }
            Self(saved)
        }
    }

    impl Drop for ControlEnvironmentGuard {
        fn drop(&mut self) {
            for (name, value) in &self.0 {
                // SAFETY: serial tests isolate these process-global environment changes.
                unsafe {
                    if let Some(value) = value {
                        env::set_var(name, value);
                    } else {
                        env::remove_var(name);
                    }
                }
            }
        }
    }

    #[test]
    fn http_policy_checks_ipv4_ipv6_origins_and_request_target_consistency() {
        let config = ControlServerConfig {
            allowed_authorities: vec!["lab.example:8080".to_owned()],
            allowed_origins: vec!["https://lab.example".to_owned()],
            ..ControlServerConfig::default()
        };
        config
            .validate_environment()
            .expect("declared targeting policy");
        let uri: Uri = "/api/control/step"
            .parse()
            .expect("relative request target");
        for (address, host, own_origin) in [
            (
                "127.0.0.1:40123",
                "127.0.0.1:40123",
                "http://127.0.0.1:40123",
            ),
            (
                "[::1]:40123",
                "[0:0:0:0:0:0:0:1]:40123",
                "http://[::1]:40123",
            ),
        ] {
            let policy = ControlHttpPolicy::for_listener(&config, address.parse().expect("socket"));
            let mut headers = HeaderMap::new();
            headers.insert("host", host.parse().expect("Host"));
            policy
                .check(&headers, &uri, Version::HTTP_11)
                .expect("CLI without Origin");
            for origin in [own_origin, "https://lab.example"] {
                headers.insert("origin", origin.parse().expect("Origin")); // ubs:ignore -- test request, not response
                policy
                    .check(&headers, &uri, Version::HTTP_11)
                    .expect("allowed browser");
            }
            for origin in [
                "null",
                "https://foreign.example",
                "https://lab.example/path",
                "https://user@lab.example",
                "http://localhost:1",
                "https://lab.example https://other.example",
            ] {
                headers.insert("origin", origin.parse().expect("negative Origin")); // ubs:ignore -- test request, not response
                assert!(
                    policy.check(&headers, &uri, Version::HTTP_11).is_err(),
                    "{origin}"
                );
            }
            headers.remove("origin");
            headers.append("host", host.parse().expect("duplicate Host"));
            assert!(policy.check(&headers, &uri, Version::HTTP_11).is_err());
            headers.remove("host");
            headers.insert("host", host.parse().expect("Host"));
            headers.append("origin", own_origin.parse().expect("first Origin"));
            headers.append(
                "origin",
                "https://lab.example".parse().expect("second Origin"),
            );
            assert!(policy.check(&headers, &uri, Version::HTTP_11).is_err());
            headers.remove("origin");
            let foreign: Uri = "http://foreign.example/api/control/step"
                .parse()
                .expect("absolute URI");
            assert!(policy.check(&headers, &foreign, Version::HTTP_11).is_err());
            for header in [
                "forwarded",
                "x-forwarded-host",
                "x-forwarded-proto",
                "x-forwarded-for",
            ] {
                headers.insert(header, "untrusted".parse().expect("proxy header"));
                assert!(policy.check(&headers, &uri, Version::HTTP_11).is_err());
                headers.remove(header);
            }
            headers.insert("upgrade", "websocket".parse().expect("upgrade header"));
            headers.insert(
                "origin",
                "https://foreign.example"
                    .parse()
                    .expect("foreign upgrade Origin"),
            );
            assert!(policy.check(&headers, &uri, Version::HTTP_11).is_err());
        }
        let policy =
            ControlHttpPolicy::for_listener(&config, "127.0.0.1:40123".parse().expect("socket"));
        let headers = HeaderMap::new();
        let h2_uri: Uri = "http://127.0.0.1:40123/api/status"
            .parse()
            .expect("HTTP/2 target");
        policy
            .check(&headers, &h2_uri, Version::HTTP_2)
            .expect("HTTP/2 authority without Host");
        assert!(policy.check(&headers, &uri, Version::HTTP_11).is_err());
    }

    #[tokio::test]
    #[serial(checkpoint_canvas)]
    #[allow(
        clippy::too_many_lines,
        reason = "one real saved world crosses the HTTP response codec and corruption refusal"
    )]
    async fn checkpoint_canvas_endpoint_preserves_saved_science_and_live_owner() {
        let directory = tempfile::tempdir().unwrap();
        let mut world = WorldState::new(ScriptBotsConfig {
            rng_seed: Some(42),
            world_width: 80,
            world_height: 80,
            food_cell_size: 10,
            population_minimum: 0,
            population_spawn_interval: 0,
            persistence_interval: 0,
            closed: true,
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        let brains = crate::install_brains(&mut world, crate::BrainPreset::Mlp).unwrap();
        for _ in 0..2 {
            let id = world
                .try_spawn_agent(scriptbots_core::AgentData::default())
                .unwrap();
            assert!(world.bind_agent_brain(id, brains.population()[0]).unwrap());
        }
        let host = crate::control::tests::TestHost::spawn(world);
        let root = directory.path().join("artifacts");
        let handle = host.handle().with_artifacts_dir(root.clone()).unwrap();
        host.wait_applied(&handle.step().unwrap());
        let saved_publication = host.port.snapshot_hub().latest();
        let saved = handle
            .create_checkpoint(CheckpointCreateRequest {
                description: Some("saved canvas transport source".into()),
                idempotency_key: Some("canvas-source".into()),
            })
            .unwrap();
        let (artifact, _) = handle.read_artifact_bytes(&saved.checkpoint_id).unwrap();
        host.wait_applied(&handle.step().unwrap());
        let live = host.port.snapshot_hub().latest();
        let live_digest = host.port.scientific_digest_v1().unwrap();
        assert_ne!(saved.tick, live.world.tick);
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let query = || {
            axum::extract::Query(CheckpointCanvasQuery {
                session_id: handle.session_id().get().to_string(),
            })
        };
        let response = get_v1_checkpoint_canvas(
            State(state.clone()),
            axum::extract::Path(saved.checkpoint_id.clone()),
            query(),
        )
        .await
        .expect("real saved source projects through the endpoint");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[axum::http::header::CACHE_CONTROL],
            "no-store"
        );
        let body = axum::body::to_bytes(response.into_body(), MAX_CHECKPOINT_CANVAS_RESPONSE_BYTES)
            .await
            .unwrap();
        let response: CheckpointCanvasResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(response.schema, CHECKPOINT_CANVAS_SCHEMA);
        assert_eq!(
            response.source_session_id,
            handle.session_id().get().to_string()
        );
        assert_eq!(response.checkpoint, saved);
        let binary = base64::engine::general_purpose::STANDARD
            .decode(&response.frame_base64)
            .unwrap();
        let frame = scriptbots_runtime::remote::decode_remote_frame(&binary).unwrap();
        assert_eq!(
            frame.identity.session_id,
            u128::from(handle.session_id().get())
        );
        assert_eq!(frame.identity.tick, saved.tick);
        assert!(frame.playback.paused);
        assert_eq!(frame.coalesced_publications, 0);
        let expected_environment =
            scriptbots_runtime::remote::RemoteEnvironmentSnapshot::capture(&saved_publication)
                .unwrap();
        let environment = frame.environment.as_deref().expect("saved environment");
        assert_eq!(environment.width, expected_environment.width);
        assert_eq!(environment.height, expected_environment.height);
        assert_eq!(environment.source_width, expected_environment.source_width);
        assert_eq!(
            environment.source_height,
            expected_environment.source_height
        );
        assert_eq!(environment.cell_size, expected_environment.cell_size);
        assert_eq!(
            environment.food_max.to_bits(),
            expected_environment.food_max.to_bits()
        );
        assert_eq!(
            environment.hydrology_enabled,
            expected_environment.hydrology_enabled
        );
        assert_eq!(environment.cells, expected_environment.cells);
        // Layer revisions belong to the fresh presentation owner; they cannot
        // be presented as the saved live host's publication history.
        assert_eq!(environment.terrain_revision, 1);
        assert_eq!(environment.food_revision, 1);
        assert_eq!(
            environment.hydrology_revision,
            u64::from(environment.hydrology_enabled)
        );
        let scriptbots_runtime::remote::RemoteFramePayload::Canvas(canvas) = frame.payload else {
            panic!("saved-world endpoint must return a canvas");
        };
        assert_eq!(canvas.agents.len(), saved.agent_count);
        // A science checkpoint does not retain arena slots or the preceding
        // tick's mortality counter. Every other dynamic field must survive.
        let logical = |mut value: Value| {
            for agent in value["agents"].as_array_mut().unwrap() {
                agent.as_object_mut().unwrap().remove("id").unwrap();
            }
            value["summary"]
                .as_object_mut()
                .unwrap()
                .remove("deaths")
                .unwrap();
            value
        };
        assert_eq!(
            logical(serde_json::to_value(&canvas).unwrap()),
            logical(serde_json::to_value(&saved_publication.world).unwrap())
        );
        assert_eq!(host.port.scientific_digest_v1().unwrap(), live_digest);
        assert!(Arc::ptr_eq(&host.port.snapshot_hub().latest(), &live));

        std::fs::OpenOptions::new()
            .append(true)
            .open(root.join(&artifact.relative_path))
            .unwrap()
            .write_all(&[0xff])
            .unwrap();
        let refusal = get_v1_checkpoint_canvas(
            State(state),
            axum::extract::Path(saved.checkpoint_id),
            query(),
        )
        .await
        .unwrap_err();
        assert_eq!(refusal.status, StatusCode::BAD_REQUEST);
        assert_eq!(host.port.scientific_digest_v1().unwrap(), live_digest);
        assert!(Arc::ptr_eq(&host.port.snapshot_hub().latest(), &live));
    }

    #[tokio::test]
    #[serial(checkpoint_canvas)]
    async fn checkpoint_canvas_refuses_foreign_sources_and_busy_work_before_artifact_reads() {
        let host = test_host();
        let handle = host.handle();
        let before = host.port.scientific_digest_v1().unwrap();
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let permit = CHECKPOINT_CANVAS_SLOTS.acquire().await.unwrap();
        for (session, status) in [
            ("01".to_owned(), StatusCode::BAD_REQUEST),
            (
                handle.session_id().get().wrapping_add(1).to_string(),
                StatusCode::CONFLICT,
            ),
            (
                handle.session_id().get().to_string(),
                StatusCode::SERVICE_UNAVAILABLE,
            ),
        ] {
            let refusal = get_v1_checkpoint_canvas(
                State(state.clone()),
                axum::extract::Path("missing-checkpoint".into()),
                axum::extract::Query(CheckpointCanvasQuery {
                    session_id: session,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(refusal.status, status);
        }
        drop(permit);
        let missing = get_v1_checkpoint_canvas(
            State(state),
            axum::extract::Path("missing-checkpoint".into()),
            axum::extract::Query(CheckpointCanvasQuery {
                session_id: handle.session_id().get().to_string(),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(missing.status, StatusCode::NOT_FOUND);
        assert_eq!(host.port.scientific_digest_v1().unwrap(), before);
        assert_eq!(handle.list_checkpoints(None, None).unwrap().total, 0);
        assert_eq!(
            CheckpointCanvasQuery {
                session_id: u64::MAX.to_string(),
            }
            .session()
            .unwrap()
            .get(),
            u64::MAX
        );
    }

    #[tokio::test]
    #[serial(checkpoint_canvas)]
    #[allow(
        clippy::too_many_lines,
        reason = "real selected-source replay crosses HTTP, binary decoding and independent live-state oracles"
    )]
    async fn checkpoint_replay_http_preserves_selected_source_target_and_live_owner() {
        let directory = tempfile::tempdir().unwrap();
        let mut world = WorldState::new(ScriptBotsConfig {
            rng_seed: Some(42),
            world_width: 80,
            world_height: 80,
            food_cell_size: 10,
            population_minimum: 0,
            population_spawn_interval: 0,
            persistence_interval: 0,
            closed: true,
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        let brains = crate::install_brains(&mut world, crate::BrainPreset::Mlp).unwrap();
        for _ in 0..2 {
            let id = world
                .try_spawn_agent(scriptbots_core::AgentData::default())
                .unwrap();
            assert!(world.bind_agent_brain(id, brains.population()[0]).unwrap());
        }
        let host = crate::control::tests::TestHost::spawn(world);
        let handle = host
            .handle()
            .with_artifacts_dir(directory.path().join("artifacts"))
            .unwrap();
        host.wait_applied(&handle.step().unwrap());
        let saved = handle
            .create_checkpoint(CheckpointCreateRequest {
                description: Some("explicit older replay source".into()),
                idempotency_key: Some("replay-source".into()),
            })
            .unwrap();
        host.wait_applied(&handle.step().unwrap());
        let newer = handle
            .create_checkpoint(CheckpointCreateRequest {
                description: None,
                idempotency_key: Some("newer-replay-source".into()),
            })
            .unwrap();
        host.wait_applied(&handle.step().unwrap());
        let target = host.port.snapshot_hub().latest();
        host.wait_applied(&handle.step().unwrap());
        let live = host.port.snapshot_hub().latest();
        let live_digest = host.port.scientific_digest_v1().unwrap();
        assert!(saved.tick < newer.tick && newer.tick < target.world.tick);
        assert!(target.world.tick < live.world.tick);
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let query = |tick: u64| {
            axum::extract::Query(CheckpointReplayQuery {
                session_id: handle.session_id().get().to_string(),
                target_tick: tick.to_string(),
            })
        };
        for (tick, expected) in [(saved.tick, &saved), (target.world.tick, &newer)] {
            let Json(source) = get_v1_replay_source(State(state.clone()), query(tick))
                .await
                .expect("resolve the nearest owner-acknowledged cut");
            assert_eq!(&source, expected);
        }
        let missing = get_v1_replay_source(State(state.clone()), query(saved.tick - 1))
            .await
            .unwrap_err();
        assert_eq!(missing.status, StatusCode::NOT_FOUND);
        let response = get_v1_checkpoint_replay(
            State(state.clone()),
            axum::extract::Path(saved.checkpoint_id.clone()),
            query(target.world.tick),
        )
        .await
        .expect("selected older source replays the complete verified interval");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[axum::http::header::CACHE_CONTROL],
            "no-store"
        );
        let body = axum::body::to_bytes(response.into_body(), MAX_CHECKPOINT_CANVAS_RESPONSE_BYTES)
            .await
            .unwrap();
        let response: CheckpointReplayResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(response.schema, CHECKPOINT_REPLAY_SCHEMA);
        assert_eq!(response.checkpoint, saved);
        assert_eq!(response.target_tick, target.world.tick.to_string());
        assert_eq!(
            response.source_session_id,
            handle.session_id().get().to_string()
        );
        assert_eq!(
            response.max_verification_ticks,
            crate::control::MAX_EVENT_REVIEW_TICKS.to_string()
        );
        assert_eq!(
            response.verification,
            CheckpointReplayVerification::CapturedInterval {
                verified_through_tick: live_digest.tick.0.to_string(),
                captured_current_digest: live_digest.overall.clone(),
            }
        );
        let package = get_v1_checkpoint_replay_package(
            State(state.clone()),
            axum::extract::Path(saved.checkpoint_id.clone()),
            axum::extract::Query(CheckpointCanvasQuery {
                session_id: handle.session_id().get().to_string(),
            }),
        )
        .await
        .unwrap();
        let package = axum::body::to_bytes(
            package.into_body(),
            crate::control::MAX_PORTABLE_REPLAY_BYTES,
        )
        .await
        .unwrap();
        let offline: CheckpointReplayResponse = serde_json::from_slice(
            &portable_replay_observation(&package, target.world.tick).unwrap(),
        )
        .unwrap();
        assert_eq!(offline.checkpoint, saved);
        assert_eq!(offline.target_tick, response.target_tick);
        assert_eq!(offline.source_session_id, response.source_session_id);
        assert_eq!(offline.verification, response.verification);
        // This handler receives no live host handle. A different helper can review
        // these bytes even after the original owner and catalog have disappeared.
        for requested in [None, Some(target.world.tick)] {
            let result = post_v1_replay_package(
                axum::extract::Query(PortableReplayQuery {
                    target_tick: requested.map(|tick| tick.to_string()),
                }),
                Request::new(axum::body::Body::from(package.clone())),
            )
            .await
            .unwrap();
            let body =
                axum::body::to_bytes(result.into_body(), MAX_CHECKPOINT_CANVAS_RESPONSE_BYTES)
                    .await
                    .unwrap();
            let detached: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(
                detached["packageSha256"],
                crate::control::compute_sha256(&package)
            );
            assert_eq!(detached["capturedCurrentDigest"], live_digest.overall);
            assert_eq!(
                detached["verifiedThroughTick"],
                live_digest.tick.0.to_string()
            );
            let observation: CheckpointReplayResponse =
                serde_json::from_value(detached["observation"].clone()).unwrap();
            assert_eq!(
                observation.target_tick,
                requested.unwrap_or(saved.tick).to_string()
            );
            assert_eq!(observation.checkpoint, saved);
            assert_eq!(observation.source_session_id, offline.source_session_id);
            if requested.is_some() {
                assert_eq!(observation.frame_base64, offline.frame_base64);
            }
        }
        let invalid = post_v1_replay_package(
            axum::extract::Query(PortableReplayQuery {
                target_tick: Some("01".into()),
            }),
            Request::new(axum::body::Body::from(package.clone())),
        )
        .await
        .unwrap_err();
        assert_eq!(invalid.status, StatusCode::BAD_REQUEST);
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(offline.frame_base64)
            .unwrap();
        let decoded = scriptbots_runtime::remote::decode_remote_frame(&decoded).unwrap();
        assert_eq!(decoded.identity.tick, target.world.tick);
        assert_eq!(
            decoded.environment.unwrap().cells,
            scriptbots_runtime::remote::RemoteEnvironmentSnapshot::capture(&target)
                .unwrap()
                .cells
        );
        assert!(portable_replay_observation(&package, live.world.tick + 1).is_err());
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&response.frame_base64)
            .unwrap();
        let frame = scriptbots_runtime::remote::decode_remote_frame(&bytes).unwrap();
        assert_eq!(
            frame.identity.session_id,
            u128::from(handle.session_id().get())
        );
        assert_eq!(frame.identity.tick, target.world.tick);
        assert!(frame.playback.paused);
        assert_eq!(frame.coalesced_publications, 0);
        let expected_environment =
            scriptbots_runtime::remote::RemoteEnvironmentSnapshot::capture(&target).unwrap();
        assert_eq!(
            frame.environment.as_ref().unwrap().cells,
            expected_environment.cells
        );
        let scriptbots_runtime::remote::RemoteFramePayload::Canvas(canvas) = frame.payload else {
            panic!("historical replay must return an actual canvas");
        };
        let logical = |mut value: Value| {
            for agent in value["agents"].as_array_mut().unwrap() {
                agent.as_object_mut().unwrap().remove("id").unwrap();
            }
            value["summary"]
                .as_object_mut()
                .unwrap()
                .remove("deaths")
                .unwrap();
            value
        };
        assert_eq!(
            logical(serde_json::to_value(&canvas).unwrap()),
            logical(serde_json::to_value(&target.world).unwrap())
        );

        let response = get_v1_checkpoint_replay(
            State(state.clone()),
            axum::extract::Path(saved.checkpoint_id.clone()),
            query(saved.tick),
        )
        .await
        .unwrap();
        let body = axum::body::to_bytes(response.into_body(), MAX_CHECKPOINT_CANVAS_RESPONSE_BYTES)
            .await
            .unwrap();
        let response: CheckpointReplayResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            response.verification,
            CheckpointReplayVerification::SavedCut
        );
        assert_eq!(response.checkpoint, saved);
        assert_eq!(response.target_tick, saved.tick.to_string());
        for tick in [saved.tick - 1, live.world.tick + 1] {
            let error = get_v1_checkpoint_replay(
                State(state.clone()),
                axum::extract::Path(saved.checkpoint_id.clone()),
                query(tick),
            )
            .await
            .unwrap_err();
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
        }
        assert_eq!(host.port.scientific_digest_v1().unwrap(), live_digest);
        assert!(Arc::ptr_eq(&host.port.snapshot_hub().latest(), &live));
    }

    #[tokio::test]
    #[serial(checkpoint_canvas)]
    async fn checkpoint_replay_refuses_invalid_queries_and_shares_saved_cut_capacity() {
        let host = test_host();
        let handle = host.handle();
        let before = host.port.scientific_digest_v1().unwrap();
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let session = handle.session_id().get().to_string();
        let permit = CHECKPOINT_CANVAS_SLOTS.acquire().await.unwrap();
        for (source, target, expected) in [
            ("01".to_owned(), "0", StatusCode::BAD_REQUEST),
            (session.clone(), "01", StatusCode::BAD_REQUEST),
            (session.clone(), "-1", StatusCode::BAD_REQUEST),
            (
                session.clone(),
                "18446744073709551616",
                StatusCode::BAD_REQUEST,
            ),
            (
                handle.session_id().get().wrapping_add(1).to_string(),
                "0",
                StatusCode::CONFLICT,
            ),
            (session, "0", StatusCode::SERVICE_UNAVAILABLE),
        ] {
            let error = get_v1_checkpoint_replay(
                State(state.clone()),
                axum::extract::Path("missing-checkpoint".into()),
                axum::extract::Query(CheckpointReplayQuery {
                    session_id: source,
                    target_tick: target.to_owned(),
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(error.status, expected);
        }
        drop(permit);
        assert_eq!(
            checkpoint_query_decimal(&u64::MAX.to_string(), "target").unwrap(),
            u64::MAX
        );
        assert_eq!(host.port.scientific_digest_v1().unwrap(), before);
        assert_eq!(handle.list_checkpoints(None, None).unwrap().total, 0);
    }

    #[test]
    fn lab_session_header_requires_one_exact_canonical_owner_identity() {
        let session = scriptbots_runtime::HostSessionId::new(u64::MAX);
        let mut headers = HeaderMap::new();
        require_lab_session(&headers, session).expect("CLI without an expected session");
        headers.insert(LAB_SESSION_HEADER, u64::MAX.to_string().parse().unwrap());
        require_lab_session(&headers, session).expect("exact full-width identity");
        headers.insert(LAB_SESSION_HEADER, "0".parse().unwrap());
        assert_eq!(
            require_lab_session(&headers, session).unwrap_err().status,
            StatusCode::CONFLICT
        );
        require_lab_session(&headers, scriptbots_runtime::HostSessionId::new(0))
            .expect("zero has one canonical representation");
        for value in [
            "",
            "01",
            "+1",
            "-1",
            "1.0",
            "1e3",
            "1,1",
            " 1",
            "1 ",
            "18446744073709551616",
        ] {
            headers.insert(LAB_SESSION_HEADER, value.parse().unwrap());
            assert_eq!(
                require_lab_session(&headers, session).unwrap_err().status,
                StatusCode::BAD_REQUEST,
                "{value:?}"
            );
        }
        headers.insert(LAB_SESSION_HEADER, u64::MAX.to_string().parse().unwrap());
        headers.append(LAB_SESSION_HEADER, u64::MAX.to_string().parse().unwrap());
        assert_eq!(
            require_lab_session(&headers, session).unwrap_err().status,
            StatusCode::BAD_REQUEST,
            "repeated headers cannot select an arbitrary owner"
        );
        headers.insert(
            LAB_SESSION_HEADER,
            axum::http::HeaderValue::from_bytes(&[0xff]).unwrap(),
        );
        assert_eq!(
            require_lab_session(&headers, session).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[allow(
        clippy::too_many_lines,
        reason = "one real HTTP listener proves all guarded routes, browser preflight and no-admission state"
    )]
    async fn lab_http_session_guard_precedes_checkpoint_experiment_and_artifact_actions() {
        let owner = test_host();
        let before = owner.port.scientific_digest_v1().unwrap();
        let browser_origin = "https://checkpoint-lab.example";
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            allowed_origins: vec![browser_origin.to_owned()],
            // A valid create can reach the owner without admitting a worker.
            experiment_run_slots: 0,
            ..ControlServerConfig::default()
        })
        .unwrap();
        let address = reservation.rest_address().unwrap();
        let (server, _) = reservation.launch(owner.port.clone(), false).unwrap();
        let handle = server.control_handle().unwrap();
        let session = handle.session_id().get().to_string();
        let stale = handle.session_id().get().wrapping_add(1).to_string();
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap();
        for (method, path) in [
            (reqwest::Method::GET, "/api/v1/owner/status"),
            (reqwest::Method::POST, "/api/v1/experiments"),
            (reqwest::Method::GET, "/api/v1/experiments"),
            (reqwest::Method::GET, "/api/v1/experiments/missing"),
            (reqwest::Method::POST, "/api/v1/experiments/missing/compare"),
            (
                reqwest::Method::GET,
                "/api/v1/experiments/missing/runs/missing/artifacts",
            ),
            (reqwest::Method::POST, "/api/v1/experiments/missing/cancel"),
            (reqwest::Method::POST, "/api/v1/experiments/missing/resume"),
            (reqwest::Method::POST, "/api/v1/checkpoints"),
            (reqwest::Method::GET, "/api/v1/checkpoints"),
            (reqwest::Method::GET, "/api/v1/checkpoints/missing"),
            (
                reqwest::Method::GET,
                "/api/v1/checkpoints/missing/canvas?session_id=0",
            ),
            (
                reqwest::Method::GET,
                "/api/v1/checkpoints/missing/replay?session_id=0&target_tick=0",
            ),
            (
                reqwest::Method::GET,
                "/api/v1/checkpoints/missing/archive?session_id=0",
            ),
            (reqwest::Method::POST, "/api/v1/checkpoints/branches/archive"),
            (reqwest::Method::POST, "/api/v1/checkpoints/branches"),
            (
                reqwest::Method::GET,
                "/api/v1/replay/source?session_id=0&target_tick=0",
            ),
            (reqwest::Method::GET, "/api/v1/checkpoints/branches"),
            (reqwest::Method::GET, "/api/v1/checkpoints/branches/missing"),
            (
                reqwest::Method::POST,
                "/api/v1/checkpoints/branches/missing/cancel",
            ),
            (
                reqwest::Method::GET,
                "/api/v1/checkpoints/branches/missing/artifacts",
            ),
            (reqwest::Method::GET, "/api/narrative/runs"),
            (reqwest::Method::GET, "/api/narrative/islands"),
            (reqwest::Method::GET, "/api/narrative/search?q=population"),
            (reqwest::Method::GET, "/api/narrative/around/42?window=0"),
            (reqwest::Method::GET, "/api/v1/artifacts"),
            (reqwest::Method::GET, "/api/v1/artifacts/missing"),
            (reqwest::Method::GET, "/api/v1/artifacts/missing/download"),
        ] {
            let response = client
                .request(method, format!("http://{address}{path}"))
                .header(LAB_SESSION_HEADER, &stale)
                .header("Origin", browser_origin)
                .json(&json!({}))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status().as_u16(), 409, "{path}");
            let error: Value = response.json().await.unwrap();
            assert!(
                error["message"]
                    .as_str()
                    .unwrap()
                    .contains("host session changed")
            );
        }
        assert_eq!(handle.list_checkpoints(None, None).unwrap().total, 0);
        assert_eq!(handle.list_artifacts(None, None).unwrap().total, 0);
        assert_eq!(owner.port.scientific_digest_v1().unwrap(), before);

        let url = format!("http://{address}/api/v1/checkpoints");
        let preflight = client
            .request(reqwest::Method::OPTIONS, &url)
            .header("Origin", browser_origin)
            .header("Access-Control-Request-Method", "POST")
            .header(
                "Access-Control-Request-Headers",
                "content-type, x-scriptbots-session",
            )
            .send()
            .await
            .unwrap();
        assert_eq!(preflight.status().as_u16(), 204);
        assert_eq!(
            preflight.headers()["Access-Control-Allow-Origin"],
            browser_origin
        );
        assert!(
            preflight.headers()["Access-Control-Allow-Headers"]
                .to_str()
                .unwrap()
                .to_ascii_lowercase()
                .contains(LAB_SESSION_HEADER)
        );
        let rejected_preflight = client
            .request(reqwest::Method::OPTIONS, &url)
            .header("Origin", browser_origin)
            .header("Access-Control-Request-Method", "POST")
            .header(
                "Access-Control-Request-Headers",
                "x-scriptbots-session, x-unconfigured-lab-header",
            )
            .send()
            .await
            .unwrap();
        assert_eq!(rejected_preflight.status().as_u16(), 403);
        for path in [
            "/api/v1/checkpoints",
            "/api/v1/experiments",
            "/api/v1/owner/status",
        ] {
            for expected_session in [None, Some(session.as_str())] {
                let mut request = client.get(format!("http://{address}{path}"));
                if let Some(value) = expected_session {
                    request = request.header(LAB_SESSION_HEADER, value);
                }
                assert_eq!(
                    request.send().await.unwrap().status().as_u16(),
                    200,
                    "{path}"
                );
            }
        }
        let owner_url = format!("http://{address}/api/v1/owner/status");
        let original_publication = handle.read_snapshot().unwrap();
        let observed: Value = client
            .get(&owner_url)
            .header(LAB_SESSION_HEADER, &session)
            .header("Origin", browser_origin)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            observed,
            serde_json::to_value(handle.remote_owner_status().unwrap()).unwrap()
        );
        assert_eq!(observed["identity"]["sessionId"], session);
        assert_eq!(observed["playback"]["speedMultiplier"], 1.0);
        assert!(Arc::ptr_eq(
            &original_publication,
            &handle.read_snapshot().unwrap()
        ));
        for (header, value, expected) in [
            (LAB_SESSION_HEADER, "01", 400),
            ("Origin", "https://untrusted.example", 403),
            ("Host", "untrusted.example", 403),
        ] {
            assert_eq!(
                client
                    .get(&owner_url)
                    .header(header, value)
                    .send()
                    .await
                    .unwrap()
                    .status()
                    .as_u16(),
                expected
            );
        }
        let experiment_url = format!("http://{address}/api/v1/experiments");
        let experiment = json!({
            "experiment_id": "session-guard-cohort",
            "variants": [{
                "variant_id": "baseline", "brain_family": "mlp",
                "config_overrides": {
                    "world_width": 40, "world_height": 40, "food_cell_size": 10,
                    "population_minimum": 2, "population_spawn_interval": 0
                }
            }],
            "seeds": [7], "ticks_per_run": 2, "max_concurrency": 1,
            "idempotency_key": "session-guard-cohort"
        });
        for (expected_session, expected_status) in [
            (Some(stale.as_str()), 409),
            (Some("01"), 400),
            (Some(session.as_str()), 503),
            (None, 503),
        ] {
            let mut request = client.post(&experiment_url).json(&experiment);
            if let Some(value) = expected_session {
                request = request.header(LAB_SESSION_HEADER, value);
            }
            assert_eq!(
                request.send().await.unwrap().status().as_u16(),
                expected_status,
                "valid experiment admission with session {expected_session:?}"
            );
        }
        let experiments = handle.list_experiments(None, None).unwrap();
        assert_eq!(experiments.total, 0);
        assert_eq!(experiments.execution_capacity.reserved_run_slots, 0);
        assert_eq!(experiments.execution_capacity.reserved_batches, 0);
        assert_eq!(owner.port.scientific_digest_v1().unwrap(), before);
        let malformed = client
            .post(&url)
            .header(LAB_SESSION_HEADER, "01")
            .json(&json!({"idempotency_key": "session-negative"}))
            .send()
            .await
            .unwrap();
        assert_eq!(malformed.status().as_u16(), 400);
        assert_eq!(handle.list_checkpoints(None, None).unwrap().total, 0);
        let accepted = client
            .post(&url)
            .header(LAB_SESSION_HEADER, &session)
            .header("Origin", browser_origin)
            .json(&json!({"idempotency_key": "session-positive"}))
            .send()
            .await
            .unwrap();
        assert_eq!(accepted.status().as_u16(), 201);
        let saved: CheckpointMetadataDto = accepted.json().await.unwrap();
        assert_eq!(handle.list_checkpoints(None, None).unwrap().total, 1);
        assert_eq!(
            handle.get_checkpoint(&saved.checkpoint_id).unwrap().tick,
            saved.tick
        );
        assert_eq!(handle.status().unwrap().tick, 0);
        server.shutdown().unwrap();
    }

    #[test]
    fn wildcard_and_malformed_targeting_configuration_refuse_before_reservation() {
        let config = ControlServerConfig {
            rest_address: "0.0.0.0:0".parse().expect("wildcard socket"),
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        };
        assert!(
            ControlServerReservation::prepare(config.clone())
                .err()
                .expect("undeclared wildcard")
                .to_string()
                .contains("advertised")
        );
        let mut declared = config;
        declared.allowed_authorities = vec!["lab.example:8080".to_owned()];
        ControlServerReservation::prepare(declared).expect("explicit wildcard deployment");
        for value in [
            "",
            "lab.example:0",
            "lab.example:65536",
            "lab.example:",
            "lab.example:+443",
            "user@lab.example:8080",
            "http://lab.example:8080",
            "lab.example:8080/path",
        ] {
            let config = ControlServerConfig {
                allowed_authorities: vec![value.to_owned()],
                ..ControlServerConfig::default()
            };
            assert!(
                ControlServerReservation::prepare(config).is_err(),
                "{value}"
            );
        }
    }

    #[test]
    fn control_defaults_share_one_rest_socket_authority() {
        let config = ControlServerConfig::default();
        assert_eq!(config.rest_address, DEFAULT_CONTROL_REST_ADDRESS);
        assert_eq!(config.swagger_path, DEFAULT_CONTROL_SWAGGER_PATH);
        assert_eq!(
            default_control_rest_base_url(),
            format!("http://{}", config.rest_address)
        );
        assert!(matches!(
            config.mcp_transport,
            McpTransportConfig::Http { bind_address }
                if bind_address == DEFAULT_CONTROL_MCP_HTTP_ADDRESS
        ));
    }

    #[test]
    fn mcp_socket_parser_rejects_tls_urls_for_the_plaintext_server() {
        assert_eq!(
            parse_mcp_socket_addr("http://127.0.0.1:8090"),
            Some(DEFAULT_CONTROL_MCP_HTTP_ADDRESS)
        );
        assert_eq!(parse_mcp_socket_addr("https://127.0.0.1:8090"), None);
        assert_eq!(parse_mcp_socket_addr("HTTPS://127.0.0.1:8090"), None);
    }

    #[test]
    fn rest_port_conflict_is_reported_before_runtime_publication() {
        let occupied = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("occupy REST port");
        let address = occupied.local_addr().expect("occupied REST address");
        let config = ControlServerConfig {
            rest_address: address,
            rest_enabled: true,
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        };

        let host = test_host();
        let error = ControlRuntime::launch(host.port.clone(), config)
            .err()
            .expect("occupied REST address must fail startup");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("failed to reserve REST address"),
            "{rendered}"
        );
        assert!(rendered.contains(&address.to_string()), "{rendered}");
    }

    #[test]
    fn mcp_port_conflict_is_reported_before_runtime_publication() {
        let occupied = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("occupy MCP port");
        let address = occupied.local_addr().expect("occupied MCP address");
        let config = ControlServerConfig {
            rest_enabled: false,
            mcp_transport: McpTransportConfig::Http {
                bind_address: address,
            },
            ..ControlServerConfig::default()
        };

        let host = test_host();
        let error = ControlRuntime::launch(host.port.clone(), config)
            .err()
            .expect("occupied MCP address must fail startup");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("failed to reserve MCP HTTP address"),
            "{rendered}"
        );
        assert!(rendered.contains(&address.to_string()), "{rendered}");
    }

    #[test]
    fn second_surface_failure_releases_the_prepared_rest_listener() {
        let shared_address = unused_loopback_address();
        let config = ControlServerConfig {
            rest_address: shared_address,
            rest_enabled: true,
            mcp_transport: McpTransportConfig::Http {
                bind_address: shared_address,
            },
            ..ControlServerConfig::default()
        };

        let host = test_host();
        let error = ControlRuntime::launch(host.port.clone(), config)
            .err()
            .expect("MCP must not share the prepared REST listener");
        assert!(
            format!("{error:#}").contains("failed to reserve MCP HTTP address"),
            "unexpected error: {error:#}"
        );

        let rebound = TcpListener::bind(shared_address)
            .expect("failed transactional startup must release the REST listener");
        drop(rebound);
    }

    #[test]
    fn startup_playback_choice_reaches_the_owner_with_disabled_transports() {
        for start_running in [false, true] {
            let host = test_host();
            let reservation = ControlServerReservation::prepare(ControlServerConfig {
                rest_enabled: false,
                mcp_transport: McpTransportConfig::Disabled,
                ..ControlServerConfig::default()
            })
            .expect("prepare disabled transports");
            let (runtime, _) = reservation
                .launch(host.port.clone(), start_running)
                .expect("launch control runtime");
            let handle = runtime.control_handle().unwrap();
            // The same speed command in each case is an application barrier;
            // it preserves playback and follows any startup command in the queue.
            let speed = handle.set_speed(1.0, None).expect("speed barrier");
            host.wait_applied(&speed);
            assert_eq!(
                handle.status().unwrap().paused,
                !start_running,
                "observed playback for start_running={start_running}"
            );
            runtime.shutdown().expect("shutdown controls");
        }
    }

    #[test]
    fn startup_resume_precedes_a_pause_already_waiting_on_the_reserved_socket() {
        let host = test_host();
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            rest_enabled: true,
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        })
        .expect("reserve REST");
        let address = reservation.rest_address().expect("REST address");
        // A real client can connect while the OS listener is reserved but the
        // runtime has not started accepting requests. Keep its Pause queued.
        let mut stream = TcpStream::connect(address).expect("connect before launch");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("read timeout");
        write!(
            stream,
            "POST /api/control/pause HTTP/1.1\r\nHost: {address}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
        .expect("queue Pause");
        let (runtime, _) = reservation
            .launch(host.port.clone(), true)
            .expect("launch with initial Resume");
        let mut response = String::new();
        stream
            .read_to_string(&mut response)
            .expect("Pause response");
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        let receipt: CommandStatusDto =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        let pause = host.wait_applied(&receipt);
        let resume_id = u128::from_str_radix(&pause.command_id, 16)
            .unwrap()
            .checked_sub(1)
            .expect("startup command precedes client identity");
        let handle = runtime.control_handle().unwrap();
        let resume = handle
            .command_status(&scriptbots_runtime::CommandId::new(resume_id).to_string())
            .unwrap()
            .expect("initial Resume receipt");
        assert_eq!(resume.application_state, "applied");
        assert_eq!(
            pause.admission_sequence,
            resume.admission_sequence.unwrap().checked_add(1)
        );
        let status = handle.status().unwrap();
        assert!(
            status.paused,
            "startup must preserve the later client Pause"
        );
        assert_eq!(
            status.last_applied_command.as_deref(),
            Some(pause.command_id.as_str())
        );
        runtime.shutdown().expect("shutdown controls");
    }

    #[test]
    fn refused_initial_resume_releases_the_reserved_listener() {
        let port = {
            let host = test_host();
            host.port.clone()
        };
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            rest_enabled: true,
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        })
        .expect("reserve REST");
        let address = reservation.rest_address().unwrap();
        let error = reservation
            .launch(port, true)
            .err()
            .expect("stopped owner cannot admit initial Resume");
        assert!(format!("{error:#}").contains("initial resume admission"));
        let listener = TcpListener::bind(address).expect("failed launch releases reservation");
        drop(listener);
    }

    #[test]
    fn experiment_shutdown_failure_is_visible_for_disabled_control_surfaces() {
        let (status, observed) = watch::channel(ControlRuntimeStatus::Disabled);
        publish_control_runtime_result(&status, &Err(anyhow!("experiment worker failed")));
        assert!(matches!(
            &*observed.borrow(),
            ControlRuntimeStatus::Failed(reason) if reason.contains("experiment worker failed")
        ));
    }

    #[test]
    fn experiment_shutdown_refusal_maps_to_service_unavailable() {
        let error = AppError::from(ControlError::ExperimentShuttingDown);
        assert_eq!(error.status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(error.message.contains("resume retained work"));
        let mcp = map_control_error(ControlError::ExperimentShuttingDown);
        assert_eq!(mcp.code, McpErrorCode::ToolExecutionError);
        assert!(mcp.message.contains("resume retained work"));
    }

    #[test]
    fn acknowledged_rest_startup_and_shutdown_own_the_listener_exactly_once() {
        let rest_address = unused_loopback_address();
        let config = ControlServerConfig {
            rest_address,
            rest_enabled: true,
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        };

        let host = test_host();
        let (runtime, _submit) =
            ControlRuntime::launch(host.port.clone(), config).expect("REST startup");
        let stream = TcpStream::connect(rest_address)
            .expect("readiness acknowledgement must follow a listening REST socket");
        drop(stream);
        assert!(
            TcpListener::bind(rest_address).is_err(),
            "live runtime lost exclusive ownership of its listener"
        );

        runtime.shutdown().expect("acknowledged REST shutdown");
        let rebound =
            TcpListener::bind(rest_address).expect("shutdown must release the REST listener");
        drop(rebound);
    }

    #[test]
    fn acknowledged_mcp_startup_and_shutdown_own_the_listener_exactly_once() {
        let mcp_address = unused_loopback_address();
        let config = ControlServerConfig {
            rest_enabled: false,
            mcp_transport: McpTransportConfig::Http {
                bind_address: mcp_address,
            },
            ..ControlServerConfig::default()
        };
        let reservation = ControlServerReservation::prepare(config).expect("MCP reservation");
        assert_eq!(reservation.mcp_http_address(), Some(mcp_address));
        assert!(
            TcpListener::bind(mcp_address).is_err(),
            "reservation must hold the MCP socket before world construction"
        );

        let host = test_host();
        let (runtime, _submit) = reservation
            .launch(host.port.clone(), false)
            .expect("MCP startup");
        assert_eq!(runtime.status(), ControlRuntimeStatus::Running);
        let response = http_get(mcp_address, "/health");
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(response.contains("\"status\":\"healthy\""), "{response}");

        let status = runtime.subscribe_status();
        runtime.shutdown().expect("acknowledged MCP shutdown");
        assert_eq!(*status.borrow(), ControlRuntimeStatus::Stopped);
        let rebound =
            TcpListener::bind(mcp_address).expect("shutdown must release the MCP listener");
        drop(rebound);
    }

    #[test]
    fn acknowledged_rest_and_mcp_shutdown_release_both_reserved_listeners() {
        let (rest_address, mcp_address) = two_unused_loopback_addresses();
        let config = ControlServerConfig {
            rest_address,
            rest_enabled: true,
            mcp_transport: McpTransportConfig::Http {
                bind_address: mcp_address,
            },
            ..ControlServerConfig::default()
        };
        let reservation =
            ControlServerReservation::prepare(config).expect("transactional reservation");
        assert_eq!(reservation.rest_address(), Some(rest_address));
        assert_eq!(reservation.mcp_http_address(), Some(mcp_address));
        assert!(TcpListener::bind(rest_address).is_err());
        assert!(TcpListener::bind(mcp_address).is_err());

        let host = test_host();
        let (runtime, _submit) = reservation
            .launch(host.port.clone(), false)
            .expect("REST plus MCP startup");
        assert!(http_get(rest_address, "/api/knobs").starts_with("HTTP/1.1 200"));
        assert!(http_get(mcp_address, "/health").starts_with("HTTP/1.1 200"));
        runtime.shutdown().expect("combined control shutdown");

        let rest = TcpListener::bind(rest_address).expect("REST listener released");
        let mcp = TcpListener::bind(mcp_address).expect("MCP listener released");
        drop((rest, mcp));
    }

    #[test]
    fn mcp_http_errors_use_the_json_rpc_error_member() {
        let mcp_address = unused_loopback_address();
        let config = ControlServerConfig {
            rest_enabled: false,
            mcp_transport: McpTransportConfig::Http {
                bind_address: mcp_address,
            },
            ..ControlServerConfig::default()
        };
        let host = test_host();
        let (runtime, _submit) =
            ControlRuntime::launch(host.port.clone(), config).expect("MCP startup");

        let response = http_post_json(
            mcp_address,
            "/mcp",
            &json!({
                "jsonrpc": "2.0",
                "id": 41,
                "method": "scriptbots/definitely-unknown",
                "params": {},
            }),
        );
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        let (_, body) = response
            .split_once("\r\n\r\n")
            .expect("HTTP response contains a body delimiter");
        let message: Value = serde_json::from_str(body).expect("JSON-RPC response body");
        assert_eq!(message["id"], json!(41));
        assert!(message.get("error").is_some(), "{message}");
        assert!(message.get("result").is_none(), "{message}");

        runtime.shutdown().expect("MCP shutdown");
    }

    fn mcp_context_test_runtime() -> Arc<asupersync::runtime::Runtime> {
        Arc::new(
            asupersync::runtime::RuntimeBuilder::current_thread()
                .enable_time()
                .enable_platform_reactor(false)
                .build()
                .expect("MCP context runtime"),
        )
    }

    fn mcp_http_test_state(handle: ControlHandle, builder: ServerBuilder) -> McpHttpState {
        let server = Arc::new(register_control_tools(builder, handle).build());
        let (notifications_tx, _) = tokio::sync::broadcast::channel(128);
        McpHttpState {
            session: Arc::new(Mutex::new(Session::new(
                server.info().clone(),
                server.capabilities().clone(),
            ))),
            server,
            context_runtime: mcp_context_test_runtime(),
            notification_sender: Arc::new(|_| {}),
            request_sender: RequestSender::new(
                Arc::new(PendingRequests::new()),
                Arc::new(|_| Err("no outbound HTTP request channel".into())),
            ),
            notifications_tx,
        }
    }

    #[test]
    fn mcp_notify_dispatches_notifications_and_rejects_requests() {
        use fastmcp_rust::McpContext;
        use fastmcp_server::Middleware;
        use scriptbots_runtime::{HostEventKind, HostPort, ProtocolEventSequence};
        use std::sync::atomic::AtomicUsize;
        use std::time::Instant;

        struct CompletedNotification(Arc<AtomicUsize>);

        impl Middleware for CompletedNotification {
            fn on_response(
                &self,
                _ctx: &McpContext,
                request: &JsonRpcRequest,
                response: Value,
            ) -> McpResult<Value> {
                if request.method == "notifications/initialized" && response.is_null() {
                    self.0.fetch_add(1, Ordering::SeqCst);
                }
                Ok(response)
            }
        }

        let first_admission_sequence = {
            let probe = test_host();
            let receipt = probe
                .handle()
                .pause(None)
                .expect("observer positive control");
            probe
                .wait_applied(&receipt)
                .admission_sequence
                .expect("actual first admission")
        };
        let (handle, host) = handle();
        let mut port = host.port.clone();
        let completions = Arc::new(AtomicUsize::new(0));
        let state = mcp_http_test_state(
            handle,
            ServerBuilder::new("notify-test", "0")
                .middleware(CompletedNotification(Arc::clone(&completions))),
        );
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("notification test runtime");
        let initialize = serde_json::from_value(json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                "clientInfo": {"name": "notify-test", "version": "0"}}
        }))
        .expect("initialize request");
        let initialized = runtime.block_on(handle_mcp_http_request(
            State(state.clone()),
            Json(initialize),
        ));
        assert_eq!(initialized.status(), StatusCode::OK);
        assert!(state.session.lock().expect("session").is_initialized());
        assert_eq!(completions.load(Ordering::SeqCst), 0);

        let response = runtime.block_on(handle_mcp_http_notification(
            State(state.clone()),
            Json(JsonRpcRequest::notification(
                "notifications/initialized",
                None,
            )),
        ));
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let body = runtime
            .block_on(axum::body::to_bytes(response.into_body(), 1))
            .expect("notification response body");
        assert!(body.is_empty());
        assert_eq!(completions.load(Ordering::SeqCst), 1);

        for invalid in [
            serde_json::from_value(json!({
                "jsonrpc": "2.0", "id": 2, "method": "notifications/initialized"
            }))
            .expect("request with id"),
            JsonRpcRequest::notification("tools/call", Some(json!({"name": "pause"}))),
            JsonRpcRequest::notification("", None),
        ] {
            let response = runtime.block_on(handle_mcp_http_notification(
                State(state.clone()),
                Json(invalid),
            ));
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(completions.load(Ordering::SeqCst), 1);
            let events = port
                .events_after(ProtocolEventSequence::new(0), usize::MAX)
                .expect("actual owner protocol events");
            assert!(
                events
                    .iter()
                    .all(|event| !matches!(&event.kind, HostEventKind::CommandStatusChanged(_)))
            );
        }

        // Prove that this observer actually sees a dispatched control command.
        let pause = serde_json::from_value(json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "pause", "arguments": {}}
        }))
        .expect("valid pause request");
        let response = runtime.block_on(handle_mcp_http_request(State(state), Json(pause)));
        let body = runtime
            .block_on(axum::body::to_bytes(response.into_body(), 16_384))
            .expect("pause response body");
        let response: Value = serde_json::from_slice(&body).expect("pause response JSON");
        assert_eq!(response["id"], 3);
        assert!(response.get("error").is_none(), "{response}");
        let receipt: CommandStatusDto = serde_json::from_str(
            response["result"]["content"][0]["text"]
                .as_str()
                .expect("pause receipt text"),
        )
        .expect("pause receipt");
        assert_eq!(receipt.admission_sequence, Some(first_admission_sequence));
        host.wait_applied(&receipt);
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            let events = port
                .events_after(ProtocolEventSequence::new(0), usize::MAX)
                .expect("actual owner protocol events");
            if events
                .iter()
                .any(|event| matches!(&event.kind, HostEventKind::CommandStatusChanged(_)))
            {
                break;
            }
            assert!(Instant::now() < deadline, "owner command was not observed");
            std::thread::yield_now();
        }
    }

    #[test]
    fn mcp_http_dispatch_preserves_caller_cancellation() {
        use asupersync::cx::cap::None as NoCaps;
        use asupersync::types::{Budget, CancelKind};

        let (handle, _receiver) = handle();
        let state = mcp_http_test_state(handle, ServerBuilder::new("http-dispatch-test", "0"));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("MCP HTTP test runtime");
        let initialize = serde_json::from_value(json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                "clientInfo": {"name": "http-dispatch-test", "version": "0"}}
        }))
        .expect("initialize request");
        let initialized = runtime.block_on(handle_mcp_http_request(
            State(state.clone()),
            Json(initialize),
        ));
        let initialized = runtime
            .block_on(axum::body::to_bytes(initialized.into_body(), 16_384))
            .expect("initialize body");
        let initialized: Value = serde_json::from_slice(&initialized).expect("initialize JSON");
        assert!(initialized.get("error").is_none(), "{initialized}");
        assert_eq!(initialized["result"]["protocolVersion"], "2024-11-05");

        let owner = state
            .context_runtime
            .request_cx_with_budget(Budget::INFINITE);
        let owner_guard = Cx::set_current(Some(owner.clone()));
        {
            let _restriction = owner.restrict::<NoCaps>().set_current_restricted();
            let inherited = Cx::current().expect("restricted caller");
            let call = serde_json::from_value(json!({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "list_presets", "arguments": {}}
            }))
            .expect("uncancelled request");
            let response =
                runtime.block_on(handle_mcp_http_request(State(state.clone()), Json(call)));
            let body = runtime
                .block_on(axum::body::to_bytes(response.into_body(), 16_384))
                .expect("uncancelled response body");
            let response: Value = serde_json::from_slice(&body).expect("uncancelled response JSON");
            assert_eq!(response["id"], 2);
            assert!(response.get("error").is_none(), "{response}");
            assert!(response["result"]["content"][0]["text"].as_str().is_some());
            inherited.cancel_with(CancelKind::User, Some("cancel HTTP tool request"));
            let call = serde_json::from_value(json!({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "list_presets", "arguments": {}}
            }))
            .expect("cancelled request");
            let response = runtime.block_on(handle_mcp_http_request(State(state), Json(call)));
            let body = runtime
                .block_on(axum::body::to_bytes(response.into_body(), 16_384))
                .expect("cancelled response body");
            let response: Value = serde_json::from_slice(&body).expect("cancelled response JSON");
            assert_eq!(response["id"], 3);
            assert_eq!(
                response["error"]["code"],
                i32::from(McpErrorCode::RequestCancelled),
                "{response}"
            );
            assert!(response.get("result").is_none(), "{response}");
            let restored = Cx::current().expect("caller retained");
            assert_eq!(restored.task_id(), inherited.task_id());
            assert_eq!(restored.capabilities(), inherited.capabilities());
            assert!(restored.checkpoint().is_err());
        }
        drop(owner_guard);
        assert!(Cx::current().is_none(), "entry context restored");
    }

    #[test]
    fn mcp_request_context_preserves_restrictions_cancellation_and_legacy_dispatch() {
        use asupersync::cx::cap::None as NoCaps;
        use asupersync::types::{Budget, CancelKind};

        let runtime = mcp_context_test_runtime();
        let (handle, _receiver) = handle();
        let server = Arc::new(
            register_control_tools(ServerBuilder::new("context-test", "0"), handle).build(),
        );
        let (notifications_tx, _) = tokio::sync::broadcast::channel(128);
        let state = McpHttpState {
            session: Arc::new(Mutex::new(Session::new(
                server.info().clone(),
                server.capabilities().clone(),
            ))),
            server,
            context_runtime: Arc::clone(&runtime),
            notification_sender: Arc::new(|_| {}),
            request_sender: RequestSender::new(
                Arc::new(PendingRequests::new()),
                Arc::new(|_| Err("no outbound HTTP request channel".into())),
            ),
            notifications_tx,
        };
        assert!(
            Cx::current().is_none(),
            "test begins outside a native context"
        );
        let request = state.request_cx();
        request.checkpoint().expect("owned-runtime request context");
        assert!(request.capabilities().spawn);
        assert!(Cx::current().is_none());
        let dispatch = |cx: &Cx, request: Value| {
            state
                .server
                .dispatch_request_concurrent(
                    cx,
                    &state.session,
                    serde_json::from_value(request).expect("JSON-RPC input"),
                    &state.notification_sender,
                    &state.request_sender,
                )
                .expect("JSON-RPC response")
        };
        for version in ["2024-11-05", "2099-01-01"] {
            let response = dispatch(
                &request,
                json!({
                    "jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {"protocolVersion": version, "capabilities": {},
                        "clientInfo": {"name": "context-test", "version": "0"}}
                }),
            );
            let response = serde_json::to_value(response).expect("response JSON");
            assert_eq!(response["result"]["protocolVersion"], "2024-11-05");
        }
        let owner = runtime.request_cx_with_budget(Budget::INFINITE);
        let owner_guard = Cx::set_current(Some(owner.clone()));
        {
            let _restriction = owner.restrict::<NoCaps>().set_current_restricted();
            let inherited = Cx::current().expect("restricted caller");
            let request = state.request_cx();
            assert_eq!(request.task_id(), inherited.task_id());
            assert_eq!(request.budget(), inherited.budget());
            assert_eq!(request.capabilities(), inherited.capabilities());
            assert!(request.timer_driver().is_none());
            assert!(matches!(
                request.spawn(|_| async {}),
                Err(asupersync::runtime::SpawnError::RuntimeUnavailable)
            ));
            let call = json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "list_presets", "arguments": {}}});
            let response =
                serde_json::to_value(dispatch(&request, call.clone())).expect("tool response JSON");
            assert!(response.get("error").is_none(), "{response}");
            assert!(response["result"]["content"][0]["text"].as_str().is_some());
            inherited.cancel_with(CancelKind::User, Some("cancel MCP request"));
            assert!(request.checkpoint().is_err());
            let response =
                serde_json::to_value(dispatch(&request, call)).expect("cancelled response JSON");
            assert_eq!(
                response["error"]["code"],
                i32::from(McpErrorCode::RequestCancelled),
                "{response}"
            );
            assert!(response.get("result").is_none(), "{response}");
            assert_eq!(
                Cx::current().expect("caller restored").capabilities(),
                inherited.capabilities()
            );
        }
        assert_eq!(
            Cx::current().expect("owner restored").capabilities(),
            owner.capabilities()
        );
        drop(owner_guard);
        assert!(
            Cx::current().is_none(),
            "MCP test restores the entry context"
        );
    }

    #[tokio::test]
    async fn shutdown_observed_after_server_completion_preserves_real_errors() {
        for exiting_rest in [true, false] {
            for fails in [false, true] {
                let (shutdown_tx, shutdown_rx) = watch::channel(false);
                let (status_tx, status_rx) = watch::channel(ControlRuntimeStatus::Running);
                let exiting_listener =
                    TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("exiting listener");
                let exiting_address = exiting_listener.local_addr().expect("exiting address");
                let sibling_listener =
                    TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("sibling listener");
                let sibling_address = sibling_listener.local_addr().expect("sibling address");
                let exiting = tokio::spawn(async move {
                    let _listener = exiting_listener;
                    if fails {
                        Err(anyhow!("serve failed during shutdown"))
                    } else {
                        Ok(())
                    }
                });
                let mut sibling_shutdown = shutdown_rx;
                let sibling_stopped = Arc::new(AtomicBool::new(false));
                let stopped = Arc::clone(&sibling_stopped);
                let sibling = tokio::spawn(async move {
                    let _listener = sibling_listener;
                    let _ = sibling_shutdown.wait_for(|stop| *stop).await;
                    stopped.store(true, Ordering::SeqCst);
                    Ok(())
                });
                let result = exiting.await;
                // Deterministically exercise the interval after select has
                // obtained a task result and before it classifies that result.
                shutdown_tx.send(true).expect("request shutdown");
                let (mut servers, exit) = if exiting_rest {
                    (
                        RunningControlServers {
                            rest: None,
                            mcp: Some(sibling),
                        },
                        ControlServerExit::Rest(result),
                    )
                } else {
                    (
                        RunningControlServers {
                            rest: Some(sibling),
                            mcp: None,
                        },
                        ControlServerExit::Mcp(result),
                    )
                };
                let result = servers
                    .finish_server_exit(exit, &shutdown_tx, &status_tx)
                    .await;
                if fails {
                    let error = result.expect_err("shutdown must retain a real serve error");
                    assert!(format!("{error:#}").contains("serve failed during shutdown"));
                    assert!(matches!(
                        status_rx.borrow().clone(),
                        ControlRuntimeStatus::Failed(detail)
                            if detail.contains("serve failed during shutdown")
                    ));
                } else {
                    result.expect("graceful completion after shutdown is expected");
                    assert_eq!(status_rx.borrow().clone(), ControlRuntimeStatus::Running);
                }
                assert!(sibling_stopped.load(Ordering::SeqCst));
                let exiting = TcpListener::bind(exiting_address).expect("exited port released");
                let sibling = TcpListener::bind(sibling_address).expect("sibling port released");
                drop((exiting, sibling));
            }
        }
    }

    #[tokio::test]
    async fn post_ready_rest_failure_stops_mcp_and_publishes_the_root_error() {
        let rest_listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("REST fixture");
        let rest_address = rest_listener.local_addr().expect("REST fixture address");
        let mcp_listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("MCP fixture");
        let mcp_address = mcp_listener.local_addr().expect("MCP fixture address");
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (trigger_tx, trigger_rx) = tokio::sync::oneshot::channel::<()>();
        let sibling_stopped = Arc::new(AtomicBool::new(false));

        let rest: ControlServerTask = tokio::spawn(async move {
            let _listener = rest_listener;
            trigger_rx
                .await
                .context("REST failure trigger disappeared")?;
            Err(anyhow!("injected REST serve failure"))
        });
        let stopped = Arc::clone(&sibling_stopped);
        let mut mcp_shutdown = shutdown_rx.clone();
        let mcp: ControlServerTask = tokio::spawn(async move {
            let _listener = mcp_listener;
            let _ = mcp_shutdown.wait_for(|stop| *stop).await;
            stopped.store(true, Ordering::SeqCst);
            Ok(())
        });
        let mut servers = RunningControlServers {
            rest: Some(rest),
            mcp: Some(mcp),
        };
        let (status_tx, status_rx) = watch::channel(ControlRuntimeStatus::Running);

        let trigger = async move {
            tokio::task::yield_now().await;
            trigger_tx.send(()).expect("deliver REST failure");
        };
        let (result, ()) = tokio::join!(
            servers.supervise(&shutdown_tx, shutdown_rx, &status_tx),
            trigger,
        );
        let error = result.expect_err("post-ready REST failure must terminate supervision");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("injected REST serve failure"),
            "{rendered}"
        );
        assert!(sibling_stopped.load(Ordering::SeqCst));
        assert!(matches!(
            status_rx.borrow().clone(),
            ControlRuntimeStatus::Failed(detail)
                if detail.contains("injected REST serve failure")
        ));

        let rest = TcpListener::bind(rest_address).expect("failed REST task released its port");
        let mcp = TcpListener::bind(mcp_address).expect("stopped MCP sibling released its port");
        drop((rest, mcp));
    }

    #[tokio::test]
    async fn post_ready_mcp_success_is_an_error_and_stops_rest() {
        let rest_listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("REST fixture");
        let rest_address = rest_listener.local_addr().expect("REST fixture address");
        let mcp_listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("MCP fixture");
        let mcp_address = mcp_listener.local_addr().expect("MCP fixture address");
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (trigger_tx, trigger_rx) = tokio::sync::oneshot::channel::<()>();
        let sibling_stopped = Arc::new(AtomicBool::new(false));

        let stopped = Arc::clone(&sibling_stopped);
        let mut rest_shutdown = shutdown_rx.clone();
        let rest: ControlServerTask = tokio::spawn(async move {
            let _listener = rest_listener;
            let _ = rest_shutdown.wait_for(|stop| *stop).await;
            stopped.store(true, Ordering::SeqCst);
            Ok(())
        });
        let mcp: ControlServerTask = tokio::spawn(async move {
            let _listener = mcp_listener;
            trigger_rx
                .await
                .context("MCP completion trigger disappeared")?;
            Ok(())
        });
        let mut servers = RunningControlServers {
            rest: Some(rest),
            mcp: Some(mcp),
        };
        let (status_tx, status_rx) = watch::channel(ControlRuntimeStatus::Running);

        let trigger = async move {
            tokio::task::yield_now().await;
            trigger_tx.send(()).expect("deliver MCP completion");
        };
        let (result, ()) = tokio::join!(
            servers.supervise(&shutdown_tx, shutdown_rx, &status_tx),
            trigger,
        );
        let error = result.expect_err("post-ready MCP completion must terminate supervision");
        assert_eq!(
            error.to_string(),
            "MCP HTTP control server stopped unexpectedly"
        );
        assert!(sibling_stopped.load(Ordering::SeqCst));
        assert_eq!(
            status_rx.borrow().clone(),
            ControlRuntimeStatus::Failed(
                "MCP HTTP control server stopped unexpectedly".to_string()
            )
        );

        let rest = TcpListener::bind(rest_address).expect("stopped REST sibling released its port");
        let mcp = TcpListener::bind(mcp_address).expect("completed MCP task released its port");
        drop((rest, mcp));
    }

    #[test]
    fn disabled_control_surfaces_still_have_a_safe_runtime_lifecycle() {
        let config = ControlServerConfig {
            rest_enabled: false,
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        };
        let host = test_host();
        let (runtime, _submit) =
            ControlRuntime::launch(host.port.clone(), config).expect("disabled runtime startup");
        runtime.shutdown().expect("disabled runtime shutdown");
    }

    #[test]
    fn health_rejects_a_closed_channel_with_a_stale_live_status() {
        for cached in [
            ControlRuntimeStatus::Starting,
            ControlRuntimeStatus::Running,
        ] {
            let (status_tx, status_rx) = watch::channel(cached);
            drop(status_tx);
            assert_eq!(
                control_runtime_health(&status_rx),
                Err("control runtime terminated without publishing final status".to_string())
            );
        }

        let (status_tx, status_rx) = watch::channel(ControlRuntimeStatus::Starting);
        status_tx.send_replace(ControlRuntimeStatus::Running);
        drop(status_tx);
        assert_eq!(
            control_runtime_health(&status_rx),
            Err("control runtime terminated without publishing final status".to_string())
        );

        let (status_tx, status_rx) = watch::channel(ControlRuntimeStatus::Failed(
            "published root failure".to_string(),
        ));
        drop(status_tx);
        assert_eq!(
            control_runtime_health(&status_rx),
            Err("published root failure".to_string())
        );

        let (status_tx, status_rx) = watch::channel(ControlRuntimeStatus::Running);
        status_tx.send_replace(ControlRuntimeStatus::Failed(
            "late published root failure".to_string(),
        ));
        drop(status_tx);
        assert_eq!(
            control_runtime_health(&status_rx),
            Err("late published root failure".to_string())
        );
    }

    #[test]
    #[serial]
    fn experiment_run_slot_environment_is_validated_before_reservation() {
        let _guard = ControlEnvironmentGuard::cleared();
        for slots in [0, 2, usize::MAX] {
            // SAFETY: this serial test owns the control environment variables.
            unsafe { env::set_var("SCRIPTBOTS_EXPERIMENT_RUN_SLOTS", slots.to_string()) };
            assert_eq!(
                ControlServerConfig::try_from_env()
                    .unwrap()
                    .experiment_run_slots,
                slots
            );
        }
        for raw in [
            String::new(),
            "-1".into(),
            "invalid".into(),
            format!("{}0", usize::MAX),
        ] {
            // SAFETY: this serial test owns the control environment variables.
            unsafe { env::set_var("SCRIPTBOTS_EXPERIMENT_RUN_SLOTS", &raw) };
            let error = ControlServerConfig::try_from_env().unwrap_err();
            assert!(format!("{error:#}").contains("SCRIPTBOTS_EXPERIMENT_RUN_SLOTS"));
            assert!(ControlServerReservation::prepare(ControlServerConfig::from_env()).is_err());
        }
    }

    #[test]
    #[serial]
    fn invalid_control_environment_is_actionable_before_socket_reservation() {
        let _guard = ControlEnvironmentGuard::cleared();
        // SAFETY: this serial test owns the control environment variables.
        unsafe { env::set_var("SCRIPTBOTS_CONTROL_REST_ADDR", "definitely-not-a-socket") };

        let error = ControlServerConfig::try_from_env()
            .expect_err("invalid REST environment must fail configuration");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("SCRIPTBOTS_CONTROL_REST_ADDR"),
            "{rendered}"
        );
        assert!(rendered.contains("not a socket address"), "{rendered}");

        let captured = ControlServerConfig::from_env();
        let error = ControlServerReservation::prepare(captured)
            .err()
            .expect("legacy constructor must still fail at the reservation boundary");
        assert!(
            format!("{error:#}").contains("SCRIPTBOTS_CONTROL_REST_ADDR"),
            "{error:#}"
        );

        // SAFETY: this serial test owns the control environment variables.
        unsafe {
            env::remove_var("SCRIPTBOTS_CONTROL_REST_ADDR");
            env::set_var("SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR", "https://127.0.0.1:8090");
        }
        let error = ControlServerConfig::try_from_env()
            .expect_err("TLS URL must fail for the plaintext MCP server");
        let rendered = format!("{error:#}");
        assert!(rendered.contains("requests TLS"), "{rendered}");
        assert!(rendered.contains("plaintext HTTP"), "{rendered}");
    }

    #[cfg(unix)]
    #[test]
    #[serial]
    fn non_unicode_control_environment_is_actionable() {
        use std::os::unix::ffi::OsStringExt;

        let _guard = ControlEnvironmentGuard::cleared();
        // SAFETY: this serial test owns the control environment variables.
        unsafe {
            env::set_var(
                "SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR",
                OsString::from_vec(vec![0xff]),
            )
        };

        let error = ControlServerConfig::try_from_env()
            .expect_err("non-Unicode MCP address must fail configuration");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("SCRIPTBOTS_CONTROL_MCP_HTTP_ADDR is not valid Unicode"),
            "{rendered}"
        );
    }

    /// THE SCREENSHOT ENDPOINT SERVES THE PRESENTED BUFFER, BYTE FOR BYTE.
    ///
    /// The identity that matters is served == exported: both go through
    /// `terminal::export::buffer_to_plain_text` over the same published buffer, so a
    /// caller polling REST and a user pressing `S` cannot get two different pictures
    /// of one frame. Asserted against the real handler rather than by inspection.
    #[tokio::test]
    async fn screenshot_ascii_serves_the_exact_presented_buffer() {
        let (handle, _receiver) = handle();
        let slot = empty_presented_frame();

        // A buffer with content at a known cell, so "served the right frame" is
        // distinguishable from "served an empty one".
        let area = ratatui::layout::Rect::new(0, 0, 12, 3);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        buffer[(0, 0)].set_symbol("Z");
        buffer[(11, 2)].set_symbol("Q");
        slot.store(Some(std::sync::Arc::new(PresentedTerminalFrame {
            tick: 4242,
            buffer: buffer.clone(),
        })));

        let state = ApiState {
            handle,
            scenario: None,
            presented_frame: std::sync::Arc::clone(&slot),
        };
        let Ok(response) = screenshot_ascii(
            State(state),
            axum::extract::Query(TerminalScreenshotQuery::default()),
        )
        .await
        else {
            panic!("a published frame must be served, not refused");
        };
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response
                .headers()
                .get("x-scriptbots-frame-tick")
                .and_then(|value| value.to_str().ok()),
            Some("4242"),
            "the response must identify WHICH frame it served"
        );
        assert_eq!(
            response
                .headers()
                .get("x-scriptbots-frame-size")
                .and_then(|value| value.to_str().ok()),
            Some("12x3")
        );

        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .expect("read screenshot body");
        let served = String::from_utf8(body.to_vec()).expect("screenshot must be UTF-8");
        assert_eq!(
            served,
            crate::terminal::export::buffer_to_plain_text(&buffer),
            "the served bytes must equal the export of the SAME buffer; if these \
             diverge there are two serializers again"
        );
        // Non-vacuity: the export must actually carry the painted cells, or the
        // equality above would hold for two empty strings.
        assert!(
            served.contains('Z') && served.contains('Q'),
            "the served frame must contain the painted cells: {served:?}"
        );
    }

    /// WITH NO PRESENTED FRAME, THE ENDPOINT REFUSES INSTEAD OF SUBSTITUTING.
    ///
    /// This is the acceptance criterion's refusal path, and it is the whole point of
    /// the change: the old handler answered every request by re-rasterizing the
    /// world, so a headless or GUI-mode process returned a synthesized map under the
    /// name "screenshot". A 409 that explains itself is strictly more useful than a
    /// 200 that is not what it claims (bd-0oro).
    #[tokio::test]
    async fn screenshot_ascii_refuses_when_no_frame_was_presented() {
        let (handle, _receiver) = handle();
        let state = ApiState {
            handle,
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let Err(error) = screenshot_ascii(
            State(state),
            axum::extract::Query(TerminalScreenshotQuery::default()),
        )
        .await
        else {
            panic!("an unpresented frame must refuse, not synthesize one");
        };
        assert_eq!(
            error.status,
            StatusCode::CONFLICT,
            "the refusal must be a 409: the request is well-formed and the process \
             simply has no frame, which is neither the caller's error nor a missing \
             resource"
        );
        assert!(
            error
                .message
                .contains("no terminal frame has been presented"),
            "the refusal must say what is missing: {}",
            error.message
        );
        assert!(
            error.message.contains("re-rasterized"),
            "and must name what it is deliberately NOT doing, so the next reader does \
             not restore the fallback as a convenience: {}",
            error.message
        );
    }

    #[test]
    fn screenshot_formats_describe_the_same_presented_frame_over_http() {
        let host = test_host();
        let slot = empty_presented_frame();
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_enabled: true,
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            presented_frame: Arc::clone(&slot),
            ..ControlServerConfig::default()
        })
        .expect("reserve screenshot server");
        let address = reservation.rest_address().expect("reserved REST address");
        let (runtime, _) = reservation
            .launch(host.port.clone(), false)
            .expect("start screenshot server");

        let mut buffer = ratatui::buffer::Buffer::empty(ratatui::layout::Rect::new(0, 0, 8, 2));
        buffer.set_string(
            0,
            0,
            "🌊xy",
            ratatui::style::Style::default().fg(ratatui::style::Color::Rgb(12, 34, 56)),
        );
        buffer[(1, 1)].set_char('Z');
        slot.store(Some(Arc::new(PresentedTerminalFrame {
            tick: 42,
            buffer: buffer.clone(),
        })));

        let expected_plain = "🌊xy    \n Z      \n";
        for (query, format) in [
            ("", "plain"),
            ("?format=plain", "plain"),
            ("?format=ansi", "ansi"),
        ] {
            let response = http_get(address, &format!("/api/screenshot/ascii{query}"));
            let (headers, body) = response.split_once("\r\n\r\n").expect("HTTP response");
            assert!(headers.starts_with("HTTP/1.1 200"), "{response}");
            let headers = headers.to_ascii_lowercase();
            assert!(headers.contains("x-scriptbots-frame-schema: scriptbots.terminal-frame.v1"));
            assert!(headers.contains(&format!("x-scriptbots-frame-format: {format}")));
            assert!(headers.contains("x-scriptbots-frame-tick: 42"));
            assert!(headers.contains("x-scriptbots-frame-size: 8x2"));
            if format == "ansi" {
                assert_eq!(body, crate::terminal::export::buffer_to_ansi(&buffer));
                assert!(body.contains("38;2;12;34;56"));
                assert_eq!(crate::terminal::export::strip_ansi(body), expected_plain);
            } else {
                assert_eq!(body, expected_plain);
                assert!(!body.contains('\x1b'));
            }
        }

        slot.store(None);
        for query in ["", "?format=ansi"] {
            let response = http_get(address, &format!("/api/screenshot/ascii{query}"));
            assert!(response.starts_with("HTTP/1.1 409"), "{response}");
            assert!(response.contains("no terminal frame has been presented"));
        }
        let invalid = http_get(address, "/api/screenshot/ascii?format=html");
        assert!(invalid.starts_with("HTTP/1.1 400"), "{invalid}");
        assert!(invalid.contains("html"), "{invalid}");
        runtime.shutdown().expect("stop screenshot server");
    }

    #[test]
    fn screenshot_format_selection_is_published_in_openapi() {
        let spec = serde_json::to_value(ApiDoc::openapi()).expect("serialize OpenAPI");
        let screenshot = &spec["paths"]["/api/screenshot/ascii"]["get"];
        let parameters = screenshot["parameters"]
            .as_array()
            .expect("query parameters");
        assert!(
            parameters
                .iter()
                .any(|parameter| { parameter["name"] == "format" && parameter["in"] == "query" })
        );
        assert_eq!(
            spec["components"]["schemas"]["TerminalScreenshotFormat"]["enum"],
            json!(["plain", "ansi"])
        );
        for status in ["200", "400", "409"] {
            assert!(
                screenshot["responses"][status].is_object(),
                "missing {status}"
            );
        }
    }

    #[test]
    fn archive_study_transport_refuses_ambiguous_fields_and_preserves_u64_identities() {
        let selection = CheckpointArchiveSelection {
            cell_id: u64::MAX.to_string(),
            agent_uid: (u64::MAX - 1).to_string(),
            genome_hash: "ab".repeat(32),
            source_checksum: "cd".repeat(32),
            placement_seed: u64::MAX.to_string(),
        };
        let decoded = selection.decode().unwrap();
        assert_eq!(decoded.cell_id, u64::MAX);
        assert_eq!(decoded.agent_uid, u64::MAX - 1);
        assert_eq!(decoded.placement_seed, u64::MAX);
        assert_eq!(decoded.genome_hash, [0xab; 32]);
        for bad in ["", "01", "+1", "-1", "1.0", "1e3", "18446744073709551616"] {
            let mut changed = selection.clone();
            changed.placement_seed = bad.into();
            assert!(changed.decode().is_err(), "{bad}");
        }
        for bad in ["A".repeat(64), "0".repeat(63), "z".repeat(64), "é".repeat(32)] {
            let mut changed = selection.clone();
            changed.genome_hash = bad;
            assert!(changed.decode().is_err());
        }
        let mut input = json!({
            "session_id": "17",
            "checkpoint": {
                "checkpoint_id": "saved-t2", "tick": 2, "agent_count": 1,
                "world_digest_v1": "01".repeat(32), "byte_size": 128,
                "checksum_blake3": "cd".repeat(32), "checksum_sha256": "ef".repeat(32),
                "schema": scriptbots_runtime::HOST_CHECKPOINT_V1_SCHEMA, "created_at_utc": "1"
            },
            "branch_name": "selected-elite", "ticks": 1,
            "archive_selection": selection, "idempotency_key": "exact"
        });
        assert!(serde_json::from_value::<CheckpointArchiveBranchRequest>(input.clone()).is_ok());
        input["checkpoint"]["unknown_authority"] = json!(true);
        assert!(serde_json::from_value::<CheckpointArchiveBranchRequest>(input.clone()).is_err());
        input["checkpoint"].as_object_mut().unwrap().remove("unknown_authority");
        input["archive_selection"]["cell_id"] = json!(1);
        assert!(serde_json::from_value::<CheckpointArchiveBranchRequest>(input.clone()).is_err());
        input["archive_selection"]["cell_id"] = json!("1");
        input["intervention_delay_ticks"] = json!(1);
        assert!(serde_json::from_value::<CheckpointArchiveBranchRequest>(input).is_err());
    }

    #[tokio::test]
    #[serial(checkpoint_canvas)]
    #[allow(clippy::too_many_lines, reason = "real saved archive, both transports and cold retry share one source identity")]
    async fn saved_archive_rest_mcp_and_cold_retry_preserve_the_exact_selected_brain() {
        struct StopExperiments(ControlHandle);
        impl Drop for StopExperiments {
            fn drop(&mut self) {
                let _ = self.0.data_services().shutdown_experiments();
            }
        }

        let temp = tempfile::tempdir().unwrap();
        let artifacts_root = temp.path().join("artifacts");
        let mut world = WorldState::new(ScriptBotsConfig {
            rng_seed: Some(739),
            world_width: 120,
            world_height: 120,
            food_cell_size: 20,
            population_minimum: 0,
            population_spawn_interval: 0,
            persistence_interval: 0,
            closed: true,
            topography_enabled: false,
            metabolism_drain: 0.0,
            movement_drain: 0.0,
            temperature_discomfort_rate: 0.0,
            aging_health_decay_rate: 0.0,
            reproduction_energy_threshold: f32::MAX,
            archive_enabled: true,
            archive_interval: 1,
            archive_min_lifetime_ticks: 1,
            ..ScriptBotsConfig::default()
        }).unwrap();
        let brains = crate::brains::install_brains(&mut world, crate::BrainPreset::Mlp).unwrap();
        let agent = world.try_spawn_agent(scriptbots_core::AgentData::default()).unwrap();
        assert!(world.bind_agent_brain(agent, brains.population()[0]).unwrap());
        world.step().unwrap();
        world.step().unwrap();
        assert!(world.archive().unwrap().coverage_count() > 0);
        let host = crate::control::tests::TestHost::spawn(world);
        let handle = host.handle().with_artifacts_dir(artifacts_root.clone()).unwrap();
        let _stop = StopExperiments(handle.clone());
        let saved = handle.create_checkpoint(CheckpointCreateRequest {
            description: Some("inspected source".into()), idempotency_key: None,
        }).unwrap();
        host.wait_applied(&handle.apply_patch(json!({"archive_enabled": false})).unwrap());
        host.wait_applied(&handle.step().unwrap());
        let unchanged = host.port.scientific_digest_v1().unwrap();
        let publication = handle.read_snapshot().unwrap();
        let state = ApiState {
            handle: handle.clone(), scenario: None, presented_frame: empty_presented_frame(),
        };
        let session = handle.session_id().get().to_string();
        let response = get_v1_checkpoint_archive(
            State(state.clone()), axum::extract::Path(saved.checkpoint_id.clone()),
            axum::extract::Query(CheckpointArchiveQuery { session_id: session.clone(), cursor: None }),
        ).await.unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), MAX_CHECKPOINT_BRANCH_REQUEST_BYTES).await.unwrap();
        let page: CheckpointArchiveResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(page.checkpoint, saved);
        assert_eq!(page.availability, "available");
        assert_eq!(page.source_checksum, saved.checksum_blake3);
        assert_eq!(page.archive.as_ref().unwrap().quality_metric, "lifetime_intake");
        assert!(!page.items.is_empty());
        assert!(page.items.len() <= scriptbots_runtime::lab_workflows::LAB_ARCHIVE_PAGE_SIZE);
        let elite = &page.items[0];
        let input = json!({
            "session_id": session, "checkpoint": saved, "branch_name": "inspected-elite", "ticks": 1,
            "archive_selection": {
                "cell_id": elite.cell_id, "agent_uid": elite.agent_uid,
                "genome_hash": elite.genome_hash, "source_checksum": page.source_checksum,
                "placement_seed": u64::MAX.to_string()
            }, "idempotency_key": "archive-transport-retry"
        });
        let mut headers = HeaderMap::new();
        headers.insert("Content-Type", "application/json".parse().unwrap());
        headers.insert("Idempotency-Key", "archive-transport-retry".parse().unwrap());
        for changed in [
            { let mut value = input.clone(); value["archive_selection"]["genome_hash"] = json!("00".repeat(32)); value },
            { let mut value = input.clone(); value["checkpoint"]["description"] = json!("forged source"); value },
            { let mut value = input.clone(); value["session_id"] = json!((handle.session_id().get() ^ 1).to_string()); value },
        ] {
            let error = post_v1_checkpoint_archive_branch(
                State(state.clone()), headers.clone(), serde_json::to_vec(&changed).unwrap().into(),
            ).await.unwrap_err();
            assert_eq!(error.status, StatusCode::CONFLICT, "{error:?}");
        }
        assert_eq!(handle.list_checkpoint_branches(None, None).unwrap().total, 0);

        let mcp = mcp_http_test_state(handle.clone(), ServerBuilder::new("archive-test", "0"));
        let initialized = map_policy_mcp_request(&mcp, json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                "clientInfo": {"name": "archive-test", "version": "0"}}
        })).await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        let discovered = map_policy_mcp_request(&mcp, json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "checkpoint_archive", "arguments": {
                "checkpoint_id": saved.checkpoint_id, "session_id": session
            }}
        })).await;
        assert!(discovered.get("error").is_none(), "{discovered}");
        let via_mcp: Value = serde_json::from_str(discovered["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(via_mcp, serde_json::to_value(&page).unwrap());
        let (status, Json(admitted)) = post_v1_checkpoint_archive_branch(
            State(state.clone()), headers.clone(), serde_json::to_vec(&input).unwrap().into(),
        ).await.unwrap();
        assert_eq!(status, StatusCode::ACCEPTED);
        let retry = map_policy_mcp_request(&mcp, json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "checkpoint_branch_archive_create", "arguments": input}
        })).await;
        assert!(retry.get("error").is_none(), "{retry}");
        let retried: CheckpointBranchStatusDto = serde_json::from_str(retry["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(retried.branch_id, admitted.branch_id);

        let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        let completed = loop {
            let status = handle.get_checkpoint_branch(&admitted.branch_id).unwrap();
            if !matches!(status.status.as_str(), "running" | "cancelling") { break status; }
            assert!(tokio::time::Instant::now() < deadline, "archive study timed out");
            tokio::time::sleep(Duration::from_millis(1)).await;
        };
        assert_eq!(completed.status, "completed", "{:?}", completed.error_reason);
        let (_, report_bytes) = handle.read_artifact_bytes(completed.artifact_id.as_deref().unwrap()).unwrap();
        let report: crate::branch_study::BranchStudyReport = serde_json::from_slice(&report_bytes).unwrap();
        let treatment = report.branch_reports.iter().find(|arm| arm.branch_id == "treatment").unwrap();
        let control = report.branch_reports.iter().find(|arm| arm.branch_id == "control").unwrap();
        assert_eq!(treatment.terminal_sample.population, control.terminal_sample.population + 1);
        assert_eq!(treatment.command_applied_tick, Some(saved.tick));

        let artifact = handle.get_artifact(&saved.checkpoint_id).unwrap();
        let source_path = artifacts_root.join(&artifact.relative_path);
        std::fs::rename(&source_path, source_path.with_extension("preserved-source")).unwrap();
        handle.data_services().shutdown_experiments().unwrap();
        let cold = host.handle().with_artifacts_dir(artifacts_root).unwrap();
        let reopened = checkpoint_archive_branch(
            &cold, serde_json::from_value(input.clone()).unwrap(),
        ).unwrap();
        assert_eq!(reopened.branch_id, admitted.branch_id);
        assert_eq!(reopened.status, "completed");
        for (field, value) in [
            ("description", json!("changed after eviction")),
            ("created_at_utc", json!("999")),
            ("checksum_sha256", json!("12".repeat(32))),
        ] {
            let mut changed = input.clone();
            changed["checkpoint"][field] = value;
            let error = checkpoint_archive_branch(&cold, serde_json::from_value(changed).unwrap()).unwrap_err();
            assert!(matches!(error, ControlError::Conflict(_)), "{error:?}");
        }
        assert_eq!(cold.list_checkpoint_branches(None, None).unwrap().total, 1);
        assert_eq!(host.port.scientific_digest_v1().unwrap(), unchanged);
        assert!(Arc::ptr_eq(&handle.read_snapshot().unwrap(), &publication));
    }

    #[tokio::test]
    async fn checkpoint_branch_rest_rejects_ambiguous_and_unbounded_requests_before_admission() {
        let temp = tempfile::tempdir().unwrap();
        let (handle, host) = handle();
        let handle = handle
            .with_artifacts_dir(temp.path().join("artifacts"))
            .unwrap();
        let before = host.port.scientific_digest_v1().unwrap();
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let mut headers = HeaderMap::new();
        headers.insert("Content-Type", "application/json".parse().unwrap());
        let input = json!({
            "checkpoint_id": "missing-source", "branch_name": "branch", "ticks": 2,
            "idempotency_key": "branch-retry"
        });
        let mut invalid_inputs = vec![
            b"null".to_vec(), b"[]".to_vec(),
            br#"{"checkpoint_id":"source","branch_name":"branch","ticks":2}"#.to_vec(),
            br#"{"checkpoint_id":"source","branch_name":"branch","ticks":2,"idempotency_key":"one","idempotency_key":"two"}"#.to_vec(),
        ];
        for (field, invalid) in [
            ("ticks", json!(0)),
            ("ticks", json!(MAX_CHECKPOINT_BRANCH_TICKS + 1)),
            ("intervention_delay_ticks", json!(1)),
            ("intervention_delay_ticks", json!(2)),
            ("intervention_delay_ticks", json!(-1)),
            ("intervention_delay_ticks", json!(0.5)),
            ("branch_name", json!("../escape")),
            ("idempotency_key", json!(" ")),
            (
                "idempotency_key",
                json!("k".repeat(MAX_CHECKPOINT_BRANCH_KEY_BYTES + 1)),
            ),
            ("interventon", json!({})),
        ] {
            let mut request = input.clone();
            request[field] = invalid;
            invalid_inputs.push(serde_json::to_vec(&request).unwrap());
        }
        for bytes in invalid_inputs {
            let refused =
                post_v1_checkpoint_branches(State(state.clone()), headers.clone(), bytes.into())
                    .await
                    .expect_err("reject before missing source lookup or worker admission");
            assert_eq!(refused.status, StatusCode::BAD_REQUEST, "{refused:?}");
        }
        let refused = post_v1_checkpoint_branches(
            State(state.clone()),
            headers.clone(),
            vec![b' '; MAX_CHECKPOINT_BRANCH_REQUEST_BYTES + 1].into(),
        )
        .await
        .expect_err("oversized body");
        assert_eq!(refused.status, StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = serde_json::to_vec(&input).unwrap();
        headers.insert("Idempotency-Key", "different-key".parse().unwrap());
        assert_eq!(
            post_v1_checkpoint_branches(
                State(state.clone()),
                headers.clone(),
                bytes.clone().into(),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );
        headers.insert("Idempotency-Key", "branch-retry".parse().unwrap());
        headers.append("Idempotency-Key", "branch-retry".parse().unwrap());
        assert_eq!(
            post_v1_checkpoint_branches(State(state), headers, bytes.into(),)
                .await
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(handle.list_checkpoints(None, None).unwrap().total, 0);
        assert_eq!(host.port.scientific_digest_v1().unwrap(), before);
    }

    #[tokio::test]
    #[allow(
        clippy::too_many_lines,
        reason = "one real saved cut establishes cross-transport retry identity and observed lifecycle"
    )]
    async fn checkpoint_branch_rest_and_mcp_share_identity_schema_and_observed_completion() {
        let temp = tempfile::tempdir().unwrap();
        let mut world = WorldState::new(ScriptBotsConfig {
            rng_seed: Some(42),
            world_width: 40,
            world_height: 40,
            food_cell_size: 10,
            population_minimum: 0,
            population_spawn_interval: 0,
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        let brains = crate::brains::install_brains(&mut world, crate::BrainPreset::Mlp).unwrap();
        for _ in 0..2 {
            let id = world
                .try_spawn_agent(scriptbots_core::AgentData::default())
                .unwrap();
            assert!(world.bind_agent_brain(id, brains.population()[0]).unwrap());
        }
        let host = crate::control::tests::TestHost::spawn(world);
        let before = host.port.scientific_digest_v1().unwrap();
        let handle = host
            .handle()
            .with_artifacts_dir(temp.path().join("artifacts"))
            .unwrap();
        let saved = handle
            .create_checkpoint(CheckpointCreateRequest {
                description: Some("transport branch source".into()),
                idempotency_key: Some("transport-source".into()),
            })
            .unwrap();
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let input = json!({
            "checkpoint_id": saved.checkpoint_id, "branch_name": "transport-future", "ticks": 2,
            "intervention": {"type": "Drought", "params": {
                "duration_ticks": 2, "growth_scale": 0.0
            }},
            "intervention_delay_ticks": 1,
            "idempotency_key": "transport-branch-retry"
        });
        let mut headers = HeaderMap::new();
        headers.insert("Content-Type", "application/json".parse().unwrap());
        headers.insert("Idempotency-Key", "transport-branch-retry".parse().unwrap());
        let (code, Json(created)) = post_v1_checkpoint_branches(
            State(state.clone()),
            headers,
            serde_json::to_vec(&input).unwrap().into(),
        )
        .await
        .expect("REST admits real independent future");
        assert_eq!(code, StatusCode::ACCEPTED);
        assert_eq!(created.source_tick, saved.tick);
        assert_eq!(created.target_tick, saved.tick + 2);
        assert_eq!(created.world_digest_v1, before.overall);
        if created.status == "running" {
            assert!(created.artifact_id.is_none());
        }

        let mcp = mcp_http_test_state(handle.clone(), ServerBuilder::new("checkpoint-branch", "0"));
        let initialized = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "checkpoint-branch", "version": "0"}}
            }),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        let listed = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "tools/list"
            }),
        )
        .await;
        let tools = listed["result"]["tools"]
            .as_array()
            .expect("registered tools");
        for name in [
            "checkpoint_branch_create",
            "checkpoint_branch_list",
            "checkpoint_branch_status",
            "checkpoint_branch_cancel",
        ] {
            assert!(
                tools.iter().any(|tool| tool["name"] == name),
                "missing {name}"
            );
        }
        let schema = &tools
            .iter()
            .find(|tool| tool["name"] == "checkpoint_branch_create")
            .unwrap()["inputSchema"];
        assert_eq!(
            schema["properties"]["ticks"]["maximum"],
            MAX_CHECKPOINT_BRANCH_TICKS
        );
        assert_eq!(
            schema["properties"]["idempotency_key"]["maxLength"],
            MAX_CHECKPOINT_BRANCH_KEY_BYTES
        );
        assert_eq!(
            schema["properties"]["intervention_delay_ticks"]["maximum"],
            MAX_CHECKPOINT_BRANCH_TICKS - 1
        );
        assert_eq!(
            schema["properties"]["intervention_delay_ticks"]["default"],
            0
        );
        assert_eq!(
            schema["required"],
            json!(["checkpoint_id", "branch_name", "ticks", "idempotency_key"])
        );
        assert_eq!(schema["additionalProperties"], false);
        let openapi = serde_json::to_value(ApiDoc::openapi()).unwrap();
        assert_eq!(
            openapi["paths"]["/api/v1/checkpoints/branches"]["post"]["responses"]["202"]["content"]
                ["application/json"]["schema"]["$ref"],
            "#/components/schemas/CheckpointBranchStatusDto"
        );
        assert_eq!(
            openapi["paths"]["/api/v1/checkpoints/branches"]["get"]["responses"]["200"]["content"]
                ["application/json"]["schema"]["$ref"],
            "#/components/schemas/PaginatedCheckpointBranchesResponse"
        );
        for (path, method) in [
            ("/api/v1/checkpoints/{checkpoint_id}/archive", "get"),
            ("/api/v1/checkpoints/branches/archive", "post"),
            ("/api/v1/checkpoints/branches", "get"),
            ("/api/v1/checkpoints/branches/{branch_id}", "get"),
            ("/api/v1/checkpoints/branches/{branch_id}/cancel", "post"),
            ("/api/v1/checkpoints/branches/{branch_id}/artifacts", "get"),
        ] {
            assert!(openapi["paths"][path][method].is_object());
        }
        let retry = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "checkpoint_branch_create", "arguments": input}
            }),
        )
        .await;
        let retried: CheckpointBranchStatusDto = serde_json::from_str(
            retry["result"]["content"][0]["text"]
                .as_str()
                .expect("MCP status"),
        )
        .expect("exact retry admitted once across REST and MCP");
        assert_eq!(retried.branch_id, created.branch_id);
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let completed = loop {
            let Json(status) = get_v1_checkpoint_branch(
                State(state.clone()),
                axum::extract::Path(created.branch_id.clone()),
            )
            .await
            .unwrap();
            if status.status == "completed" {
                break status;
            }
            assert_eq!(status.status, "running", "{status:?}");
            assert!(std::time::Instant::now() < deadline, "{status:?}");
            tokio::time::sleep(Duration::from_millis(1)).await;
        };
        let artifact = handle
            .get_artifact(completed.artifact_id.as_ref().unwrap())
            .unwrap();
        assert!(artifact.byte_size > 0);
        let (_, bytes) = handle.read_artifact_bytes(&artifact.artifact_id).unwrap();
        let report: crate::branch_study::BranchStudyReport =
            serde_json::from_slice(&bytes).unwrap();
        let treatment = report
            .branch_reports
            .iter()
            .find(|branch| branch.branch_id == "treatment")
            .unwrap();
        assert_eq!(treatment.command_applied_tick, Some(saved.tick + 1));
        assert_eq!(
            treatment.first_divergence.as_ref().unwrap().tick,
            saved.tick + 2
        );
        let Json(inventory) = get_v1_checkpoint_branch_artifacts(
            State(state.clone()),
            axum::extract::Path(created.branch_id.clone()),
            axum::extract::Query(PaginationQueryParams {
                limit: Some(100),
                cursor: None,
            }),
        )
        .await
        .expect("completed study exposes its actual artifact inventory");
        assert!(!inventory.has_more);
        assert!(
            inventory
                .items
                .iter()
                .any(|item| item.artifact_id == artifact.artifact_id)
        );
        assert!(inventory.items.iter().all(|item| {
            item.relative_path
                .starts_with(&format!("branches/{}/", created.branch_id))
        }));
        for name in ["checkpoint_branch_status", "checkpoint_branch_cancel"] {
            let observed = map_policy_mcp_request(
                &mcp,
                json!({
                    "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                    "params": {"name": name, "arguments": {"branch_id": created.branch_id}}
                }),
            )
            .await;
            let status: CheckpointBranchStatusDto = serde_json::from_str(
                observed["result"]["content"][0]["text"]
                    .as_str()
                    .expect("observed branch status"),
            )
            .unwrap();
            assert_eq!(status, completed);
        }
        let mut changed_delay = input.clone();
        changed_delay["intervention_delay_ticks"] = json!(0);
        let mut changed = input;
        changed["ticks"] = json!(3);
        for (name, arguments, schema_error) in [
            ("checkpoint_branch_create", changed, false),
            ("checkpoint_branch_create", changed_delay, false),
            ("checkpoint_branch_create", json!([]), true),
            (
                "checkpoint_branch_status",
                json!({"branch_id": created.branch_id, "ignored": true}),
                true,
            ),
            (
                "checkpoint_branch_cancel",
                json!({"branch_id": "../outside"}),
                true,
            ),
        ] {
            let refused = map_policy_mcp_request(
                &mcp,
                json!({
                    "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                    "params": {"name": name, "arguments": arguments}
                }),
            )
            .await;
            if schema_error {
                assert_eq!(
                    refused["error"]["code"],
                    i32::from(McpErrorCode::InvalidParams),
                    "{refused}"
                );
            } else {
                assert!(
                    refused.get("error").is_none(),
                    "a retained retry conflict is a tool execution result: {refused}"
                );
                assert_eq!(refused["result"]["isError"], true, "{refused}");
                assert!(
                    refused["result"]["content"][0]["text"]
                        .as_str()
                        .is_some_and(|message| message.contains("idempotency")),
                    "{refused}"
                );
            }
        }
        assert_eq!(host.port.scientific_digest_v1().unwrap(), before);

        let second = handle
            .create_checkpoint_branch(CheckpointBranchRequest {
                checkpoint_id: saved.checkpoint_id.clone(),
                branch_name: "transport-second".to_owned(),
                ticks: 1,
                intervention: None,
                intervention_delay_ticks: 0,
                idempotency_key: "transport-second-retry".to_owned(),
            })
            .unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let second = loop {
            let status = handle.get_checkpoint_branch(&second.branch_id).unwrap();
            if status.status == "completed" {
                break status;
            }
            assert_eq!(status.status, "running", "{status:?}");
            assert!(std::time::Instant::now() < deadline, "{status:?}");
            tokio::time::sleep(Duration::from_millis(1)).await;
        };
        handle.data_services().shutdown_experiments().unwrap();
        drop(state);
        drop(mcp);
        drop(handle);

        // A new service has neither the original request objects nor a live job
        // map. Both transports must discover the same durable receipts.
        let cold = host
            .handle()
            .with_artifacts_dir(temp.path().join("artifacts"))
            .unwrap();
        let state = ApiState {
            handle: cold.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let mut expected = [completed, second];
        expected.sort_by(|left, right| left.branch_id.cmp(&right.branch_id));
        let Json(first_page) = get_v1_checkpoint_branches(
            State(state.clone()),
            axum::extract::Query(PaginationQueryParams {
                limit: Some(1),
                cursor: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(first_page.total, 2);
        assert_eq!(first_page.limit, 1);
        assert_eq!(first_page.offset, 0);
        assert_eq!(first_page.items, vec![expected[0].clone()]);
        assert!(first_page.has_more);
        assert_eq!(first_page.next_cursor.as_deref(), Some("1"));
        let Json(second_page) = get_v1_checkpoint_branches(
            State(state.clone()),
            axum::extract::Query(PaginationQueryParams {
                limit: Some(1),
                cursor: first_page.next_cursor,
            }),
        )
        .await
        .unwrap();
        assert_eq!(second_page.total, 2);
        assert_eq!(second_page.offset, 1);
        assert_eq!(second_page.items, vec![expected[1].clone()]);
        assert!(!second_page.has_more);
        assert!(second_page.next_cursor.is_none());
        let Json(past_end) = get_v1_checkpoint_branches(
            State(state.clone()),
            axum::extract::Query(PaginationQueryParams {
                limit: Some(1),
                cursor: Some("2".to_owned()),
            }),
        )
        .await
        .unwrap();
        assert_eq!(past_end.total, 2);
        assert!(past_end.items.is_empty());
        assert!(!past_end.has_more);
        assert!(past_end.next_cursor.is_none());
        let refused = get_v1_checkpoint_branches(
            State(state),
            axum::extract::Query(PaginationQueryParams {
                limit: Some(1),
                cursor: Some("not-an-offset".to_owned()),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(refused.status, StatusCode::BAD_REQUEST);

        let mcp = mcp_http_test_state(cold, ServerBuilder::new("checkpoint-history", "0"));
        let initialized = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 10, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "checkpoint-history", "version": "0"}}
            }),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        let history = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 11, "method": "tools/call",
                "params": {"name": "checkpoint_branch_list",
                    "arguments": {"limit": 1, "cursor": "1"}}
            }),
        )
        .await;
        let history: Value = serde_json::from_str(
            history["result"]["content"][0]["text"]
                .as_str()
                .expect("MCP recovered history"),
        )
        .unwrap();
        assert_eq!(history, serde_json::to_value(second_page).unwrap());
        for arguments in [
            json!([]),
            json!({"limit": "one"}),
            json!({"cursor": 1}),
            json!({"limit": 1, "unknown": true}),
        ] {
            let refused = map_policy_mcp_request(
                &mcp,
                json!({
                    "jsonrpc": "2.0", "id": 12, "method": "tools/call",
                    "params": {"name": "checkpoint_branch_list", "arguments": arguments}
                }),
            )
            .await;
            assert_eq!(
                refused["error"]["code"],
                i32::from(McpErrorCode::InvalidParams),
                "{refused}"
            );
        }
        assert_eq!(host.port.scientific_digest_v1().unwrap(), before);
    }

    #[tokio::test]
    #[allow(
        clippy::too_many_lines,
        reason = "one actual batch proves treatment identity across both transports and the portable owner cut"
    )]
    async fn timed_experiment_inputs_survive_rest_mcp_retry_and_portable_verification() {
        let temp = tempfile::tempdir().expect("transport experiment root");
        let (handle, _host) = handle();
        let handle = handle
            .with_artifacts_dir(temp.path().join("artifacts"))
            .expect("isolated experiment artifacts");
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let input = json!({
            "experiment_id": "scheduled-transports",
            "variants": [{
                "variant_id": "food-treatment", "brain_family": "mlp",
                "config_overrides": {
                    "world_width": 40, "world_height": 40, "food_cell_size": 10,
                    "population_minimum": 2, "population_spawn_interval": 0
                },
                "interventions": [
                    {"tick": 0, "set": {"food_growth_rate": 0.05}},
                    {"tick": 1, "set": {"food_growth_rate": 0.02}}
                ]
            }],
            "seeds": [7], "ticks_per_run": 2, "max_concurrency": 1,
            "idempotency_key": "scheduled-transport-retry"
        });
        let request = serde_json::from_value::<ExperimentCreateRequest>(input.clone())
            .expect("typed timed treatment");
        let expected = request.variants[0].interventions.clone();
        let (status_code, Json(created)) =
            post_v1_experiments(State(state.clone()), HeaderMap::new(), Json(request))
                .await
                .expect("REST admits actual timed experiment");
        assert_eq!(status_code, StatusCode::CREATED);

        let mcp = mcp_http_test_state(handle.clone(), ServerBuilder::new("timed-experiment", "0"));
        let initialized = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "timed-experiment", "version": "0"}}}),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        let listed = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        )
        .await;
        let schema = &listed["result"]["tools"]
            .as_array()
            .expect("registered tools")
            .iter()
            .find(|tool| tool["name"] == "experiment_create")
            .expect("experiment tool")["inputSchema"];
        let patch_schema =
            &schema["properties"]["variants"]["items"]["properties"]["interventions"];
        assert_eq!(
            patch_schema["maxItems"],
            crate::experiment_runner::MAX_EXPERIMENT_INTERVENTIONS
        );
        assert_eq!(patch_schema["items"]["required"], json!(["tick", "set"]));
        assert_eq!(patch_schema["items"]["additionalProperties"], false);
        let openapi = serde_json::to_value(ApiDoc::openapi()).expect("OpenAPI");
        assert_eq!(
            openapi["components"]["schemas"]["ExperimentVariantDto"]["properties"]["interventions"]
                ["items"]["$ref"],
            "#/components/schemas/ScenarioInterventionV1"
        );

        let retry = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "experiment_create", "arguments": input}}),
        )
        .await;
        assert!(retry.get("error").is_none(), "{retry}");
        let retried: ExperimentBatchStatusDto = serde_json::from_str(
            retry["result"]["content"][0]["text"]
                .as_str()
                .expect("batch status"),
        )
        .expect("typed MCP retry response");
        assert_eq!(retried.experiment_id, created.experiment_id);
        assert_eq!(retried.plan_digest, created.plan_digest);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let completed = loop {
            let status = handle
                .get_experiment(&created.experiment_id)
                .expect("batch status");
            if status.status == "completed" {
                break status;
            }
            assert_ne!(status.status, "failed", "{status:?}");
            assert!(std::time::Instant::now() < deadline, "{status:?}");
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        };
        assert_eq!(completed.completed_runs, 1);
        let run = &completed.runs[0];
        let bundle_dir = Path::new(run.bundle_path.as_ref().expect("completed bundle"));
        let bundle: scriptbots_storage::RunBundleV1 = serde_json::from_slice(
            &std::fs::read(bundle_dir.join("bundle_manifest.json")).unwrap(),
        )
        .expect("portable manifest");
        let manifest: crate::RunManifestV3 = serde_json::from_str(&bundle.manifest.manifest_json)
            .expect("original launch and treatment declaration");
        assert_eq!(manifest.scenario.interventions, expected);
        let verified = crate::experiment_runner::verify_portable_run_bundle(bundle_dir)
            .expect("portable owner schedule and science verification")
            .final_state
            .expect("restored final science");
        assert_eq!(Some(&verified.scientific_digest), run.final_digest.as_ref());
        assert_eq!(verified.summary.tick, 2);

        let mut changed = input.clone();
        changed["variants"][0]["interventions"][0]["set"]["food_growth_rate"] = json!(0.04);
        let conflict = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {"name": "experiment_create", "arguments": changed}}),
        )
        .await;
        assert!(conflict.get("error").is_none(), "{conflict}");
        assert_eq!(conflict["result"]["isError"], true, "{conflict}");
        assert!(
            conflict["result"]["content"][0]["text"]
                .as_str()
                .expect("idempotency refusal")
                .contains("idempotency key reused with different payload"),
            "{conflict}"
        );

        let mut misspelled = input.clone();
        let variant = misspelled["variants"][0].as_object_mut().unwrap();
        let schedule = variant.remove("interventions").unwrap();
        variant.insert("interventons".to_owned(), schedule);
        assert!(serde_json::from_value::<ExperimentCreateRequest>(misspelled).is_err());

        let mut invalid = input;
        invalid["experiment_id"] = json!("invalid-schedule");
        invalid["idempotency_key"] = json!("invalid-schedule");
        invalid["variants"][0]["interventions"][1]["tick"] = json!(2);
        let refused = post_v1_experiments(
            State(state),
            HeaderMap::new(),
            Json(serde_json::from_value(invalid).unwrap()),
        )
        .await
        .expect_err("a patch at the completed horizon must fail before admission");
        assert_eq!(refused.status, StatusCode::BAD_REQUEST);
        assert!(
            !handle
                .artifacts_dir()
                .join("experiments/invalid-schedule")
                .exists()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial(experiment_failed_retry_http)]
    async fn experiment_failed_retry_http_and_mcp_preserve_saved_peers_and_generation() {
        let root = tempfile::tempdir().unwrap();
        let owner = test_host();
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Http {
                bind_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            },
            ..ControlServerConfig::default()
        })
        .unwrap();
        let rest_address = reservation.rest_address().unwrap();
        let mcp_address = reservation.mcp_http_address().unwrap();
        let (server, _) = reservation.launch(owner.port.clone(), false).unwrap();
        let handle = server.control_handle().unwrap();
        let live = handle.read_snapshot().unwrap();
        let client = reqwest::Client::new();
        let mcp_url = format!("http://{mcp_address}/mcp");
        let initialized: Value = client
            .post(&mcp_url)
            .json(&json!({
                "jsonrpc":"2.0", "id":1, "method":"initialize",
                "params":{"protocolVersion":"2024-11-05", "capabilities":{},
                    "clientInfo":{"name":"failed-retry-test", "version":"0"}}
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(initialized.get("error").is_none(), "{initialized}");

        for (experiment_id, via_mcp) in [("rest-retry", false), ("mcp-retry", true)] {
            let (handle, failed, completed) = crate::control::tests::failed_retry_catalog_fixture(
                handle.clone(),
                root.path(),
                experiment_id,
            );
            let directory = root.path().join("experiments").join(experiment_id);
            let state_file = directory.join("status.json");
            let original = std::fs::read(&state_file).unwrap();
            let peer_cut = directory.join(format!("{}.checkpoint", failed.runs[1].run_id));
            let peer_bytes = std::fs::read(&peer_cut).unwrap();
            let status_url = format!("http://{rest_address}/api/v1/experiments/{experiment_id}");
            let retry_url = format!("{status_url}/retry-failed");
            let mut unchanged_status = original.clone();
            for (index, (generation, admit)) in [
                (failed.generation + 1, false),
                (failed.generation, true),
                (failed.generation, false),
            ]
            .into_iter()
            .enumerate()
            {
                let request = if via_mcp {
                    client.post(&mcp_url).json(&json!({
                        "jsonrpc":"2.0", "id":index + 2, "method":"tools/call",
                        "params":{"name":"experiment_retry_failed", "arguments":{
                            "experiment_id":experiment_id, "expected_generation":generation
                        }}
                    }))
                } else {
                    client
                        .post(&retry_url)
                        .json(&json!({"expected_generation":generation}))
                };
                let response = request.send().await.unwrap();
                let code = response.status().as_u16();
                let body: Value = response.json().await.unwrap();
                if !admit {
                    assert_eq!(code, if via_mcp { 200 } else { 409 }, "{body}");
                    if via_mcp {
                        assert!(body.get("error").is_none(), "{body}");
                        assert_eq!(body["result"]["isError"], true, "{body}");
                    }
                    assert!(body.to_string().contains("generation changed"), "{body}");
                    assert_eq!(std::fs::read(&state_file).unwrap(), unchanged_status);
                    continue;
                }

                assert_eq!(code, 200, "{body}");
                let admitted: ExperimentBatchStatusDto = if via_mcp {
                    assert!(body.get("error").is_none(), "{body}");
                    assert_ne!(body["result"]["isError"], true, "{body}");
                    serde_json::from_str(body["result"]["content"][0]["text"].as_str().unwrap())
                        .unwrap()
                } else {
                    serde_json::from_value(body).unwrap()
                };
                assert!(admitted.generation > failed.generation);
                assert_eq!(admitted.failed_runs, 0);
                assert_eq!(admitted.runs[1].final_digest, completed[1].final_digest);
                let deadline = std::time::Instant::now() + Duration::from_secs(10);
                let final_status = loop {
                    let observed: ExperimentBatchStatusDto = client
                        .get(&status_url)
                        .send()
                        .await
                        .unwrap()
                        .error_for_status()
                        .unwrap()
                        .json()
                        .await
                        .unwrap();
                    if observed.status == "completed" {
                        break observed;
                    }
                    assert!(std::time::Instant::now() < deadline, "{observed:?}");
                    tokio::time::sleep(Duration::from_millis(10)).await;
                };
                assert_eq!(final_status.completed_runs, 2);
                for (observed, expected) in final_status.runs.iter().zip(&completed) {
                    assert_eq!(observed.total_ticks, expected.total_ticks);
                    assert_eq!(observed.final_digest, expected.final_digest);
                    assert_eq!(observed.bundle_path, expected.bundle_path);
                }
                assert_eq!(std::fs::read(&peer_cut).unwrap(), peer_bytes);
                assert_eq!(
                    std::fs::read(directory.join(format!(
                        "status.json.retries/generation-{:020}.json",
                        failed.generation
                    )))
                    .unwrap(),
                    original
                );
                unchanged_status = std::fs::read(&state_file).unwrap();
            }
            assert_eq!(handle.get_experiment(experiment_id).unwrap().failed_runs, 0);
        }
        let after = handle.read_snapshot().unwrap();
        assert_eq!(after.world, live.world);
        assert_eq!(after.revisions, live.revisions);
        assert_eq!(after.last_applied_command, live.last_applied_command);
        server.shutdown().unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial(experiment_failed_retry_http)]
    async fn experiment_failed_retry_http_requires_bounded_guarded_json_before_catalog_access() {
        let root = tempfile::tempdir().unwrap();
        let owner = test_host();
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        })
        .unwrap();
        let address = reservation.rest_address().unwrap();
        let (server, _) = reservation.launch(owner.port.clone(), false).unwrap();
        let handle = server
            .control_handle()
            .unwrap()
            .with_artifacts_dir(root.path().to_path_buf())
            .unwrap();
        let live = handle.read_snapshot().unwrap();
        let client = reqwest::Client::new();
        let url = format!("http://{address}/api/v1/experiments/not-created/retry-failed");
        for body in [
            "",
            " ",
            "null",
            "[]",
            "[0]",
            "{}",
            r#"{"expected_generation":null}"#,
            r#"{"expected_generation":"0"}"#,
            r#"{"expected_generation":-1}"#,
            r#"{"expected_generation":0.5}"#,
            r#"{"expected_generation":18446744073709551616}"#,
            r#"{"expected_generation":0,"force":true}"#,
            r#"{"expected_generation":0,"expected_generation":1}"#,
        ] {
            let refused = client
                .post(&url)
                .header("Content-Type", "application/json")
                .body(body)
                .send()
                .await
                .unwrap();
            assert_eq!(refused.status().as_u16(), 400, "{body}");
        }
        let valid = r#"{"expected_generation":0}"#;
        for (length, expected) in [(4096, 404), (4097, 413)] {
            let body = format!("{valid}{}", " ".repeat(length - valid.len()));
            let response = client
                .post(&url)
                .header("Content-Type", "application/json")
                .body(body)
                .send()
                .await
                .unwrap();
            assert_eq!(response.status().as_u16(), expected, "{length}");
        }
        let full_width = client
            .post(&url)
            .json(&json!({"expected_generation":u64::MAX}))
            .send()
            .await
            .unwrap();
        assert_eq!(full_width.status().as_u16(), 404);
        let wrong_type = client
            .post(&url)
            .header("Content-Type", "text/plain")
            .body(valid)
            .send()
            .await
            .unwrap();
        assert_eq!(wrong_type.status().as_u16(), 415);
        let stale_session = client
            .post(&url)
            .header(
                "X-ScriptBots-Session",
                handle.session_id().get().wrapping_add(1).to_string(),
            )
            .json(&json!({"expected_generation":0}))
            .send()
            .await
            .unwrap();
        assert_eq!(stale_session.status().as_u16(), 409);
        assert!(!root.path().join("experiments").exists());
        let after = handle.read_snapshot().unwrap();
        assert_eq!(after.world, live.world);
        assert_eq!(after.revisions, live.revisions);
        assert_eq!(after.last_applied_command, live.last_applied_command);
        server.shutdown().unwrap();
    }

    #[tokio::test]
    async fn experiment_failed_retry_mcp_rejects_missing_or_malformed_generation() {
        let root = tempfile::tempdir().unwrap();
        let (handle, _host) = handle();
        let handle = handle
            .with_artifacts_dir(root.path().to_path_buf())
            .unwrap();
        let live = handle.read_snapshot().unwrap();
        let tool = ControlTool {
            handle: handle.clone(),
            kind: ControlToolKind::ExperimentRetryFailed,
            name: "experiment_retry_failed".into(),
            description: "Retry failed runs".into(),
            schema: json!({"type":"object"}),
        };
        let runtime = mcp_context_test_runtime();
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let ctx = fastmcp_rust::McpContext::new(cx, 1);
        let mcp = experiment_comparison_mcp(handle.clone()).await;
        let mut cases = vec![
            json!(null),
            json!([]),
            json!(["missing", 0]),
            json!(false),
            json!({}),
            json!({"experiment_id":"missing"}),
            json!({"expected_generation":0}),
            json!({"experiment_id":7,"expected_generation":0}),
            json!({"experiment_id":"missing","expected_generation":0,"force":true}),
        ];
        for generation in [json!(null), json!("0"), json!(-1), json!(0.5), json!(1e100)] {
            cases.push(json!({"experiment_id":"missing","expected_generation":generation}));
        }
        for (index, arguments) in cases.into_iter().enumerate() {
            let direct = tool
                .call(&ctx, arguments.clone())
                .expect_err("strict retry tool input");
            assert_eq!(
                direct.code,
                McpErrorCode::InvalidParams,
                "{arguments}: {direct}"
            );
            assert!(!direct.message.contains("not found"), "{direct}");
            let response = map_policy_mcp_request(
                &mcp,
                json!({
                    "jsonrpc":"2.0", "id":index + 2, "method":"tools/call",
                    "params":{"name":"experiment_retry_failed", "arguments":arguments}
                }),
            )
            .await;
            if let Some(error) = response.get("error") {
                assert_eq!(
                    error["code"],
                    i32::from(McpErrorCode::InvalidParams),
                    "{response}"
                );
            } else {
                // JSON Schema can admit a mathematically integral JSON number
                // outside u64; the typed handler still refuses it explicitly.
                assert_eq!(response["result"]["isError"], true, "{response}");
                assert_eq!(response["result"]["content"][0]["text"], direct.message);
            }
        }
        assert!(!root.path().join("experiments").exists());
        let after = handle.read_snapshot().unwrap();
        assert_eq!(after.world, live.world);
        assert_eq!(after.revisions, live.revisions);
        assert_eq!(after.last_applied_command, live.last_applied_command);
    }

    async fn experiment_comparison_mcp(handle: ControlHandle) -> McpHttpState {
        let state = mcp_http_test_state(handle, ServerBuilder::new("experiment-comparison", "0"));
        let initialized = map_policy_mcp_request(
            &state,
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "experiment-comparison", "version": "0"}}}),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        state
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[allow(
        clippy::too_many_lines,
        reason = "one real server verifies REST/MCP inventory parity, downloaded bytes, session fencing and corrupt-source refusal"
    )]
    async fn experiment_run_artifacts_http_mcp_download_verified_files_without_companion_scan() {
        let root = tempfile::tempdir().unwrap();
        let owner = test_host();
        let runner = crate::control::tests::comparison_catalog_runner(
            root.path(),
            "download-transports",
            vec![7],
            0.0,
        );
        let status_path = runner.output_dir.join("status.json");
        let completed = runner.execute_batch(&status_path).unwrap();
        let run = &completed.runs[0];
        std::fs::write(
            Path::new(completed.runs[1].bundle_path.as_ref().unwrap()).join("exports/summary.csv"),
            b"broken companion\n",
        )
        .unwrap();
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Http {
                bind_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            },
            ..ControlServerConfig::default()
        })
        .unwrap();
        let rest_address = reservation.rest_address().unwrap();
        let mcp_address = reservation.mcp_http_address().unwrap();
        let (server, _) = reservation.launch(owner.port.clone(), false).unwrap();
        let handle = server
            .control_handle()
            .unwrap()
            .with_artifacts_dir(root.path().to_path_buf())
            .unwrap();
        let before = std::fs::read(&status_path).unwrap();
        let live = handle.read_snapshot().unwrap();
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .unwrap();
        let url = format!(
            "http://{rest_address}/api/v1/experiments/download-transports/runs/{}/artifacts",
            run.run_id,
        );
        let stale = handle.session_id().get().wrapping_add(1).to_string();
        assert_eq!(
            client
                .get(&url)
                .header(LAB_SESSION_HEADER, stale)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT,
        );
        let response = client
            .get(&url)
            .header(LAB_SESSION_HEADER, handle.session_id().get().to_string())
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let inventory: ExperimentRunArtifactsDto = response.json().await.unwrap();
        assert_eq!(inventory.run.run_id, run.run_id);
        assert_eq!(inventory.run.final_digest, run.final_digest);
        assert_eq!(inventory.plan_digest, completed.plan_digest);
        assert_eq!(inventory.status_generation, completed.generation);
        for artifact in &inventory.artifacts {
            let response = client
                .get(format!(
                    "http://{rest_address}/api/v1/artifacts/{}/download",
                    artifact.artifact_id,
                ))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = response.bytes().await.unwrap();
            assert_eq!(bytes.len() as u64, artifact.byte_size);
            assert_eq!(
                blake3::hash(&bytes).to_hex().to_string(),
                artifact.checksum_blake3
            );
        }
        let mcp_url = format!("http://{mcp_address}/mcp");
        let initialized: Value = client
            .post(&mcp_url)
            .json(&json!({
                "jsonrpc":"2.0", "id":1, "method":"initialize",
                "params":{"protocolVersion":"2024-11-05", "capabilities":{},
                    "clientInfo":{"name":"download-test", "version":"0"}}
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(initialized.get("error").is_none(), "{initialized}");
        let request = json!({
            "jsonrpc":"2.0", "id":2, "method":"tools/call",
            "params":{"name":"experiment_run_artifacts", "arguments":{
                "experiment_id":"download-transports", "run_id":run.run_id
            }}
        });
        let observed: Value = client
            .post(&mcp_url)
            .json(&request)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(observed.get("error").is_none(), "{observed}");
        assert_ne!(observed["result"]["isError"], true, "{observed}");
        let mcp_inventory: ExperimentRunArtifactsDto =
            serde_json::from_str(observed["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(
            serde_json::to_value(&mcp_inventory).unwrap(),
            serde_json::to_value(&inventory).unwrap(),
        );
        // Recheck the exact source on every discovery, including after a
        // successful response populated the artifact catalog.
        std::fs::write(
            Path::new(run.bundle_path.as_ref().unwrap()).join("exports/summary.csv"),
            b"changed selected endpoint\n",
        )
        .unwrap();
        assert_eq!(
            client.get(&url).send().await.unwrap().status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        let refused: Value = client
            .post(&mcp_url)
            .json(&request)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            refused["error"]["code"],
            i32::from(McpErrorCode::InternalError),
            "{refused}"
        );
        assert_eq!(std::fs::read(&status_path).unwrap(), before);
        let after = handle.read_snapshot().unwrap();
        assert_eq!(after.world, live.world);
        assert_eq!(after.revisions, live.revisions);
        assert_eq!(after.last_applied_command, live.last_applied_command);
        server.shutdown().unwrap();
    }

    #[tokio::test]
    async fn narrative_runs_mcp_rejects_malformed_arguments_before_storage_access() {
        let (handle, _host) = handle();
        let tool = ControlTool {
            handle,
            kind: ControlToolKind::NarrativeRuns,
            name: "narrative_runs".into(),
            description: "Discover stored runs".into(),
            schema: json!({"type": "object"}),
        };
        let runtime = mcp_context_test_runtime();
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let ctx = fastmcp_rust::McpContext::new(cx, 1);
        for arguments in [
            json!(null),
            json!([]),
            json!(false),
            json!({"limit": 0}),
            json!({"limit": 33}),
            json!({"limit": "16"}),
            json!({"cursor": "invalid"}),
            json!({"offset": 0}),
        ] {
            let error = tool.call(&ctx, arguments.clone()).unwrap_err();
            assert_eq!(
                error.code,
                McpErrorCode::InvalidParams,
                "{arguments}: {error}"
            );
            assert!(
                !error.message.contains("storage unavailable"),
                "{arguments}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn narrative_islands_mcp_rejects_malformed_scope_before_storage_access() {
        let (handle, _host) = handle();
        let tool = ControlTool {
            handle,
            kind: ControlToolKind::NarrativeIslands,
            name: "narrative_islands".into(),
            description: "Discover stored islands".into(),
            schema: json!({"type": "object"}),
        };
        let runtime = mcp_context_test_runtime();
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let ctx = fastmcp_rust::McpContext::new(cx, 1);
        for arguments in [
            json!(null),
            json!([]),
            json!(false),
            json!({"limit": 0}),
            json!({"limit": 65}),
            json!({"limit": "16"}),
            json!({"after_island_id": -1}),
            json!({"after_island_id": 4_294_967_296_u64}),
            json!({"run_id": "00000000000000000000000000000000"}),
            json!({"run_id": "wrong"}),
            json!({"offset": 0}),
        ] {
            let error = tool.call(&ctx, arguments.clone()).unwrap_err();
            assert_eq!(
                error.code,
                McpErrorCode::InvalidParams,
                "{arguments}: {error}"
            );
            assert!(
                !error.message.contains("storage unavailable"),
                "{arguments}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn experiment_run_artifacts_mcp_rejects_malformed_arguments_before_catalog_access() {
        let root = tempfile::tempdir().unwrap();
        let (handle, _host) = handle();
        let handle = handle
            .with_artifacts_dir(root.path().to_path_buf())
            .unwrap();
        let tool = ControlTool {
            handle: handle.clone(),
            kind: ControlToolKind::ExperimentRunArtifacts,
            name: "experiment_run_artifacts".into(),
            description: "Download completed results".into(),
            schema: json!({"type":"object"}),
        };
        let runtime = mcp_context_test_runtime();
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let ctx = fastmcp_rust::McpContext::new(cx, 1);
        for arguments in [
            json!(null),
            json!([]),
            json!(false),
            json!({}),
            json!({"experiment_id":"saved"}),
            json!({"experiment_id":7,"run_id":"saved-baseline-seed7"}),
            json!({"experiment_id":"saved","run_id":7}),
            json!({"experiment_id":"saved","run_id":"saved-baseline-seed7","unknown":true}),
            json!({"experiment_id":"../outside","run_id":"saved-baseline-seed7"}),
            json!({"experiment_id":"saved","run_id":"../outside"}),
            json!({"experiment_id":"saved","run_id":"x".repeat(129)}),
        ] {
            let error = tool.call(&ctx, arguments.clone()).unwrap_err();
            assert_eq!(
                error.code,
                McpErrorCode::InvalidParams,
                "{arguments}: {error}"
            );
            assert!(!error.message.contains("not found"), "{error}");
        }
        assert!(!root.path().join("experiments").exists());
    }

    #[tokio::test]
    #[serial(experiment_comparison_http)]
    async fn mcp_experiment_comparison_matches_rest_and_reverifies_saved_evidence() {
        let root = tempfile::tempdir().unwrap();
        let (handle, host) = handle();
        let handle = handle
            .with_artifacts_dir(root.path().to_path_buf())
            .unwrap();
        let runner = crate::control::tests::comparison_catalog_runner(
            root.path(),
            "mcp-comparison",
            vec![7],
            0.0,
        );
        let status_path = runner.output_dir.join("status.json");
        let completed = runner.execute_batch(&status_path).unwrap();
        assert_eq!(
            completed.completed_runs, completed.total_runs,
            "{completed:?}"
        );
        let saved_status = std::fs::read(&status_path).unwrap();
        let live_digest = host.port.scientific_digest_v1().unwrap();
        let live = handle.read_snapshot().unwrap();
        let mcp = experiment_comparison_mcp(handle.clone()).await;
        let arguments = json!({
            "experiment_id": "mcp-comparison", "baseline_variant": "baseline",
            "challenger_variant": "challenger", "metric": "total_food"
        });
        let response = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc":"2.0", "id":2, "method":"tools/call",
                "params":{"name":"experiment_compare", "arguments":arguments}}),
        )
        .await;
        assert!(response.get("error").is_none(), "{response}");
        assert_ne!(response["result"]["isError"], true, "{response}");
        let observed: ExperimentComparisonDto =
            serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert!(observed.mean_difference > 0.0, "{observed:?}");
        assert_eq!(observed.matched_seeds, [7]);
        assert!(observed.descriptive_only);
        assert_eq!(observed.p_value, None);
        assert_eq!(observed.ci_95, None);
        assert_eq!(observed.plan_digest, completed.plan_digest);
        assert_eq!(observed.status_generation, completed.generation);
        assert_eq!(observed.endpoint_tick, runner.max_ticks);
        let Json(rest) = post_v1_experiment_compare(
            State(ApiState {
                handle: handle.clone(),
                scenario: None,
                presented_frame: empty_presented_frame(),
            }),
            axum::extract::Path("mcp-comparison".to_owned()),
            Json(ExperimentComparisonRequest {
                baseline_variant: "baseline".into(),
                challenger_variant: "challenger".into(),
                metric: "total_food".into(),
            }),
        )
        .await
        .unwrap();
        assert_eq!(rest, observed);

        let family_arguments = json!({
            "experiment_id": "mcp-comparison", "baseline_variant": "baseline",
            "challenger_variants": ["challenger"], "metrics": ["total_food", "alive_agents"]
        });
        let family_response = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc":"2.0", "id":4, "method":"tools/call",
                "params":{"name":"experiment_compare_family", "arguments":family_arguments}}),
        )
        .await;
        assert!(family_response.get("error").is_none(), "{family_response}");
        assert_ne!(
            family_response["result"]["isError"], true,
            "{family_response}"
        );
        let family: ExperimentComparisonFamilyDto = serde_json::from_str(
            family_response["result"]["content"][0]["text"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(family.comparisons.len(), 2);
        assert_eq!(family.comparisons[0], observed);
        assert_eq!(family.metrics, ["total_food", "alive_agents"]);
        assert_eq!(family.inference, None);
        assert_eq!(family.matched_seeds, [7]);
        let Json(rest_family) = post_v1_experiment_compare_family(
            State(ApiState {
                handle: handle.clone(),
                scenario: None,
                presented_frame: empty_presented_frame(),
            }),
            axum::extract::Path("mcp-comparison".to_owned()),
            Json(ExperimentComparisonFamilyRequest {
                baseline_variant: "baseline".into(),
                challenger_variants: vec!["challenger".into()],
                metrics: vec!["total_food".into(), "alive_agents".into()],
            }),
        )
        .await
        .unwrap();
        assert_eq!(rest_family, family);

        // A second request must inspect the retained bytes again, rather than
        // returning an earlier successful analysis from the catalog cache.
        let bundle = Path::new(completed.runs[0].bundle_path.as_ref().unwrap());
        std::fs::write(bundle.join("exports/summary.csv"), b"corrupted endpoint\n").unwrap();
        let refused = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc":"2.0", "id":3, "method":"tools/call",
                "params":{"name":"experiment_compare", "arguments":arguments}}),
        )
        .await;
        assert_eq!(
            refused["error"]["code"],
            i32::from(McpErrorCode::InternalError),
            "{refused}"
        );
        let family_refused = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc":"2.0", "id":5, "method":"tools/call",
                "params":{"name":"experiment_compare_family", "arguments":family_arguments}}),
        )
        .await;
        assert_eq!(
            family_refused["error"]["code"],
            i32::from(McpErrorCode::InternalError),
            "{family_refused}"
        );
        assert_eq!(std::fs::read(&status_path).unwrap(), saved_status);
        assert_eq!(host.port.scientific_digest_v1().unwrap(), live_digest);
        let after = handle.read_snapshot().unwrap();
        assert_eq!(after.world, live.world);
        assert_eq!(after.revisions, live.revisions);
        assert_eq!(after.last_applied_command, live.last_applied_command);
    }

    #[tokio::test]
    async fn mcp_experiment_family_rejects_invalid_selection_before_catalog_access() {
        let root = tempfile::tempdir().unwrap();
        let (handle, host) = handle();
        let handle = handle
            .with_artifacts_dir(root.path().to_path_buf())
            .unwrap();
        let live = handle.read_snapshot().unwrap();
        let tool = ControlTool {
            handle: handle.clone(),
            kind: ControlToolKind::ExperimentCompareFamily,
            name: "experiment_compare_family".into(),
            description: "Compare completed experiment cohorts".into(),
            schema: json!({"type":"object"}),
        };
        let runtime = mcp_context_test_runtime();
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let ctx = fastmcp_rust::McpContext::new(cx, 1);
        let valid = json!({
            "experiment_id":"missing", "baseline_variant":"baseline",
            "challenger_variants":["challenger"], "metrics":["alive_agents"]
        });
        let mut cases = vec![json!(null), json!([]), json!(false)];
        for field in [
            "experiment_id",
            "baseline_variant",
            "challenger_variants",
            "metrics",
        ] {
            let mut missing = valid.clone();
            missing.as_object_mut().unwrap().remove(field);
            cases.push(missing);
            let mut wrong_type = valid.clone();
            wrong_type[field] = json!(7);
            cases.push(wrong_type);
        }
        for (field, value) in [
            ("experiment_id", json!("../outside")),
            ("baseline_variant", json!("")),
            ("challenger_variants", json!([])),
            ("challenger_variants", json!(["baseline"])),
            ("challenger_variants", json!(["challenger", "challenger"])),
            ("challenger_variants", json!(["../outside"])),
            (
                "challenger_variants",
                json!(["a", "b", "c", "d", "e", "f", "g", "h"]),
            ),
            ("metrics", json!([])),
            ("metrics", json!(["fitness"])),
            ("metrics", json!(["alive_agents", "alive_agents"])),
            ("unexpected", json!(true)),
        ] {
            let mut invalid = valid.clone();
            invalid[field] = value;
            cases.push(invalid);
        }
        for arguments in cases {
            let error = tool.call(&ctx, arguments.clone()).unwrap_err();
            assert_eq!(
                error.code,
                McpErrorCode::InvalidParams,
                "{arguments}: {error}"
            );
            assert!(!error.message.contains("not found"), "{error}");
        }
        assert!(!root.path().join("experiments").exists());
        let after = host.handle().read_snapshot().unwrap();
        assert_eq!(after.world, live.world);
        assert_eq!(after.revisions, live.revisions);
        assert_eq!(after.last_applied_command, live.last_applied_command);
    }

    #[tokio::test]
    async fn mcp_experiment_comparison_rejects_malformed_arguments_before_analysis() {
        let root = tempfile::tempdir().unwrap();
        let (handle, host) = handle();
        let handle = handle
            .with_artifacts_dir(root.path().to_path_buf())
            .unwrap();
        let live = handle.read_snapshot().unwrap();
        let tool = ControlTool {
            handle: handle.clone(),
            kind: ControlToolKind::ExperimentCompare,
            name: "experiment_compare".into(),
            description: "Compare endpoints".into(),
            schema: json!({"type":"object"}),
        };
        let runtime = mcp_context_test_runtime();
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let ctx = fastmcp_rust::McpContext::new(cx, 1);
        let mcp = experiment_comparison_mcp(handle.clone()).await;
        let valid = json!({
            "experiment_id": "missing", "baseline_variant": "baseline",
            "challenger_variant": "challenger", "metric": "alive_agents"
        });
        let mut cases = vec![json!(null), json!([]), json!(false), json!("compare")];
        for field in [
            "experiment_id",
            "baseline_variant",
            "challenger_variant",
            "metric",
        ] {
            let mut missing = valid.clone();
            missing.as_object_mut().unwrap().remove(field);
            cases.push(missing);
            let mut wrong_type = valid.clone();
            wrong_type[field] = json!(7);
            cases.push(wrong_type);
        }
        let mut unknown = valid.clone();
        unknown["metirc"] = json!("alive_agents");
        cases.push(unknown);
        for (field, value) in [
            ("experiment_id", "../outside".to_owned()),
            ("baseline_variant", String::new()),
            ("challenger_variant", "baseline".to_owned()),
            ("metric", "fitness".to_owned()),
            (
                "experiment_id",
                "x".repeat(crate::experiment_runner::MAX_RUN_COMPONENT_BYTES + 1),
            ),
        ] {
            let mut invalid = valid.clone();
            invalid[field] = json!(value);
            cases.push(invalid);
        }
        for (index, arguments) in cases.into_iter().enumerate() {
            let direct = tool
                .call(&ctx, arguments.clone())
                .expect_err("strict direct tool input");
            assert_eq!(
                direct.code,
                McpErrorCode::InvalidParams,
                "{arguments}: {direct}"
            );
            assert!(
                !direct.message.contains("not found"),
                "validation must precede catalog access: {direct}"
            );
            let response = map_policy_mcp_request(
                &mcp,
                json!({"jsonrpc":"2.0", "id":index + 2, "method":"tools/call",
                    "params":{"name":"experiment_compare", "arguments":arguments}}),
            )
            .await;
            if arguments["experiment_id"] == "../outside"
                || arguments["challenger_variant"] == "baseline"
            {
                // These shapes satisfy JSON Schema; the shared service rejects
                // their semantics. FastMCP returns handler refusals as tool
                // results, while schema refusals are protocol InvalidParams.
                assert!(response.get("error").is_none(), "{arguments}: {response}");
                assert_eq!(
                    response["result"]["isError"], true,
                    "{arguments}: {response}"
                );
                assert_eq!(response["result"]["content"][0]["text"], direct.message);
            } else {
                assert_eq!(
                    response["error"]["code"],
                    i32::from(McpErrorCode::InvalidParams),
                    "{arguments}: {response}"
                );
            }
        }
        assert!(!root.path().join("experiments").exists());
        let after = host.handle().read_snapshot().unwrap();
        assert_eq!(after.world, live.world);
        assert_eq!(after.revisions, live.revisions);
        assert_eq!(after.last_applied_command, live.last_applied_command);
    }

    #[tokio::test]
    async fn rest_patch_rejects_non_finite_value_with_field_path_before_admission() {
        let (handle, receiver) = handle();
        let state = ApiState {
            handle,
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let result = patch_config(
            State(state.clone()),
            Json(ConfigPatchRequest {
                patch: json!({"food_growth_rate": "NaN"}),
            }),
        )
        .await;
        assert!(result.is_err(), "REST patch accepted non-finite input");
        let Err(error) = result else {
            return;
        };
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(
            error.message.contains("food_growth_rate"),
            "REST error did not identify field: {}",
            error.message
        );
        assert!(
            receiver
                .handle()
                .read_snapshot()
                .expect("snapshot")
                .last_applied_command
                .is_none()
        );
    }

    async fn map_policy_mcp_request(state: &McpHttpState, request: Value) -> Value {
        let response = handle_mcp_http_request(
            State(state.clone()),
            Json(serde_json::from_value(request).expect("MCP request")),
        )
        .await;
        let bytes = axum::body::to_bytes(response.into_body(), 65_536)
            .await
            .expect("MCP response body");
        serde_json::from_slice(&bytes).expect("MCP response JSON")
    }

    fn assert_mcp_handler_refusal(response: &Value, diagnostic: &str) {
        // FastMCP 0.10 returns schema errors as JSON-RPC errors, but an
        // executed handler's business refusal as a marked tool result.
        let matches = |value: &Value| {
            value.get("error").is_none()
                && value["result"]["isError"] == true
                && value["result"]["content"][0]["text"].as_str() == Some(diagnostic)
        };
        assert!(matches(response), "{response}");
        let mut unmarked = response.clone();
        unmarked["result"]["isError"] = json!(false);
        assert!(!matches(&unmarked), "an unmarked refusal is not an error");
        let mut unrelated = response.clone();
        unrelated["result"]["content"][0]["text"] = json!("unrelated failure");
        assert!(
            !matches(&unrelated),
            "the refusal must name its actual cause"
        );
    }

    #[tokio::test]
    async fn map_generate_rest_and_mcp_use_sample_and_refuse_invalid_inputs() {
        use scriptbots_core::{MapArtifact, MapGeneratorKind, SamplePatternSpec, TerrainKind};

        let (handle, _host) = handle();
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let sample = SamplePatternSpec {
            sample_id: "sand_transport_v1".into(),
            sample_width: 2,
            sample_height: 2,
            pattern_size: 2,
            sample_tiles: vec![TerrainKind::Sand; 4],
            all_orientations: true,
            periodic: true,
        };
        let request =
            json!({"width": 8, "height": 8, "cell_size": 16, "seed": 42, "sample": sample});
        let mut headers = HeaderMap::new();
        headers.insert(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static("application/json"),
        );
        let before = handle.read_snapshot().expect("before generation");
        let Json(rest) = post_map_generate(
            State(state.clone()),
            headers.clone(),
            axum::body::Bytes::from(serde_json::to_vec(&request).expect("request bytes")),
        )
        .await
        .expect("REST sample generation");
        let rest: MapArtifact = serde_json::from_value(rest).expect("REST map artifact");
        assert_eq!(rest.metadata().generator, MapGeneratorKind::SampleBased);
        assert_eq!(rest.metadata().tileset_id, sample.sample_id);
        assert_eq!(
            rest.metadata().tileset_hash,
            scriptbots_core::compute_sample_hash(&sample)
        );
        assert!(
            rest.terrain()
                .tiles()
                .iter()
                .all(|tile| tile.kind == TerrainKind::Sand)
        );

        let mcp = mcp_http_test_state(handle.clone(), ServerBuilder::new("sample-map", "0"));
        let initialized = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "sample-map", "version": "0"}}}),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        let generated = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "map_generate", "arguments": request}}),
        )
        .await;
        assert!(generated.get("error").is_none(), "{generated}");
        let artifact: MapArtifact = serde_json::from_str(
            generated["result"]["content"][0]["text"]
                .as_str()
                .expect("MCP artifact text"),
        )
        .expect("MCP map artifact");
        assert_eq!(
            artifact.scientific_content_hash(),
            rest.scientific_content_hash()
        );

        let grass = SamplePatternSpec {
            sample_tiles: vec![TerrainKind::Grass; sample.sample_tiles.len()],
            ..sample.clone()
        };
        let mut grass_request = request.clone();
        grass_request["sample"] = serde_json::to_value(grass).expect("changed exemplar");
        let Json(changed) = post_map_generate(
            State(state.clone()),
            headers.clone(),
            axum::body::Bytes::from(
                serde_json::to_vec(&grass_request).expect("changed sample bytes"),
            ),
        )
        .await
        .expect("changed exemplar generation");
        let changed: MapArtifact = serde_json::from_value(changed).expect("changed artifact");
        assert!(
            changed
                .terrain()
                .tiles()
                .iter()
                .all(|tile| tile.kind == TerrainKind::Grass)
        );
        assert_ne!(
            changed.metadata().tileset_hash,
            rest.metadata().tileset_hash
        );

        // FastMCP rejects schema violations before dispatch with InvalidParams;
        // handler refusals become CallToolResult { isError: true }. Check the
        // expected phase and cause, rather than treating any error as sufficient.
        let matches_rejection = |response: &Value, protocol_error: bool, diagnostic: &str| {
            if protocol_error {
                response.get("result").is_none()
                    && response["error"]["code"] == i32::from(McpErrorCode::InvalidParams)
                    && response["error"]["message"]
                        .as_str()
                        .is_some_and(|message| {
                            message.starts_with("Input validation failed:")
                                && message.contains(diagnostic)
                        })
            } else {
                response.get("error").is_none()
                    && response["result"]["isError"] == true
                    && response["result"]["content"][0]["text"]
                        .as_str()
                        .is_some_and(|message| message.contains(diagnostic))
            }
        };
        let invalid = [
            (
                json!({"width": 4_294_967_296_u64}),
                false,
                "invalid map generate request payload",
            ),
            (json!({"width": "8"}), true, "width"),
            (
                json!({"tileset": {"unknown": true}}),
                false,
                "invalid tileset specification",
            ),
            (
                json!({"sample": {"sample_width": 2}}),
                false,
                "invalid sample specification",
            ),
            (
                json!({"sample": sample, "tileset": {}}),
                false,
                "mutually exclusive",
            ),
            (
                json!({"sample": SamplePatternSpec { periodic: false, ..sample.clone() }}),
                false,
                "non-periodic",
            ),
            (
                json!({"width": 65_537, "height": 1, "sample": sample}),
                false,
                "output cells",
            ),
            (json!({"unknown": true}), true, "unknown"),
        ];
        for (arguments, protocol_error, diagnostic) in invalid {
            assert!(
                !matches_rejection(&generated, protocol_error, diagnostic),
                "a real successful map must fail the rejection guard"
            );
            let error = post_map_generate(
                State(state.clone()),
                headers.clone(),
                axum::body::Bytes::from(
                    serde_json::to_vec(&arguments).expect("invalid request bytes"),
                ),
            )
            .await
            .expect_err("REST must refuse invalid generator inputs");
            assert_eq!(error.status, StatusCode::BAD_REQUEST, "{}", error.message);
            let result = map_policy_mcp_request(
                &mcp,
                json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "map_generate", "arguments": arguments}}),
            )
            .await;
            let rejection_matches = matches_rejection(&result, protocol_error, diagnostic);
            assert!(rejection_matches, "{result}");

            println!(
                "{}",
                json!({
                    "schema": "scriptbots.map-generate.rejection-oracle.v1",
                    "arguments": arguments,
                    "observed_protocol_error": result.get("error").is_some(),
                    "old_code_assertion_passes": result["error"]["code"]
                        == i32::from(McpErrorCode::InvalidParams),
                    "rejection_matches": rejection_matches,
                })
            );

            let mut missing_error = result.clone();
            let mut wrong_cause = result.clone();
            if protocol_error {
                missing_error["error"]["code"] = Value::Null;
                wrong_cause["error"]["message"] = json!("unrelated failure");
            } else {
                missing_error["result"]["isError"] = json!(false);
                wrong_cause["result"]["content"][0]["text"] = json!("unrelated failure");
            }
            assert!(!matches_rejection(
                &missing_error,
                protocol_error,
                diagnostic
            ));
            assert!(!matches_rejection(&wrong_cause, protocol_error, diagnostic));
        }
        let after = handle.read_snapshot().expect("after generation");
        assert_eq!(before.world.tick, after.world.tick);
        assert_eq!(before.last_applied_command, after.last_applied_command);
    }

    #[tokio::test]
    async fn map_generate_omitted_dimensions_use_live_terrain_without_fixed_schema_defaults() {
        use scriptbots_core::MapArtifact;

        let host = crate::control::tests::TestHost::spawn(
            WorldState::new(ScriptBotsConfig {
                world_width: 48,
                world_height: 32,
                food_cell_size: 16,
                rng_seed: Some(42),
                population_minimum: 0,
                population_spawn_interval: 0,
                persistence_interval: 0,
                ..ScriptBotsConfig::default()
            })
            .expect("custom world"),
        );
        let handle = host.handle();
        let before = handle.read_snapshot().expect("live terrain");
        let dimensions = (
            before.layers.terrain.width,
            before.layers.terrain.height,
            before.layers.terrain.cell_size,
        );
        assert_ne!(dimensions, (100, 100, 50));
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let bytes = axum::body::Bytes::new();
        let Json(value) = post_map_generate(State(state), HeaderMap::new(), bytes)
            .await
            .expect("default map generation");
        let artifact: MapArtifact = serde_json::from_value(value).expect("default artifact");
        assert_eq!(
            (
                artifact.terrain().width(),
                artifact.terrain().height(),
                artifact.terrain().cell_size(),
            ),
            dimensions
        );

        let mcp = mcp_http_test_state(handle.clone(), ServerBuilder::new("default-map", "0"));
        let initialized = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "default-map", "version": "0"}}}),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        let generated = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "map_generate", "arguments": {}}}),
        )
        .await;
        assert!(generated.get("error").is_none(), "{generated}");
        let mcp_artifact: MapArtifact = serde_json::from_str(
            generated["result"]["content"][0]["text"]
                .as_str()
                .expect("default MCP artifact text"),
        )
        .expect("default MCP artifact");
        assert_eq!(
            mcp_artifact.scientific_content_hash(),
            artifact.scientific_content_hash()
        );

        let spec = serde_json::to_value(ApiDoc::openapi()).expect("OpenAPI document");
        let properties = spec["components"]["schemas"]["MapGenerateRequestBody"]["properties"]
            .as_object()
            .expect("published generator properties");
        for name in ["width", "height", "cell_size"] {
            let property = properties.get(name).expect("dimension property");
            assert!(property.get("default").is_none(), "{name}: {property}");
            assert!(
                property["description"]
                    .as_str()
                    .expect("default policy description")
                    .contains("live terrain"),
                "{name}: {property}"
            );
        }
        let after = handle.read_snapshot().expect("after default generation");
        assert_eq!(after.world.tick, before.world.tick);
        assert_eq!(after.last_applied_command, before.last_applied_command);
    }

    #[tokio::test]
    async fn map_apply_rest_culling_retires_agents_only_after_recorded_tick() {
        let (host, artifact) = map_culling_transport_fixture();
        let handle = host.handle();
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let request: MapApplyRequestBody = serde_json::from_value(json!({
            "artifact": artifact, "existing_agent_policy": "cull_incompatible",
        }))
        .expect("typed culling request");
        let before = handle.read_snapshot().unwrap();
        let Json(genesis) = post_map_apply(
            State(state.clone()),
            HeaderMap::new(),
            Json(request.clone()),
        )
        .await
        .expect("admit genesis request");
        assert_eq!(
            host.wait_finished(&genesis.command_id).application_state,
            "failed"
        );
        let refused = handle.read_snapshot().unwrap();
        assert_eq!(refused.world.agents, before.world.agents);
        assert_eq!(refused.layers.terrain, before.layers.terrain);
        assert_eq!(refused.world.tick, before.world.tick);
        assert_eq!(refused.revisions, before.revisions);
        assert_eq!(refused.last_applied_command, before.last_applied_command);
        let step = handle.step().expect("recorded step");
        host.wait_applied(&step);
        let open = handle.read_snapshot().unwrap();
        assert_eq!(open.world.agents.len(), 1);
        let Json(culled) = post_map_apply(State(state), HeaderMap::new(), Json(request))
            .await
            .expect("admit open-cut request");
        assert!(host.wait_applied(&culled).rejection_reason.is_none());
        let after = handle.read_snapshot().unwrap();
        assert_eq!(after.world.agents.len(), 0);
        assert_eq!(after.world.tick, open.world.tick);
        assert_eq!(
            after.revisions.scientific.get(),
            open.revisions.scientific.get() + 1
        );
        assert!(
            after
                .layers
                .terrain
                .tiles
                .iter()
                .all(|tile| tile.kind == scriptbots_core::TerrainKind::DeepWater)
        );
    }

    fn map_culling_transport_fixture() -> (
        crate::control::tests::TestHost,
        scriptbots_core::MapArtifact,
    ) {
        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 48,
            world_height: 48,
            food_cell_size: 16,
            rng_seed: Some(123),
            closed: true,
            population_spawn_interval: 0,
            reproduction_energy_threshold: f32::MAX,
            persistence_interval: 3,
            ..ScriptBotsConfig::default()
        })
        .expect("recorded culling world");
        world
            .try_spawn_agent(scriptbots_core::AgentData::default())
            .expect("founder");
        let host = crate::control::tests::TestHost::spawn(world);
        let generated = host
            .handle()
            .generate_map(3, 3, Some(16), 42, None)
            .expect("map");
        let mut tiles = generated.terrain().tiles().to_vec();
        for tile in &mut tiles {
            tile.kind = scriptbots_core::TerrainKind::DeepWater;
        }
        let artifact = scriptbots_core::MapArtifact::new(
            scriptbots_core::TerrainLayer::from_tiles(3, 3, 16, tiles).unwrap(),
            None,
            None,
            None,
            None,
            generated.metadata().clone(),
        )
        .expect("all-water artifact");
        (host, artifact)
    }

    #[tokio::test]
    async fn map_apply_mcp_culling_and_schema_use_the_typed_policy() {
        let (host, artifact) = map_culling_transport_fixture();
        let handle = host.handle();
        host.wait_applied(&handle.step().expect("recorded step"));
        let before = handle.read_snapshot().unwrap();
        assert_eq!(before.world.agents.len(), 1);
        let mcp = mcp_http_test_state(handle.clone(), ServerBuilder::new("map-culling", "0"));
        let initialized = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "map-culling", "version": "0"}},
            }),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        let roster = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        )
        .await;
        let schema = &roster["result"]["tools"]
            .as_array()
            .expect("actual roster")
            .iter()
            .find(|tool| tool["name"] == "map_apply")
            .expect("map tool")["inputSchema"];
        let policies = json!(<MapApplyAgentPolicy as clap::ValueEnum>::value_variants());
        assert_eq!(
            schema["properties"]["existing_agent_policy"]["enum"],
            policies
        );
        let openapi = serde_json::to_value(ApiDoc::openapi()).unwrap();
        assert_eq!(
            openapi["components"]["schemas"]["MapApplyAgentPolicy"]["enum"],
            policies
        );
        for (index, invalid) in [
            json!(true),
            json!("unknown"),
            json!(null),
            json!({}),
            json!([]),
        ]
        .into_iter()
        .enumerate()
        {
            let request = json!({"artifact": artifact, "existing_agent_policy": invalid});
            assert!(serde_json::from_value::<MapApplyRequestBody>(request.clone()).is_err());
            let response = map_policy_mcp_request(
                &mcp,
                json!({
                    "jsonrpc": "2.0", "id": index + 3, "method": "tools/call",
                    "params": {"name": "map_apply", "arguments": request},
                }),
            )
            .await;
            assert_eq!(
                response["error"]["code"],
                i32::from(McpErrorCode::InvalidParams),
                "{response}"
            );
        }
        let unchanged = handle.read_snapshot().unwrap();
        assert_eq!(unchanged.world.agents, before.world.agents);
        assert_eq!(unchanged.layers.terrain, before.layers.terrain);
        assert_eq!(unchanged.revisions, before.revisions);
        assert_eq!(unchanged.last_applied_command, before.last_applied_command);
        let response = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 99, "method": "tools/call",
                "params": {"name": "map_apply", "arguments": {"artifact": artifact,
                    "existing_agent_policy": "cull_incompatible"}},
            }),
        )
        .await;
        assert!(response.get("error").is_none(), "{response}");
        let receipt: CommandStatusDto = serde_json::from_str(
            response["result"]["content"][0]["text"]
                .as_str()
                .expect("receipt text"),
        )
        .expect("actual owner receipt");
        host.wait_applied(&receipt);
        let after = handle.read_snapshot().unwrap();
        assert_eq!(after.world.agents.len(), 0);
        assert_eq!(after.world.tick, before.world.tick);
        assert_eq!(
            after.revisions.scientific.get(),
            before.revisions.scientific.get() + 1
        );
    }

    #[tokio::test]
    async fn map_apply_rest_and_mcp_dispatch_preserve_placement_and_owner_results() {
        use scriptbots_core::{AgentData, MapArtifact, Position, TerrainKind, TerrainLayer};

        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 48,
            world_height: 48,
            food_cell_size: 16,
            rng_seed: Some(123),
            population_minimum: 0,
            population_spawn_interval: 0,
            persistence_interval: 0,
            ..ScriptBotsConfig::default()
        })
        .expect("world");
        world
            .try_spawn_agent(AgentData {
                position: Position::new(1.0, 24.0),
                ..AgentData::default()
            })
            .expect("agent");
        let host = crate::control::tests::TestHost::spawn(world);
        let handle = host.handle();
        let generated = handle.generate_map(3, 3, Some(16), 123, None).expect("map");
        let artifact = |safe: &[usize]| {
            let mut tiles = generated.terrain().tiles().to_vec();
            for tile in &mut tiles {
                tile.kind = TerrainKind::DeepWater;
            }
            for &index in safe {
                tiles[index].kind = TerrainKind::Grass;
            }
            MapArtifact::new(
                TerrainLayer::from_tiles(3, 3, 16, tiles).expect("terrain"),
                None,
                None,
                None,
                None,
                generated.metadata().clone(),
            )
            .expect("artifact")
        };
        let safe = artifact(&[4, 5]);
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let request = serde_json::from_value(json!({"artifact": safe})).expect("default policy");
        let Json(retained) = post_map_apply(State(state.clone()), HeaderMap::new(), Json(request))
            .await
            .expect("REST map admission");
        host.wait_applied(&retained);
        let before = handle.read_snapshot().expect("retained snapshot");
        assert_eq!(before.world.agents[0].position, [1.0, 24.0]);
        let mcp = mcp_http_test_state(handle.clone(), ServerBuilder::new("map-policy", "0"));
        let initialized = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "map-policy", "version": "0"}}
            }),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        let invalid = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "map_apply", "arguments": {"artifact": safe,
                    "existing_agent_policy": true}}
            }),
        )
        .await;
        assert_eq!(
            invalid["error"]["code"],
            i32::from(McpErrorCode::InvalidParams)
        );
        let result = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "map_apply", "arguments": {"artifact": safe,
                    "existing_agent_policy": "reposition_to_safe_tile"}}
            }),
        )
        .await;
        assert!(result.get("error").is_none(), "{result}");
        let moved: CommandStatusDto = serde_json::from_str(
            result["result"]["content"][0]["text"]
                .as_str()
                .expect("receipt text"),
        )
        .expect("owner receipt");
        assert_eq!(
            moved.admission_sequence,
            retained.admission_sequence.map(|seq| seq + 1)
        );
        host.wait_applied(&moved);
        let placed = handle.read_snapshot().expect("placed snapshot");
        assert_eq!(placed.world.agents[0].position, [40.0, 24.0]);
        assert_eq!(placed.world.tick, before.world.tick);
        assert!(placed.revisions.scientific > before.revisions.scientific);
        let Json(failed) = post_map_apply(
            State(state),
            HeaderMap::new(),
            Json(MapApplyRequestBody {
                artifact: serde_json::to_value(artifact(&[])).expect("all-water map"),
                existing_agent_policy: MapApplyAgentPolicy::RepositionToSafeTile,
                expected_scientific_revision: None,
                idempotency_key: None,
            }),
        )
        .await
        .expect("admit impossible placement");
        assert_eq!(
            host.wait_finished(&failed.command_id).application_state,
            "failed"
        );
        let after = handle.read_snapshot().expect("refused snapshot");
        assert_eq!(after.world.agents, placed.world.agents);
        assert_eq!(after.layers.terrain, placed.layers.terrain);
        assert_eq!(after.revisions.scientific, placed.revisions.scientific);
    }

    #[tokio::test]
    async fn map_apply_rest_and_mcp_guard_the_observed_scientific_revision() {
        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 48,
            world_height: 48,
            food_cell_size: 16,
            rng_seed: Some(123),
            population_minimum: 0,
            population_spawn_interval: 0,
            persistence_interval: 0,
            ..ScriptBotsConfig::default()
        })
        .expect("world");
        world
            .try_spawn_agent(scriptbots_core::AgentData {
                position: scriptbots_core::Position::new(8.0, 24.0),
                ..scriptbots_core::AgentData::default()
            })
            .expect("agent");
        let host = crate::control::tests::TestHost::spawn(world);
        let handle = host.handle();
        let generated = handle.generate_map(3, 3, Some(16), 42, None).expect("map");
        let artifact = |kind| {
            let mut tiles = generated.terrain().tiles().to_vec();
            for tile in &mut tiles {
                tile.kind = kind;
            }
            scriptbots_core::MapArtifact::new(
                scriptbots_core::TerrainLayer::from_tiles(3, 3, 16, tiles).expect("terrain"),
                None,
                None,
                None,
                None,
                generated.metadata().clone(),
            )
            .expect("artifact")
        };
        let sand = artifact(scriptbots_core::TerrainKind::Sand);
        let grass = artifact(scriptbots_core::TerrainKind::Grass);
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let Json(observed) = get_status(State(state.clone())).await.expect("REST status");
        let request = serde_json::from_value(json!({"artifact": sand,
            "expected_scientific_revision": observed.scientific_revision}))
        .expect("REST request");
        let Json(first) = post_map_apply(State(state.clone()), HeaderMap::new(), Json(request))
            .await
            .expect("guarded REST admission");
        host.wait_applied(&first);
        let before = handle.read_snapshot().expect("applied REST map");
        assert_eq!(before.world.agents.len(), 1);
        assert_eq!(
            before.layers.terrain.tiles.len(),
            sand.terrain().tiles().len()
        );
        assert!(
            before
                .layers
                .terrain
                .tiles
                .iter()
                .all(|tile| tile.kind == scriptbots_core::TerrainKind::Sand)
        );
        assert!(before.revisions.scientific.get() > observed.scientific_revision);
        let mcp = mcp_http_test_state(handle.clone(), ServerBuilder::new("map-revision", "0"));
        let initialized = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "map-revision", "version": "0"}}
            }),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        let stale = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "map_apply", "arguments": {"artifact": grass,
                    "expected_scientific_revision": observed.scientific_revision}}
            }),
        )
        .await;
        assert!(stale.get("error").is_none(), "{stale}");
        let stale: CommandStatusDto = serde_json::from_str(
            stale["result"]["content"][0]["text"]
                .as_str()
                .expect("stale receipt"),
        )
        .expect("owner receipt");
        assert_eq!(
            host.wait_finished(&stale.command_id).application_state,
            "rejected"
        );
        let expected_reason = Some(json!({
            "kind": "scientific_revision_conflict",
            "expected": observed.scientific_revision,
            "actual": before.revisions.scientific.get(),
        }));
        assert_eq!(
            host.wait_finished(&stale.command_id).rejection_reason,
            expected_reason
        );
        let polled = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 20, "method": "tools/call",
                "params": {"name": "get_command_status", "arguments": {
                    "command_id": stale.command_id}}
            }),
        )
        .await;
        assert!(polled.get("error").is_none(), "{polled}");
        let polled: CommandStatusDto = serde_json::from_str(
            polled["result"]["content"][0]["text"]
                .as_str()
                .expect("polled rejection receipt"),
        )
        .expect("public rejection receipt");
        assert_eq!(polled.application_state, "rejected");
        assert_eq!(polled.rejection_reason, expected_reason);
        let stale_request = serde_json::from_value(json!({"artifact": grass,
            "expected_scientific_revision": observed.scientific_revision}))
        .expect("stale REST request");
        let Json(stale_rest) = post_map_apply(State(state), HeaderMap::new(), Json(stale_request))
            .await
            .expect("stale REST admission");
        assert_eq!(
            host.wait_finished(&stale_rest.command_id).application_state,
            "rejected"
        );
        assert_eq!(
            host.wait_finished(&stale_rest.command_id).rejection_reason,
            expected_reason
        );
        let after = handle.read_snapshot().expect("stale rejection");
        assert_eq!(after.layers.terrain, before.layers.terrain);
        assert_eq!(after.world.agents, before.world.agents);
        assert_eq!(after.world.tick, before.world.tick);
        assert_eq!(after.revisions.scientific, before.revisions.scientific);
        assert_eq!(after.last_applied_command, before.last_applied_command);
        let status = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "get_status", "arguments": {}}
            }),
        )
        .await;
        let status: SimulationStatusDto = serde_json::from_str(
            status["result"]["content"][0]["text"]
                .as_str()
                .expect("MCP status"),
        )
        .expect("status body");
        assert_eq!(
            status.scientific_revision,
            before.revisions.scientific.get()
        );
        let current = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {"name": "map_apply", "arguments": {"artifact": grass,
                    "expected_scientific_revision": status.scientific_revision}}
            }),
        )
        .await;
        assert!(current.get("error").is_none(), "{current}");
        let current: CommandStatusDto = serde_json::from_str(
            current["result"]["content"][0]["text"]
                .as_str()
                .expect("current receipt"),
        )
        .expect("owner receipt");
        assert!(host.wait_applied(&current).rejection_reason.is_none());
        let applied = handle.read_snapshot().expect("applied MCP map");
        assert_eq!(
            applied.layers.terrain.tiles.len(),
            grass.terrain().tiles().len()
        );
        assert!(
            applied
                .layers
                .terrain
                .tiles
                .iter()
                .all(|tile| tile.kind == scriptbots_core::TerrainKind::Grass)
        );
        assert_ne!(applied.layers.terrain, before.layers.terrain);
        for (index, invalid) in [
            json!(-1),
            json!("latest"),
            json!(1.5),
            json!(true),
            json!(1e20),
        ]
        .into_iter()
        .enumerate()
        {
            let request = json!({"artifact": sand, "expected_scientific_revision": invalid});
            assert!(serde_json::from_value::<MapApplyRequestBody>(request.clone()).is_err());
            let response = map_policy_mcp_request(
                &mcp,
                json!({
                    "jsonrpc": "2.0", "id": index + 5, "method": "tools/call",
                    "params": {"name": "map_apply", "arguments": request}
                }),
            )
            .await;
            assert_eq!(
                response["error"]["code"],
                i32::from(McpErrorCode::InvalidParams),
                "{response}"
            );
        }
        let end = handle.read_snapshot().expect("invalid guard observation");
        assert_eq!(end.layers.terrain, applied.layers.terrain);
        assert_eq!(end.revisions.scientific, applied.revisions.scientific);
        assert_eq!(end.last_applied_command, applied.last_applied_command);
    }

    #[tokio::test]
    async fn mcp_patch_rejects_non_finite_value_with_field_path_before_admission() {
        let (handle, receiver) = handle();
        let tool = ControlTool {
            handle,
            kind: ControlToolKind::ApplyPatch,
            name: "apply_patch".to_string(),
            description: "Merge a JSON object patch".to_string(),
            schema: json!({"type": "object"}),
        };
        let runtime = mcp_context_test_runtime();
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let ctx = fastmcp_rust::McpContext::new(cx, 1);
        let arguments = json!({"patch": {"food_growth_rate": "Infinity"}});
        let error = tool
            .call(&ctx, arguments)
            .expect_err("MCP patch accepted non-finite input");
        let rendered = error.to_string();
        assert!(
            rendered.contains("food_growth_rate"),
            "MCP error did not identify field: {rendered}"
        );
        assert!(
            receiver
                .handle()
                .read_snapshot()
                .expect("snapshot")
                .last_applied_command
                .is_none()
        );
    }

    #[tokio::test]
    async fn scenario_endpoint_reports_the_runs_identity_or_404() {
        // No scenario plumbed: the endpoint must say so honestly rather than invent one.
        let (bare_handle, _bare_receiver) = handle();
        let bare = ApiState {
            handle: bare_handle,
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let missing = match get_scenario(State(bare)).await {
            Ok(_) => panic!("a server without scenario context must 404"),
            Err(error) => error,
        };
        assert_eq!(missing.status, StatusCode::NOT_FOUND);

        // With the run's scenario plumbed, the endpoint reports exactly it.
        let mut identity = ScenarioIdentityV0::caller_seeded("fixture-equilibrium-study");
        identity.schema_version = 1;
        identity.bootstrap_ticks = 12;
        let (state_handle, _state_receiver) = handle();
        let state = ApiState {
            handle: state_handle,
            scenario: Some(Arc::new(identity)),
            presented_frame: empty_presented_frame(),
        };
        let Json(view) = match get_scenario(State(state)).await {
            Ok(view) => view,
            Err(error) => panic!("scenario view must resolve: {}", error.message),
        };
        let rendered = serde_json::to_value(&view).expect("view serializes");
        assert_eq!(rendered["id"], "fixture-equilibrium-study");
        assert_eq!(rendered["schema_version"], 1);
        assert_eq!(rendered["bootstrap_ticks"], 12);
    }

    /// The two-axis status must stay honest all the way out to JSON.
    ///
    /// `bd-f65w` fixed the values at the `ControlHandle` boundary, where they had been
    /// hardcoded to `applied`/`durable` the instant a command was enqueued. Nothing
    /// asserted they survive serialization, so a future DTO or handler change could
    /// reintroduce the fabricated pair without a single test failing. These two routes
    /// are also part of the eight that had drifted out of the OpenAPI document
    /// (bd-01dg) and had no coverage at all.
    #[tokio::test]
    async fn control_routes_report_real_host_application_and_journal_progress_as_json() {
        let (control, host) = handle();
        let state = ApiState {
            handle: control,
            scenario: None,
            presented_frame: empty_presented_frame(),
        };

        // `AppError` is deliberately not `Debug` (it carries a client-facing message),
        // so surface `message` explicitly rather than reaching for `expect`.
        let pause = match post_control_pause(State(state.clone()), HeaderMap::new()).await {
            Ok(Json(status)) => status,
            Err(error) => panic!("pause must be accepted: {}", error.message),
        };
        let body = serde_json::to_value(&pause).expect("status serializes");
        assert_eq!(
            body["application_state"], APPLICATION_STATE_ADMITTED,
            "enqueueing proves admission order, never application: {body}"
        );
        assert_eq!(
            body["journal_state"], "pending",
            "admission must not claim a completed lifecycle journal: {body}"
        );
        assert_eq!(body["admission_sequence"], 1);

        let applied = host.wait_applied(&pause);
        assert_eq!(applied.application_state, "applied");
        assert_eq!(applied.journal_state, "committed_volatile");
        let looked_up = match get_control_status(
            State(state.clone()),
            axum::extract::Path(pause.command_id.clone()),
        )
        .await
        {
            Ok(Json(status)) => status,
            Err(error) => panic!("status lookup must succeed: {}", error.message),
        };
        assert_eq!(
            serde_json::to_value(&looked_up).expect("status serializes"),
            serde_json::to_value(&applied).expect("actual host status serializes")
        );

        // An unknown ID is a typed 404 Not Found, not a fabricated terminal status or 200 null.
        let missing = get_control_status(
            State(state),
            axum::extract::Path(scriptbots_runtime::CommandId::new(9000).to_string()),
        )
        .await
        .expect_err("unknown command id must return 404 not found");
        assert_eq!(missing.status, StatusCode::NOT_FOUND);
    }

    #[test]
    fn command_failure_fields_are_discoverable_in_openapi() {
        let document = serde_json::to_value(ApiDoc::openapi()).expect("OpenAPI document");
        let schemas = &document["components"]["schemas"];
        let receipt = &schemas["CommandStatusDto"]["properties"];
        for field in [
            "application_failure",
            "journal_failure",
            "applied_tick",
            "config_revision",
        ] {
            assert!(!receipt[field].is_null(), "missing receipt field {field}");
        }
        let failure = &schemas["CommandFailureDto"]["properties"];
        assert_eq!(failure["code"]["type"], "string");
        assert_eq!(failure["message"]["type"], "string");
        assert_eq!(failure["diagnostic_truncated"]["type"], "boolean");
    }

    #[test]
    fn two_maximum_command_failures_fit_the_browser_control_frame() {
        // JSON escapes each of these one-byte controls to six bytes. Include
        // both independent axes and the largest valid echoed request identity.
        let failure = CommandFailureDto {
            code: "\u{1}".repeat(CommandFailureDto::MAX_CODE_BYTES),
            message: "\u{1}".repeat(CommandFailureDto::MAX_MESSAGE_BYTES),
            diagnostic_truncated: true,
        };
        let receipt = CommandStatusDto {
            command_id: scriptbots_runtime::CommandId::new(u128::MAX).to_string(),
            admission_sequence: Some(u64::MAX),
            application_state: "failed".into(),
            rejection_reason: None,
            application_failure: Some(failure.clone()),
            journal_state: "failed".into(),
            settled: true,
            journal_failure: Some(failure),
            applied_tick: None,
            control_revision: u64::MAX,
            scientific_revision: u64::MAX,
            config_revision: u64::MAX,
        };
        let reply = WsControlReply {
            protocol_version: WS_CONTROL_PROTOCOL_VERSION,
            request_id: Some("\u{1}".repeat(1024)),
            outcome: WsControlOutcome::Receipt {
                receipt: receipt.clone(),
            },
        };
        let bytes = serde_json::to_vec(&reply).expect("bounded receipt envelope");
        assert!(
            bytes.len() <= MAX_WS_CONTROL_MESSAGE_BYTES,
            "{} bytes exceeds the browser control-frame bound",
            bytes.len(),
        );
        let batch = StepBatchDto {
            batch_id: "b".repeat(MAX_STEP_BATCH_ID_BYTES),
            session_id: u64::MAX.to_string(),
            requested_count: MAX_STEP_BATCH,
            attempted_count: MAX_STEP_BATCH,
            admitted_count: MAX_STEP_BATCH,
            applied_count: MAX_STEP_BATCH - 1,
            settled_count: MAX_STEP_BATCH,
            phase: StepBatchPhase::Stopped,
            advancing: false,
            blocking_index: Some(MAX_STEP_BATCH - 1),
            offset: MAX_STEP_BATCH - 1,
            next_offset: None,
            entries: vec![StepBatchEntryDto {
                index: MAX_STEP_BATCH - 1,
                command_id: receipt.command_id.clone(),
                submission_state: StepBatchSubmissionState::Observed,
                receipt: Some(receipt),
                observation_error: None,
            }],
        };
        let bytes = serde_json::to_vec(&batch).expect("bounded batch body");
        assert!(bytes.len() <= crate::control::MAX_STEP_BATCH_PAGE_BYTES);
        let reply = WsControlReply {
            protocol_version: WS_CONTROL_PROTOCOL_VERSION,
            request_id: Some("\u{1}".repeat(1024)),
            outcome: WsControlOutcome::StepBatch { batch },
        };
        let bytes = serde_json::to_vec(&reply).expect("bounded batch envelope");
        assert!(bytes.len() <= MAX_WS_CONTROL_MESSAGE_BYTES);
    }

    #[tokio::test]
    async fn command_failures_and_applied_metadata_survive_rest_mcp_and_websocket() {
        let host = crate::control::tests::TestHost::spawn(
            WorldState::new(ScriptBotsConfig {
                world_width: 64,
                world_height: 64,
                food_cell_size: 16,
                rng_seed: Some(42),
                persistence_interval: 0,
                closed: true,
                ..ScriptBotsConfig::default()
            })
            .expect("small paused world"),
        );
        let handle = host.handle();
        let failed = handle
            .submit_command(
                scriptbots_core::ControlCommand::SpawnCrossover {
                    parent_a: scriptbots_core::AgentUid(900),
                    parent_b: scriptbots_core::AgentUid(901),
                },
                None,
            )
            .expect("admit command with absent parents");
        let failed = host.wait_finished(&failed.command_id);
        assert_eq!(failed.application_state, "failed");
        assert!(failed.application_failure.is_some());
        assert!(failed.applied_tick.is_none());
        let applied = host.wait_applied(&handle.step().expect("admit real step"));
        assert_eq!(applied.applied_tick, Some(1));
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let mcp = mcp_http_test_state(handle.clone(), ServerBuilder::new("receipt-fields", "0"));
        let initialized = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "receipt-fields", "version": "0"},
                },
            }),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        for (index, command_id) in [failed.command_id, applied.command_id]
            .into_iter()
            .enumerate()
        {
            // Non-applied revisions describe the current owner observation;
            // sample after both commands so the three read surfaces agree.
            let expected = handle
                .command_status(&command_id)
                .expect("owner lookup")
                .expect("retained receipt");
            let Json(rest) = get_control_status(
                State(state.clone()),
                axum::extract::Path(command_id.clone()),
            )
            .await
            .unwrap_or_else(|error| panic!("REST owner status: {}", error.message));
            assert_eq!(rest, expected);
            let result = map_policy_mcp_request(
                &mcp,
                json!({
                    "jsonrpc": "2.0", "id": index + 2, "method": "tools/call",
                    "params": {
                        "name": "get_command_status",
                        "arguments": {"command_id": command_id},
                    },
                }),
            )
            .await;
            assert!(result.get("error").is_none(), "{result}");
            let via_mcp: CommandStatusDto = serde_json::from_str(
                result["result"]["content"][0]["text"]
                    .as_str()
                    .expect("MCP receipt JSON"),
            )
            .expect("complete MCP receipt");
            assert_eq!(via_mcp, expected);
            let websocket = websocket_receipt(
                apply_ws_control_message(
                    handle.clone(),
                    json!({
                        "command": "status", "request_id": "receipt-fields",
                        "command_id": command_id,
                    })
                    .to_string(),
                )
                .await,
            );
            assert_eq!(websocket, expected);
        }
    }

    fn websocket_step_batch(reply: WsControlReply) -> StepBatchDto {
        assert_eq!(reply.protocol_version, WS_CONTROL_PROTOCOL_VERSION);
        match reply.outcome {
            WsControlOutcome::StepBatch { batch } => batch,
            outcome => panic!("expected retained step batch, got {outcome:?}"),
        }
    }

    fn mcp_step_batch(reply: &Value) -> StepBatchDto {
        assert!(reply.get("error").is_none(), "{reply}");
        serde_json::from_str(
            reply["result"]["content"][0]["text"]
                .as_str()
                .expect("MCP batch JSON"),
        )
        .expect("complete retained batch")
    }

    #[tokio::test]
    #[allow(
        clippy::too_many_lines,
        reason = "one real owner proves reservation, cross-transport continuation and retained paging"
    )]
    async fn step_batches_preserve_all_receipts_across_rest_mcp_and_websocket() {
        let owner = crate::control::tests::TestHost::spawn(
            WorldState::new(ScriptBotsConfig {
                world_width: 64,
                world_height: 64,
                food_cell_size: 16,
                rng_seed: Some(42),
                persistence_interval: 0,
                closed: true,
                ..ScriptBotsConfig::default()
            })
            .expect("small paused batch world"),
        );
        let handle = owner.handle();
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let mut headers = HeaderMap::new();
        headers.insert("Content-Type", "application/json".parse().unwrap());
        headers.insert(
            LAB_SESSION_HEADER,
            handle.session_id().get().to_string().parse().unwrap(),
        );
        let body = json!({"count": 3, "idempotency_key": "all-batch-transports"});
        let Json(reserved) = post_step_batch(
            State(state.clone()),
            headers.clone(),
            axum::body::Bytes::from(serde_json::to_vec(&body).unwrap()),
        )
        .await
        .unwrap_or_else(|error| panic!("batch reservation: {}", error.message));
        assert_eq!(reserved.phase, StepBatchPhase::Reserved);
        assert_eq!(reserved.attempted_count, 0);
        assert_eq!(reserved.admitted_count, 0);
        assert_eq!(handle.status().unwrap().tick, 0);
        let batch_id = reserved.batch_id.clone();

        let mcp = mcp_http_test_state(handle.clone(), ServerBuilder::new("step-batches", "0"));
        let initialized = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "step-batches", "version": "0"}}
            }),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        let listed = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc":"2.0", "id":3, "method":"tools/list", "params":{}}),
        )
        .await;
        let tools = listed["result"]["tools"]
            .as_array()
            .expect("tool discovery");
        for name in ["create_step_batch", "advance_step_batch", "get_step_batch"] {
            let tool = tools.iter().find(|tool| tool["name"] == name).expect(name);
            assert_eq!(tool["inputSchema"]["additionalProperties"], false);
        }
        let unknown = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc":"2.0", "id":4, "method":"tools/call",
                "params":{"name":"advance_step_batch", "arguments":{"batch_id":"prior-process-batch"}}}),
        )
        .await;
        assert_mcp_handler_refusal(
            &unknown,
            "step batch 'prior-process-batch' is not retained by this control service; do not recreate it as an execution retry",
        );
        let repeated = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc":"2.0", "id":2, "method":"tools/call",
                "params":{"name":"create_step_batch", "arguments":body}}),
        )
        .await;
        assert_eq!(mcp_step_batch(&repeated), reserved);
        let repeated = websocket_step_batch(
            apply_ws_control_message(
                handle.clone(),
                json!({"command":"step_batch_create", "request_id":"reserve-reply",
                    "count":3, "idempotency_key":"all-batch-transports"})
                .to_string(),
            )
            .await,
        );
        assert_eq!(repeated, reserved);
        assert_eq!(
            handle.status().unwrap().tick,
            0,
            "reservation retries submit no science"
        );

        let Json(read_only) = get_step_batch(
            State(state.clone()),
            headers.clone(),
            axum::extract::Path(batch_id.clone()),
            Ok(axum::extract::Query(StepBatchPageQuery {
                offset: 0,
                limit: 2,
            })),
        )
        .await
        .unwrap_or_else(|error| panic!("reserved batch read: {}", error.message));
        assert_eq!(read_only.attempted_count, 0);
        assert_eq!(handle.status().unwrap().tick, 0);

        let mut progress = reserved;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut turn = 0_u64;
        while progress.phase != StepBatchPhase::Complete {
            assert!(std::time::Instant::now() < deadline, "{progress:?}");
            progress = match turn % 3 {
                0 => {
                    let Json(batch) = post_step_batch_advance(
                        State(state.clone()),
                        headers.clone(),
                        axum::extract::Path(batch_id.clone()),
                        axum::body::Bytes::new(),
                    )
                    .await
                    .unwrap_or_else(|error| panic!("REST batch advance: {}", error.message));
                    batch
                }
                1 => {
                    let reply = map_policy_mcp_request(
                        &mcp,
                        json!({"jsonrpc":"2.0", "id":turn + 10, "method":"tools/call",
                            "params":{"name":"advance_step_batch",
                                "arguments":{"batch_id":batch_id}}}),
                    )
                    .await;
                    mcp_step_batch(&reply)
                }
                _ => websocket_step_batch(
                    apply_ws_control_message(
                        handle.clone(),
                        json!({"command":"step_batch_advance", "batch_id":batch_id,
                            "request_id":"advance-reply"})
                        .to_string(),
                    )
                    .await,
                ),
            };
            assert_eq!(progress.batch_id, batch_id);
            assert!(progress.applied_count <= progress.requested_count);
            assert!(!matches!(
                progress.phase,
                StepBatchPhase::Stopped | StepBatchPhase::Indeterminate
            ));
            turn += 1;
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert_eq!(progress.applied_count, 3);
        assert_eq!(progress.settled_count, 3);
        assert_eq!(handle.status().unwrap().tick, 3);

        let Json(first) = get_step_batch(
            State(state.clone()),
            headers.clone(),
            axum::extract::Path(batch_id.clone()),
            Ok(axum::extract::Query(StepBatchPageQuery {
                offset: 0,
                limit: 2,
            })),
        )
        .await
        .unwrap_or_else(|error| panic!("first receipt page: {}", error.message));
        assert_eq!(first.entries.len(), 2);
        assert_eq!(first.next_offset, Some(2));
        let tail = websocket_step_batch(
            apply_ws_control_message(
                handle.clone(),
                json!({"command":"step_batch_status", "batch_id":batch_id,
                    "offset":2, "limit":2, "request_id":"page-reply"})
                .to_string(),
            )
            .await,
        );
        assert_eq!(tail.entries.len(), 1);
        assert_eq!(tail.next_offset, None);
        let mut ids = std::collections::BTreeSet::new();
        for (index, entry) in first.entries.iter().chain(&tail.entries).enumerate() {
            assert_eq!(entry.index, index as u64);
            assert!(ids.insert(entry.command_id.clone()));
            let receipt = entry.receipt.as_ref().expect("retained applied receipt");
            assert_eq!(receipt.application_state, "applied");
            assert_eq!(receipt.applied_tick, Some(index as u64 + 1));
        }

        // Retrying an already completed batch through either mutation transport
        // preserves its original constituents and cannot add another tick.
        let reply = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc":"2.0", "id":100, "method":"tools/call",
                "params":{"name":"advance_step_batch", "arguments":{"batch_id":batch_id}}}),
        )
        .await;
        assert_eq!(mcp_step_batch(&reply).phase, StepBatchPhase::Complete);
        let repeated = websocket_step_batch(
            apply_ws_control_message(
                handle.clone(),
                json!({"command":"step_batch_advance", "batch_id":batch_id,
                    "request_id":"completed-retry"})
                .to_string(),
            )
            .await,
        );
        assert_eq!(repeated.applied_count, 3);
        assert_eq!(handle.status().unwrap().tick, 3);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[allow(
        clippy::too_many_lines,
        reason = "real HTTP routing proves owner fencing and invalid requests cannot advance a reserved batch"
    )]
    async fn step_batch_routes_fence_owners_and_refuse_invalid_execution_retries() {
        let owner = test_host();
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        })
        .unwrap();
        let address = reservation.rest_address().unwrap();
        let (server, _) = reservation.launch(owner.port.clone(), false).unwrap();
        let handle = server.control_handle().unwrap();
        let client = reqwest::Client::new();
        let root = format!("http://{address}/api/control/step-batches");
        let session = handle.session_id().get();
        let wrong_session = session.wrapping_add(1).to_string();
        let body = json!({"count":2, "idempotency_key":"validated-batch"});
        let refused = client
            .post(&root)
            .header(LAB_SESSION_HEADER, &wrong_session)
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(refused.status().as_u16(), 409);
        let reserved: StepBatchDto = client
            .post(&root)
            .header(LAB_SESSION_HEADER, session.to_string())
            .json(&body)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(reserved.phase, StepBatchPhase::Reserved);
        let batch_url = format!("{root}/{}", reserved.batch_id);
        let advance_url = format!("{batch_url}/advance");
        for request in [client.get(&batch_url), client.post(&advance_url)] {
            let response = request
                .header(LAB_SESSION_HEADER, &wrong_session)
                .send()
                .await
                .unwrap();
            assert_eq!(response.status().as_u16(), 409);
        }
        for body in [
            r#"{"count":0}"#,
            r#"{"count":100001}"#,
            r#"{"count":2,"count":3}"#,
            r#"{"count":2,"unexpected":true}"#,
            r#"{"count":2,"idempotency_key":""}"#,
            r#"[]"#,
        ] {
            let response = client
                .post(&root)
                .header("Content-Type", "application/json")
                .body(body)
                .send()
                .await
                .unwrap();
            assert_eq!(response.status().as_u16(), 400, "{body}");
        }
        let conflict = client
            .post(&root)
            .json(&json!({"count":3, "idempotency_key":"validated-batch"}))
            .send()
            .await
            .unwrap();
        assert_eq!(conflict.status().as_u16(), 409);
        for query in [
            "offset=1",
            "limit=0",
            "limit=17",
            "limit=invalid",
            "offset=0&offset=0",
            "unexpected=true",
        ] {
            let response = client
                .get(format!("{batch_url}?{query}"))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status().as_u16(), 400, "{query}");
            let error: Value = response.json().await.unwrap();
            assert!(error["message"].is_string(), "{error}");
        }
        for request in [
            client.get(format!("{root}/prior-process-batch")),
            client.post(format!("{root}/prior-process-batch/advance")),
        ] {
            assert_eq!(request.send().await.unwrap().status().as_u16(), 404);
        }
        let invalid_advance = client
            .post(&advance_url)
            .json(&json!({"count":2}))
            .send()
            .await
            .unwrap();
        assert_eq!(invalid_advance.status().as_u16(), 400);
        let oversized = client
            .post(&root)
            .json(&json!({
                "count":2, "idempotency_key":"x".repeat(MAX_WS_CONTROL_MESSAGE_BYTES),
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(oversized.status().as_u16(), 413);
        for request in [
            json!({"command":"step_batch_advance", "batch_id":reserved.batch_id, "count":2}),
            json!({"command":"step_batch_status", "batch_id":reserved.batch_id, "limit":0}),
            json!({"command":"step_batch_create", "count":2, "batch_id":reserved.batch_id}),
        ] {
            let reply = apply_ws_control_message(handle.clone(), request.to_string()).await;
            assert!(matches!(
                reply.outcome,
                WsControlOutcome::Error { status: 400, .. }
            ));
        }
        let unknown = apply_ws_control_message(
            handle.clone(),
            json!({"command":"step_batch_advance", "batch_id":"prior-process-batch"}).to_string(),
        )
        .await;
        assert!(matches!(
            unknown.outcome,
            WsControlOutcome::Error { status: 404, .. }
        ));
        let observed: StepBatchDto = client
            .get(&batch_url)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(observed, reserved);
        assert_eq!(
            handle.status().unwrap().tick,
            0,
            "no rejected request advances science"
        );
        server.shutdown().unwrap();
    }

    #[test]
    fn step_batch_paths_and_progress_are_discoverable() {
        let document = serde_json::to_value(ApiDoc::openapi()).expect("OpenAPI document");
        for (path, method) in [
            ("/api/control/step-batches", "post"),
            ("/api/control/step-batches/{batch_id}/advance", "post"),
            ("/api/control/step-batches/{batch_id}", "get"),
        ] {
            assert!(!document["paths"][path][method].is_null(), "{path}");
        }
        let schemas = &document["components"]["schemas"];
        for field in [
            "batch_id",
            "session_id",
            "requested_count",
            "attempted_count",
            "admitted_count",
            "applied_count",
            "settled_count",
            "phase",
            "entries",
        ] {
            assert!(
                !schemas["StepBatchDto"]["properties"][field].is_null(),
                "{field}"
            );
        }
        for field in [
            "command_id",
            "submission_state",
            "receipt",
            "observation_error",
        ] {
            assert!(
                !schemas["StepBatchEntryDto"]["properties"][field].is_null(),
                "{field}"
            );
        }
    }

    #[tokio::test]
    async fn single_step_retries_share_identity_across_rest_mcp_and_websocket() {
        let host = crate::control::tests::TestHost::spawn(
            WorldState::new(ScriptBotsConfig {
                world_width: 64,
                world_height: 64,
                food_cell_size: 16,
                rng_seed: Some(42),
                persistence_interval: 0,
                closed: true,
                ..ScriptBotsConfig::default()
            })
            .expect("small paused world"),
        );
        let handle = host.handle();
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let mut headers = HeaderMap::new();
        headers.insert("Content-Type", "application/json".parse().unwrap());
        headers.insert("Idempotency-Key", "shared-step".parse().unwrap());
        let Json(first) = post_control_step(
            State(state.clone()),
            headers.clone(),
            axum::body::Bytes::from_static(br#"{"count":1}"#),
        )
        .await
        .expect("keyed step admission");
        host.wait_applied(&first);
        assert_eq!(handle.status().unwrap().tick, 1);

        let Json(alias) = post_step(
            State(state.clone()),
            headers.clone(),
            axum::body::Bytes::new(),
        )
        .await
        .expect("legacy REST retry");
        assert_eq!(alias.command_id, first.command_id);
        assert_eq!(alias.admission_sequence, first.admission_sequence);

        let mcp = mcp_http_test_state(handle.clone(), ServerBuilder::new("step-retry", "0"));
        let initialized = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc":"2.0", "id":1, "method":"initialize",
                "params":{"protocolVersion":"2024-11-05", "capabilities":{},
                    "clientInfo":{"name":"step-retry", "version":"0"}}
            }),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        let listed = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc":"2.0", "id":2, "method":"tools/list", "params":{}}),
        )
        .await;
        let tools = listed["result"]["tools"]
            .as_array()
            .expect("tool discovery");
        for name in ["pause", "resume", "step", "set_speed"] {
            let tool = tools
                .iter()
                .find(|tool| tool["name"] == name)
                .expect("control tool");
            assert_eq!(
                tool["inputSchema"]["properties"]["idempotency_key"]["type"],
                "string"
            );
        }
        let retried = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc":"2.0", "id":3, "method":"tools/call",
                "params":{"name":"step", "arguments":{"count":1, "idempotency_key":"shared-step"}}
            }),
        )
        .await;
        assert!(retried.get("error").is_none(), "{retried}");
        let retried: CommandStatusDto = serde_json::from_str(
            retried["result"]["content"][0]["text"]
                .as_str()
                .expect("MCP receipt"),
        )
        .expect("canonical owner receipt");
        assert_eq!(retried.command_id, first.command_id);
        assert_eq!(retried.admission_sequence, first.admission_sequence);
        assert_eq!(retried.application_state, "applied");

        let conflict = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc":"2.0", "id":4, "method":"tools/call",
                "params":{"name":"resume", "arguments":{"idempotency_key":"shared-step"}}
            }),
        )
        .await;
        assert_mcp_handler_refusal(
            &conflict,
            &format!(
                "command id {} was already used for a different command envelope",
                first.command_id
            ),
        );

        let websocket = websocket_receipt(
            apply_ws_control_message(
                handle.clone(),
                json!({"command":"step", "request_id":"shared-step"}).to_string(),
            )
            .await,
        );
        assert_eq!(websocket.command_id, first.command_id);
        assert_eq!(websocket.admission_sequence, first.admission_sequence);
        assert_eq!(
            handle.status().unwrap().tick,
            1,
            "transport retries must not step again"
        );
        let conflict = post_control_resume(State(state.clone()), headers)
            .await
            .unwrap_err();
        assert_eq!(conflict.status, StatusCode::CONFLICT);
        assert!(handle.status().unwrap().paused);

        let mut unkeyed = HeaderMap::new();
        unkeyed.insert("Content-Type", "application/json".parse().unwrap());
        let Err(refused) = post_step(
            State(state),
            unkeyed,
            axum::body::Bytes::from_static(br#"{"count":2}"#),
        )
        .await
        else {
            panic!("untracked multi-step submissions must be refused");
        };
        assert_eq!(refused.status, StatusCode::BAD_REQUEST);
        assert!(refused.message.contains("/api/control/step-batches"));
        assert_eq!(handle.status().unwrap().tick, 1);
    }

    #[tokio::test]
    async fn rest_step_requires_object_and_refuses_untracked_batches() {
        let (handle, host) = handle();
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let before = handle.read_snapshot().unwrap();
        let mut headers = HeaderMap::new();
        headers.insert("Content-Type", "application/json".parse().unwrap());
        for value in [
            json!([]),
            json!([1]),
            json!(null),
            json!(true),
            json!("step"),
        ] {
            let body = axum::body::Bytes::from(serde_json::to_vec(&value).unwrap());
            let canonical = post_control_step(State(state.clone()), headers.clone(), body.clone())
                .await
                .expect_err("non-object canonical request must be refused");
            assert_eq!(canonical.status, StatusCode::BAD_REQUEST, "{value}");
            let alias = post_step(State(state.clone()), headers.clone(), body)
                .await
                .expect_err("non-object legacy request must be refused");
            assert_eq!(alias.status, StatusCode::BAD_REQUEST, "{value}");
        }
        let after = handle.read_snapshot().unwrap();
        assert_eq!(after.world, before.world);
        assert_eq!(after.revisions, before.revisions);
        assert_eq!(after.last_applied_command, before.last_applied_command);
        assert_eq!(after.command_queue_depth, 0);

        let Json(single) = post_control_step(
            State(state.clone()),
            headers.clone(),
            axum::body::Bytes::new(),
        )
        .await
        .unwrap_or_else(|error| panic!("empty-body step refused: {}", error.message));
        host.wait_applied(&single);
        let Err(refused) = post_step(
            State(state),
            headers,
            axum::body::Bytes::from_static(br#"{"count":2}"#),
        )
        .await
        else {
            panic!("a multi-step request must retain a batch identity before execution");
        };
        assert_eq!(refused.status, StatusCode::BAD_REQUEST);
        assert!(refused.message.contains("/api/control/step-batches"));
        assert_eq!(handle.status().unwrap().tick, before.world.tick + 1);
    }

    #[tokio::test]
    async fn step_requests_refuse_malformed_counts_without_admission() {
        let (handle, host) = handle();
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let before = handle.read_snapshot().unwrap();
        let mut headers = HeaderMap::new();
        headers.insert("Content-Type", "application/json".parse().unwrap());
        headers.insert("Idempotency-Key", "refused-step".parse().unwrap());
        for value in [
            json!({"count":0}),
            json!({"count":-1}),
            json!({"count":1.5}),
            json!({"count":"2"}),
            json!({"count":null}),
            json!({"count":false}),
            json!({"count":u64::MAX}),
            json!({"count":2}),
            json!({"cout":2}),
            json!([]),
            json!([1]),
            json!([1, 2]),
            json!(null),
            json!(false),
            json!("step"),
        ] {
            let body = axum::body::Bytes::from(serde_json::to_vec(&value).unwrap());
            let control = post_control_step(State(state.clone()), headers.clone(), body.clone())
                .await
                .expect_err("invalid canonical step must be refused");
            assert_eq!(control.status, StatusCode::BAD_REQUEST, "{value}");
            let alias = post_step(State(state.clone()), headers.clone(), body)
                .await
                .expect_err("invalid legacy step must be refused");
            assert_eq!(alias.status, StatusCode::BAD_REQUEST, "{value}");
        }
        // A Value fixture would collapse these keys before the request arrived.
        // Every final count is valid, so only the duplicate-field guard refuses it.
        for body in [
            br#"{"count":1,"count":1}"#.as_slice(),
            br#"{"count":0,"count":1}"#,
            br#"{"count":1,"\u0063ount":1}"#,
        ] {
            let body = axum::body::Bytes::copy_from_slice(body);
            let control = post_control_step(State(state.clone()), headers.clone(), body.clone())
                .await
                .expect_err("duplicate fields must be refused before canonical admission");
            assert_eq!(control.status, StatusCode::BAD_REQUEST);
            let alias = post_step(State(state.clone()), headers.clone(), body)
                .await
                .expect_err("duplicate fields must be refused before alias admission");
            assert_eq!(alias.status, StatusCode::BAD_REQUEST);
        }
        let tool = ControlTool {
            handle: handle.clone(),
            kind: ControlToolKind::Step,
            name: "step".to_owned(),
            description: "Step the simulation".to_owned(),
            schema: json!({"type":"object"}),
        };
        let runtime = mcp_context_test_runtime();
        let cx = runtime.request_cx_with_budget(asupersync::types::Budget::INFINITE);
        let ctx = fastmcp_rust::McpContext::new(cx, 1);
        let mcp = mcp_http_test_state(handle.clone(), ServerBuilder::new("step-refusal", "0"));
        let initialized = map_policy_mcp_request(
            &mcp,
            json!({
                "jsonrpc":"2.0", "id":1, "method":"initialize",
                "params":{"protocolVersion":"2024-11-05", "capabilities":{},
                    "clientInfo":{"name":"step-refusal", "version":"0"}}
            }),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");
        for (index, (arguments, handler_diagnostic)) in [
            (json!({"count":0}), None),
            (json!({"count":-1}), None),
            (json!({"count":1.5}), None),
            (json!({"count":"2"}), None),
            (json!({"count":null}), None),
            (json!({"count":true}), None),
            (json!({"count":u64::MAX}), None),
            (json!({"count":2, "idempotency_key":"refused-step"}), None),
            (json!({"cout":2}), None),
            (json!({"idempotency_key":7}), None),
            (
                json!({"idempotency_key":" "}),
                Some("idempotency_key must contain 1..=1024 bytes"),
            ),
            (json!({"idempotency_key":"k".repeat(1025)}), None),
            (json!([]), None),
            (json!(null), None),
            (json!(false), None),
            (json!("step"), None),
        ]
        .into_iter()
        .enumerate()
        {
            let direct = tool
                .call(&ctx, arguments.clone())
                .expect_err("invalid step must be refused directly");
            if arguments["count"] == 2 {
                assert_eq!(
                    direct.message,
                    "count > 1 requires a retained step batch: reserve with /api/control/step-batches, retain its batch_id, then advance that exact identity",
                );
            }
            let response = map_policy_mcp_request(
                &mcp,
                json!({
                    "jsonrpc":"2.0", "id":index + 2, "method":"tools/call",
                    "params":{"name":"step", "arguments":arguments}
                }),
            )
            .await;
            if let Some(diagnostic) = handler_diagnostic {
                assert_eq!(direct.message, diagnostic, "{arguments}");
                assert_mcp_handler_refusal(&response, diagnostic);
            } else {
                assert!(response.get("result").is_none(), "{arguments}: {response}");
                assert_eq!(
                    response["error"]["code"],
                    i32::from(McpErrorCode::InvalidParams),
                    "{arguments}: {response}"
                );
            }
        }
        let after = host.handle().read_snapshot().unwrap();
        assert_eq!(after.world, before.world);
        assert_eq!(after.revisions, before.revisions);
        assert_eq!(after.last_applied_command, before.last_applied_command);
        assert_eq!(after.command_queue_depth, 0);
        // A subsequent admitted command is an owner barrier: none of the
        // refused inputs may have consumed an identity or left a delayed step.
        let barrier = handle.pause(Some("refusal-observation")).unwrap();
        assert_eq!(barrier.admission_sequence, Some(1));
        host.wait_applied(&barrier);
        let observed = handle.read_snapshot().unwrap();
        assert_eq!(observed.world, before.world);
        assert_eq!(observed.revisions.scientific, before.revisions.scientific);
        assert_eq!(observed.revisions.config, before.revisions.config);

        // Absence remains the documented default; unlike an explicit null it
        // still requests one step through the actual MCP router.
        let defaulted = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc":"2.0", "id":100, "method":"tools/call", "params":{"name":"step"}}),
        )
        .await;
        assert!(defaulted.get("error").is_none(), "{defaulted}");
        let receipt: CommandStatusDto = serde_json::from_str(
            defaulted["result"]["content"][0]["text"]
                .as_str()
                .expect("default step receipt"),
        )
        .expect("owner receipt");
        host.wait_applied(&receipt);
        assert_eq!(handle.status().unwrap().tick, before.world.tick + 1);
        let mut expected_tick = before.world.tick + 1;
        let mut unkeyed = HeaderMap::new();
        unkeyed.insert("Content-Type", "application/json".parse().unwrap());
        for body in [b"".as_slice(), b" \n", b"{}"] {
            let Json(receipt) = post_control_step(
                State(state.clone()),
                unkeyed.clone(),
                axum::body::Bytes::copy_from_slice(body),
            )
            .await
            .expect("canonical default still admits one Step");
            host.wait_applied(&receipt);
            expected_tick += 1;
            assert_eq!(handle.status().unwrap().tick, expected_tick);
            let Json(receipt) = post_step(
                State(state.clone()),
                unkeyed.clone(),
                axum::body::Bytes::copy_from_slice(body),
            )
            .await
            .expect("alias default still admits one Step");
            host.wait_applied(&receipt);
            expected_tick += 1;
            assert_eq!(handle.status().unwrap().tick, expected_tick);
        }
    }

    #[tokio::test]
    #[allow(
        clippy::too_many_lines,
        reason = "real REST and MCP requests distinguish live narrative provenance, explicit island refusal and malformed selectors"
    )]
    async fn narrative_rest_and_mcp_preserve_unknown_live_island_identity() {
        use scriptbots_core::{AgentData, Intervention, Region, narrative::EventKind};

        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 64,
            world_height: 64,
            food_cell_size: 16,
            population_minimum: 0,
            population_spawn_interval: 0,
            closed: true,
            metabolism_drain: 0.0,
            movement_drain: 0.0,
            temperature_discomfort_rate: 0.0,
            aging_health_decay_rate: 0.0,
            spike_damage: 0.0,
            spike_energy_cost: 0.0,
            reproduction_energy_threshold: f32::MAX,
            food_growth_rate: 0.0,
            history_capacity: 16,
            narrative_interval: 8,
            persistence_interval: 0,
            rng_seed: Some(42),
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        world
            .try_spawn_agent(AgentData {
                health: 2.0,
                ..AgentData::default()
            })
            .unwrap();
        for _ in 0..8 {
            world.step().unwrap();
        }
        world
            .enqueue_intervention(Intervention::Meteor {
                region: Region::All,
                lethality: 10.0,
                scorch: 0.0,
            })
            .unwrap();
        for _ in 0..8 {
            world.step().unwrap();
        }
        let event = world
            .narrative_events()
            .iter()
            .find(|event| event.kind == EventKind::Extinction)
            .expect("actual extinction detector produced a live narrative")
            .clone();
        let owner = crate::control::tests::TestHost::spawn(world);
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        })
        .unwrap();
        let address = reservation.rest_address().unwrap();
        let (server, _) = reservation.launch(owner.port.clone(), false).unwrap();
        let handle = server.control_handle().unwrap();
        let mcp = mcp_http_test_state(handle.clone(), ServerBuilder::new("narrative-island", "0"));
        let initialized = map_policy_mcp_request(
            &mcp,
            json!({"jsonrpc":"2.0", "id":1, "method":"initialize", "params":{
                "protocolVersion":"2024-11-05", "capabilities":{},
                "clientInfo":{"name":"narrative-island", "version":"0"}}}),
        )
        .await;
        assert!(initialized.get("error").is_none(), "{initialized}");

        for (name, path, arguments) in [
            (
                "narrative_search",
                "/api/narrative/search?q=population".to_owned(),
                json!({"query":"population"}),
            ),
            (
                "narrative_around",
                format!("/api/narrative/around/{}?window=0", event.tick.0),
                json!({"tick":event.tick.0, "window":0}),
            ),
        ] {
            let response = http_get(address, &path);
            assert!(response.starts_with("HTTP/1.1 200"), "{response}");
            let hits: Vec<NarrativeSearchHitDto> =
                serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
            assert!(hits.iter().any(|hit| {
                hit.tick == event.tick.0
                    && hit.kind == event.kind.as_str()
                    && hit.metric == event.metric
                    && hit.human_text == event.human_text
            }));
            assert!(hits.iter().all(|hit| hit.island_id.is_none()));
            let response = map_policy_mcp_request(
                &mcp,
                json!({"jsonrpc":"2.0", "id":2, "method":"tools/call", "params":{
                    "name":name, "arguments":arguments}}),
            )
            .await;
            let mcp_hits: Vec<NarrativeSearchHitDto> = serde_json::from_str(
                response["result"]["content"][0]["text"]
                    .as_str()
                    .expect("MCP narrative result"),
            )
            .unwrap();
            assert_eq!(mcp_hits, hits);

            for island_id in [0, 7, u32::MAX] {
                let mut selected = arguments.clone();
                selected["island_id"] = json!(island_id);
                let refusal = if name == "narrative_search" {
                    handle.narrative_search(serde_json::from_value(selected.clone()).unwrap())
                } else {
                    handle.narrative_around(serde_json::from_value(selected.clone()).unwrap())
                }
                .expect_err("an explicit island must not borrow unattributed live events");
                let ControlError::NarrativeSearch(
                    crate::narrative_search::NarrativeSearchError::StorageUnavailable(diagnostic),
                ) = refusal
                else {
                    panic!("island selection requires persistent provenance");
                };
                let response = http_get(address, &format!("{path}&island_id={island_id}"));
                assert!(response.starts_with("HTTP/1.1 503"), "{response}");
                let body: Value =
                    serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
                assert_eq!(body["message"], diagnostic);
                let response = map_policy_mcp_request(
                    &mcp,
                    json!({"jsonrpc":"2.0", "id":3, "method":"tools/call", "params":{
                        "name":name, "arguments":selected}}),
                )
                .await;
                assert_mcp_handler_refusal(&response, &diagnostic);
            }
            for invalid in [json!(-1), json!(4_294_967_296_u64), json!(1.5)] {
                let response = http_get(address, &format!("{path}&island_id={invalid}"));
                assert!(response.starts_with("HTTP/1.1 400"), "{response}");
                let mut invalid_arguments = arguments.clone();
                invalid_arguments["island_id"] = invalid;
                let response = map_policy_mcp_request(
                    &mcp,
                    json!({"jsonrpc":"2.0", "id":4, "method":"tools/call", "params":{
                        "name":name, "arguments":invalid_arguments}}),
                )
                .await;
                assert_eq!(
                    response["error"]["code"],
                    i32::from(McpErrorCode::InvalidParams)
                );
            }
        }
        server.shutdown().unwrap();
    }

    /// The MCP roster README documents and that `ControlToolKind` dispatches.
    ///
    /// Registration is hand-written per tool, so a `ControlToolKind` variant can be
    /// added and dispatched while never being registered — an MCP tool that simply
    /// does not exist, invisible to `tools/list` and to every client. Asserting set
    /// equality against the built server catches both directions: a variant that lost
    /// its registration, and a tool registered under a name the docs do not claim.
    #[test]
    fn mcp_tool_roster_is_complete() {
        let (control, _receiver) = handle();
        let discovery = control.schema();
        assert!(
            control
                .version()
                .capabilities
                .iter()
                .any(|name| name == "narrative_run_catalog")
        );
        assert!(
            discovery
                .routes
                .iter()
                .any(|route| route == "/api/narrative/runs")
        );
        for schema in [
            "NarrativeRunCatalogDto",
            "NarrativeRunCatalogEntryDto",
            "NarrativeIslandCatalogDto",
            "NarrativeIslandCatalogEntryDto",
            "NarrativePopulationDto",
            "NarrativePopulationTickDto",
        ] {
            assert!(discovery.schemas.iter().any(|name| name == schema));
        }
        assert!(
            control
                .version()
                .capabilities
                .iter()
                .any(|name| name == "experiment_run_artifacts")
        );
        assert!(
            control
                .version()
                .capabilities
                .iter()
                .any(|capability| capability == "experiment_failed_run_retry")
        );
        let server = register_control_tools(
            ServerBuilder::new("scriptbots-control-test", "0.0.0"),
            control,
        )
        .build();

        let registered: BTreeSet<String> =
            server.tools().into_iter().map(|tool| tool.name).collect();
        let expected: BTreeSet<String> = [
            "replay_capabilities",
            "replay_review",
            "artifact_export_destination",
            "artifact_export",
            "get_observatory",
            "get_native_view",
            "set_native_view",
            "list_creatures",
            "inspect_creature",
            "get_selection",
            "update_selection",
            "creature_action",
            "list_presets",
            "apply_preset",
            "list_knobs",
            "get_config",
            "apply_updates",
            "apply_patch",
            "intervene",
            "pause",
            "resume",
            "step",
            "create_step_batch",
            "advance_step_batch",
            "get_step_batch",
            "set_speed",
            "get_status",
            "shutdown",
            "get_command_status",
            "map_generate",
            "map_apply",
            "narrative_search",
            "narrative_around",
            "narrative_runs",
            "narrative_islands",
            "narrative_population",
            "get_version",
            "get_schema",
            "experiment_create",
            "experiment_list",
            "experiment_status",
            "experiment_run_artifacts",
            "experiment_compare",
            "experiment_compare_family",
            "experiment_cancel",
            "experiment_resume",
            "experiment_retry_failed",
            "checkpoint_create",
            "checkpoint_list",
            "checkpoint_status",
            "checkpoint_archive",
            "checkpoint_branch_archive_create",
            "checkpoint_branch_create",
            "checkpoint_branch_list",
            "checkpoint_branch_status",
            "checkpoint_branch_cancel",
            "artifact_list",
            "artifact_get",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        assert_eq!(
            registered,
            expected,
            "MCP tool roster drifted; missing: {:?}, unexpected: {:?}",
            expected.difference(&registered).collect::<Vec<_>>(),
            registered.difference(&expected).collect::<Vec<_>>()
        );
        assert_eq!(
            discovery.mcp_tools.into_iter().collect::<BTreeSet<_>>(),
            registered
        );
        assert!(
            discovery
                .routes
                .iter()
                .any(|path| path == "/api/v1/experiments/{experiment_id}/compare")
        );
        assert!(
            discovery
                .schemas
                .iter()
                .any(|name| name == "ExperimentComparisonDto")
        );
        let tools = server.tools();
        let native_view_schema = &tools
            .iter()
            .find(|tool| tool.name == "set_native_view")
            .unwrap()
            .input_schema;
        let selection_schema = &native_view_schema["properties"]["observatory_selection"];
        assert_eq!(selection_schema["required"], json!(["session_id"]));
        assert_eq!(selection_schema["additionalProperties"], false);
        assert_eq!(
            selection_schema["properties"]["session_id"]["type"],
            "string"
        );
        assert_eq!(
            selection_schema["properties"]["timeline"]["oneOf"][1]["properties"]["tick"]["type"],
            "string"
        );
        assert_eq!(
            selection_schema["properties"]["region"]["oneOf"][1]["properties"]["index"]["maximum"],
            scriptbots_runtime::observatory::ATLAS_COLUMNS
                * scriptbots_runtime::observatory::ATLAS_ROWS
                - 1
        );
        let inspector_schema = &native_view_schema["properties"]["inspector"];
        assert_eq!(
            inspector_schema["required"],
            json!(["session_id", "agent_uid", "section"])
        );
        assert_eq!(inspector_schema["additionalProperties"], false);
        for field in ["session_id", "agent_uid"] {
            assert_eq!(inspector_schema["properties"][field]["type"], "string");
        }
        assert_eq!(inspector_schema["properties"]["page"]["minimum"], 1);
        assert_eq!(
            inspector_schema["properties"]["genome_offset"]["multipleOf"],
            scriptbots_runtime::channel::INSPECTOR_GENOME_PAGE_SIZE
        );
        let inventory_schema = &tools
            .iter()
            .find(|tool| tool.name == "experiment_run_artifacts")
            .unwrap()
            .input_schema;
        assert_eq!(inventory_schema["additionalProperties"], false);
        assert_eq!(
            inventory_schema["required"],
            json!(["experiment_id", "run_id"])
        );
        for field in ["experiment_id", "run_id"] {
            assert_eq!(inventory_schema["properties"][field]["minLength"], 1);
            assert_eq!(
                inventory_schema["properties"][field]["maxLength"],
                crate::experiment_runner::MAX_RUN_COMPONENT_BYTES,
            );
        }
        let inventory_path = "/api/v1/experiments/{experiment_id}/runs/{run_id}/artifacts";
        assert!(discovery.routes.iter().any(|path| path == inventory_path));
        assert!(
            discovery
                .schemas
                .iter()
                .any(|name| name == "ExperimentRunArtifactsDto")
        );
        let inventory_request: JsonRpcRequest = serde_json::from_value(json!({
            "jsonrpc":"2.0", "id":1, "method":"tools/call",
            "params":{"name":"experiment_run_artifacts", "lane":"command", "arguments":{
                "experiment_id":"saved", "run_id":"saved-baseline-seed7"
            }}
        }))
        .unwrap();
        assert_eq!(
            mcp_request_work_lane(&inventory_request),
            ControlWorkLane::Work
        );
        let inventory_openapi = serde_json::to_value(ApiDoc::openapi()).unwrap();
        assert_eq!(
            inventory_openapi["paths"][inventory_path]["get"]["responses"]["200"]["content"]["application/json"]
                ["schema"]["$ref"],
            "#/components/schemas/ExperimentRunArtifactsDto",
        );
        let schema = &tools
            .iter()
            .find(|tool| tool.name == "experiment_compare")
            .unwrap()
            .input_schema;
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(
            schema["required"],
            json!([
                "experiment_id",
                "baseline_variant",
                "challenger_variant",
                "metric"
            ])
        );
        assert_eq!(
            schema["properties"]["metric"]["enum"],
            json!(crate::experiment_runner::EXPERIMENT_ENDPOINT_METRICS)
        );
        for field in ["experiment_id", "baseline_variant", "challenger_variant"] {
            assert_eq!(schema["properties"][field]["minLength"], 1);
            assert_eq!(
                schema["properties"][field]["maxLength"],
                crate::experiment_runner::MAX_RUN_COMPONENT_BYTES
            );
        }
        let family_schema = &tools
            .iter()
            .find(|tool| tool.name == "experiment_compare_family")
            .unwrap()
            .input_schema;
        assert_eq!(family_schema["additionalProperties"], false);
        assert_eq!(
            family_schema["required"],
            json!([
                "experiment_id",
                "baseline_variant",
                "challenger_variants",
                "metrics"
            ]),
        );
        assert_eq!(
            family_schema["properties"]["challenger_variants"]["uniqueItems"],
            true
        );
        assert_eq!(
            family_schema["properties"]["challenger_variants"]["maxItems"],
            crate::control::MAX_EXPERIMENT_COMPARISON_CHALLENGERS,
        );
        assert_eq!(family_schema["properties"]["metrics"]["uniqueItems"], true);
        assert_eq!(
            family_schema["properties"]["metrics"]["items"]["enum"],
            json!(crate::experiment_runner::EXPERIMENT_ENDPOINT_METRICS),
        );
        let family_path = "/api/v1/experiments/{experiment_id}/compare-family";
        assert!(discovery.routes.iter().any(|path| path == family_path));
        assert!(
            discovery
                .schemas
                .iter()
                .any(|name| name == "ExperimentComparisonFamilyDto")
        );
        let family_openapi = serde_json::to_value(ApiDoc::openapi()).unwrap();
        assert_eq!(
            family_openapi["paths"][family_path]["post"]["responses"]["200"]["content"]["application/json"]
                ["schema"]["$ref"],
            "#/components/schemas/ExperimentComparisonFamilyDto",
        );
        let family_request: JsonRpcRequest = serde_json::from_value(json!({
            "jsonrpc":"2.0", "id":1, "method":"tools/call",
            "params":{"name":"experiment_compare_family", "lane":"command", "arguments":{
                "experiment_id":"saved", "baseline_variant":"baseline",
                "challenger_variants":["challenger"], "metrics":["alive_agents"]
            }}
        }))
        .unwrap();
        assert_eq!(
            mcp_request_work_lane(&family_request),
            ControlWorkLane::Work
        );
        let retry = &tools
            .iter()
            .find(|tool| tool.name == "experiment_retry_failed")
            .unwrap()
            .input_schema;
        assert_eq!(retry["additionalProperties"], false);
        assert_eq!(
            retry["required"],
            json!(["experiment_id", "expected_generation"])
        );
        assert_eq!(
            retry["properties"]["expected_generation"]["type"],
            "integer"
        );
        assert_eq!(retry["properties"]["expected_generation"]["minimum"], 0);
        assert!(
            discovery
                .routes
                .iter()
                .any(|path| path == "/api/v1/experiments/{experiment_id}/retry-failed")
        );
        assert!(
            discovery
                .schemas
                .iter()
                .any(|name| name == "ExperimentRetryFailedRequest")
        );
        let request: JsonRpcRequest = serde_json::from_value(json!({
            "jsonrpc":"2.0", "id":1, "method":"tools/call",
            "params":{"name":"experiment_retry_failed", "lane":"command", "arguments":{
                "experiment_id":"saved", "expected_generation":0
            }}
        }))
        .unwrap();
        assert_eq!(mcp_request_work_lane(&request), ControlWorkLane::Work);
        let openapi = serde_json::to_value(ApiDoc::openapi()).unwrap();
        let operation =
            &openapi["paths"]["/api/v1/experiments/{experiment_id}/retry-failed"]["post"];
        assert_eq!(operation["requestBody"]["required"], true);
        assert_eq!(
            operation["requestBody"]["content"]["application/json"]["schema"]["$ref"],
            "#/components/schemas/ExperimentRetryFailedRequest"
        );
        assert_eq!(
            openapi["components"]["schemas"]["ExperimentRetryFailedRequest"]["required"],
            json!(["expected_generation"])
        );
    }

    /// Collect the `/api/...` literal that follows each occurrence of `marker`.
    ///
    /// Used to read the router's route table and the `#[utoipa::path]` annotations
    /// straight out of this file's implementation half, so the conformance test
    /// below compares real registrations instead of a hand-copied list.
    fn api_paths_following(source: &str, marker: &str) -> BTreeSet<String> {
        let mut found = BTreeSet::new();
        let mut rest = source;
        while let Some(offset) = rest.find(marker) {
            rest = &rest[offset + marker.len()..];
            let Some(open) = rest.find('"') else {
                break;
            };
            // Only a literal that starts immediately after the marker (modulo
            // whitespace) belongs to it; anything else is unrelated code.
            if rest[..open].trim().is_empty() {
                let literal = &rest[open + 1..];
                if let Some(close) = literal.find('"') {
                    let value = &literal[..close];
                    if value.starts_with("/api/") {
                        found.insert(value.to_owned());
                    }
                }
            }
        }
        found
    }

    #[test]
    fn every_response_has_a_nonempty_description() {
        let openapi = serde_json::to_value(ApiDoc::openapi()).expect("serialize OpenAPI");
        fn resolve(openapi: &serde_json::Value, response: &serde_json::Value) -> serde_json::Value {
            if let Some(reference) = response.get("$ref").and_then(|value| value.as_str())
                && let Some(name) = reference.strip_prefix("#/components/responses/")
            {
                return openapi["components"]["responses"][name].clone();
            }
            response.clone()
        }
        fn has_description(resolved: &serde_json::Value) -> bool {
            resolved
                .get("description")
                .and_then(|value| value.as_str())
                .is_some_and(|text| !text.is_empty())
        }
        let methods = [
            "get", "put", "post", "delete", "options", "head", "patch", "trace",
        ];
        let mut misses: Vec<String> = Vec::new();
        if let Some(paths) = openapi["paths"].as_object() {
            for (path, item) in paths {
                let Some(item) = item.as_object() else {
                    continue;
                };
                for (method, operation) in item {
                    if !methods.contains(&method.as_str()) {
                        continue;
                    }
                    if let Some(responses) = operation
                        .get("responses")
                        .and_then(|value| value.as_object())
                    {
                        for (code, response) in responses {
                            if !has_description(&resolve(&openapi, response)) {
                                misses.push(format!("{method} {path} {code}"));
                            }
                        }
                    }
                }
            }
        }
        if let Some(component_responses) = openapi["components"]["responses"].as_object() {
            for (name, response) in component_responses {
                if !has_description(&resolve(&openapi, response)) {
                    misses.push(format!("components/responses/{name}"));
                }
            }
        }
        assert!(
            misses.is_empty(),
            "{} response(s) missing a non-empty description: {misses:?}",
            misses.len()
        );
    }

    /// The Swagger UI and `/api-docs/openapi.json` are the advertised control-API
    /// contract, so a handler that is routed but missing from `ApiDoc`'s `paths(...)`
    /// silently disappears from that contract (bd-01dg: eight endpoints, including the
    /// README-documented `/api/screenshot/ascii`, `/api/screenshot/png`, and
    /// `/api/ticks/ndjson`, had drifted out of the spec). Compare the three sets that
    /// must agree — routed, annotated, and published — rather than spot-checking names.
    #[test]
    fn test_openapi_spec_conformance() {
        // The test module mentions paths in assertions and fixtures; only the
        // implementation half of the file declares real routes.
        let implementation = include_str!("servers.rs")
            .split("#[cfg(test)]\nmod tests {")
            .next()
            .expect("split always yields the implementation prefix");

        let routed = api_paths_following(implementation, ".route(");
        let annotated = api_paths_following(implementation, "path = ");
        assert!(
            !routed.is_empty(),
            "route extraction found nothing; the router shape must have changed"
        );

        let spec = serde_json::to_value(ApiDoc::openapi()).expect("OpenAPI spec serializes");
        let published: BTreeSet<String> = spec["paths"]
            .as_object()
            .expect("OpenAPI documents always carry a paths object")
            .keys()
            .cloned()
            .collect();

        assert_eq!(
            annotated,
            routed,
            "every `#[utoipa::path]` annotation must describe a registered route and vice versa; \
             annotated-but-unrouted: {:?}, routed-but-unannotated: {:?}",
            annotated.difference(&routed).collect::<Vec<_>>(),
            routed.difference(&annotated).collect::<Vec<_>>()
        );
        assert_eq!(
            published,
            routed,
            "the published OpenAPI document must expose exactly the registered routes; \
             missing from spec: {:?}, present only in spec: {:?}",
            routed.difference(&published).collect::<Vec<_>>(),
            published.difference(&routed).collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn mcp_events_sse_stream_serves_endpoint_and_broadcasts_notifications() {
        let (handle, _receiver) = handle();
        let server = Arc::new(
            register_control_tools(ServerBuilder::new("test-mcp", "0.1.0"), handle).build(),
        );
        let runtime = mcp_context_test_runtime();
        let (notifications_tx, _) = tokio::sync::broadcast::channel::<JsonRpcRequest>(128);
        let session = Arc::new(Mutex::new(Session::new(
            server.info().clone(),
            server.capabilities().clone(),
        )));
        let state = McpHttpState {
            server,
            context_runtime: runtime,
            session,
            notification_sender: Arc::new(|_| {}),
            request_sender: RequestSender::new(
                Arc::new(PendingRequests::new()),
                Arc::new(|_| Err("no outbound channel".into())),
            ),
            notifications_tx: notifications_tx.clone(),
        };

        let response = handle_mcp_http_events(State(state)).await.into_response();
        let mut stream = response.into_body().into_data_stream();

        // 1. First event must be the MCP SSE endpoint discovery event.
        let first = stream.next().await.expect("first event").expect("ok");
        let first_str = String::from_utf8_lossy(&first);
        assert!(
            first_str.contains("event: endpoint"),
            "first event must be endpoint: {first_str}"
        );
        assert!(
            first_str.contains("/mcp"),
            "endpoint must point to /mcp: {first_str}"
        );

        // 2. Broadcast a notification on the channel.
        let notif = JsonRpcRequest {
            jsonrpc: std::borrow::Cow::Borrowed("2.0"),
            id: None,
            method: "notifications/tools/list_changed".to_string(),
            params: None,
        };
        notifications_tx.send(notif).expect("send notification");

        // 3. Second event must be the broadcast message.
        let second = stream.next().await.expect("second event").expect("ok");
        let second_str = String::from_utf8_lossy(&second);
        assert!(
            second_str.contains("event: message"),
            "second event must be message: {second_str}"
        );
        assert!(
            second_str.contains("notifications/tools/list_changed"),
            "message content: {second_str}"
        );
    }

    #[tokio::test]
    async fn rest_selection_get_and_post_lifecycle() {
        let (handle, _receiver) = handle();
        let state = ApiState {
            handle,
            scenario: None,
            presented_frame: empty_presented_frame(),
        };

        let initial = get_selection(State(state.clone()))
            .await
            .expect("get_selection");
        assert_eq!(initial.selected_count, 0);

        let body = SelectionUpdateRequestBody {
            mode: SelectionModeDto::Replace,
            agent_ids: vec![42],
            state: Some(SelectionStateDto::Selected),
        };
        let (status, receipt) = post_selection(State(state.clone()), HeaderMap::new(), Json(body))
            .await
            .expect("post_selection");
        assert_eq!(status, StatusCode::ACCEPTED);
        assert_eq!(receipt.application_state, "admitted");

        let current = get_selection(State(state)).await.expect("get_selection");
        assert!(current.revision >= initial.revision);
    }

    #[tokio::test]
    async fn rest_interventions_query_and_gap_reporting() {
        let (handle, _receiver) = handle();
        let state = ApiState {
            handle,
            scenario: None,
            presented_frame: empty_presented_frame(),
        };

        let poll = get_interventions(
            State(state.clone()),
            axum::extract::Query(InterventionsQuery { after_seq: None }),
        )
        .await
        .expect("get_interventions");
        assert!(!poll.gap_detected);

        let poll_seq = get_interventions(
            State(state),
            axum::extract::Query(InterventionsQuery { after_seq: Some(0) }),
        )
        .await
        .expect("get_interventions with after_seq");
        assert!(!poll_seq.gap_detected);
    }

    #[tokio::test]
    async fn control_work_capacity_stays_owned_after_running_caller_cancellation() {
        let slots = Arc::new(ControlWorkSlots::new(1, 1));
        let (entered, started) = tokio::sync::oneshot::channel();
        let (release, wait) = mpsc::channel();
        let worker_slots = Arc::clone(&slots);
        let worker = tokio::spawn(async move {
            worker_slots
                .run(ControlWorkLane::Work, move || {
                    entered.send(()).expect("worker started");
                    let _ = wait.recv();
                    Ok(())
                })
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), started)
            .await
            .expect("worker start deadline")
            .expect("worker entered");
        worker.abort();
        assert!(worker.await.expect_err("caller cancelled").is_cancelled());

        let executed = Arc::new(AtomicBool::new(false));
        let refused_executed = Arc::clone(&executed);
        let refusal = slots
            .run(ControlWorkLane::Work, move || {
                refused_executed.store(true, Ordering::SeqCst);
                Ok(())
            })
            .await
            .expect_err("running worker must still own the only slot");
        assert_eq!(refusal.status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(!executed.load(Ordering::SeqCst));
        assert_eq!(
            slots.run(ControlWorkLane::Command, || Ok(7)).await.unwrap(),
            7
        );

        release.send(()).expect("release running worker");
        let reclaimed = tokio::time::timeout(
            Duration::from_secs(5),
            Arc::clone(&slots.work).acquire_owned(),
        )
        .await
        .expect("worker completion deadline")
        .expect("slot reclaimed");
        drop(reclaimed);
        slots
            .run(ControlWorkLane::Work, move || {
                executed.store(true, Ordering::SeqCst);
                Ok(())
            })
            .await
            .expect("completed worker releases capacity");
    }

    #[test]
    fn control_work_disconnect_cancels_queued_mutation_before_admission() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .expect("one blocking worker");
        let (entered, started) = mpsc::sync_channel(1);
        let (release, wait) = mpsc::channel();
        let occupied = runtime.spawn_blocking(move || {
            entered.send(()).expect("occupied pool");
            let _ = wait.recv();
        });
        started
            .recv_timeout(Duration::from_secs(5))
            .expect("pool occupied");
        let slots = ControlWorkSlots::new(1, 1);
        let mutated = Arc::new(AtomicBool::new(false));
        let operation_mutated = Arc::clone(&mutated);
        let queued = runtime.block_on(async {
            let mut operation = Box::pin(slots.run(ControlWorkLane::Command, move || {
                operation_mutated.store(true, Ordering::SeqCst);
                Ok(())
            }));
            let blocked = tokio::time::timeout(Duration::from_millis(100), &mut operation).await;
            let reserved = slots.commands.available_permits();
            drop(operation);
            (blocked, reserved)
        });
        release.send(()).expect("release unrelated blocking work");
        runtime.block_on(occupied).expect("occupied worker joined");
        runtime
            .block_on(runtime.spawn_blocking(|| ()))
            .expect("queue drained");
        assert!(queued.0.is_err(), "fixture must really queue the mutation");
        assert_eq!(queued.1, 0, "queued work reserves its capacity");
        assert!(
            !mutated.load(Ordering::SeqCst),
            "disconnected queued work must not execute later"
        );
        assert_eq!(slots.commands.available_permits(), 1);
    }

    #[test]
    fn mcp_work_lane_cannot_be_selected_by_client_priority_fields() {
        for request in [
            json!({"jsonrpc":"2.0", "id":1, "method":"tools/call", "params":{
                "name":"narrative_search", "lane":"command", "arguments":{"priority":"command"}}}),
            json!({"jsonrpc":"2.0", "id":1, "method":"pause", "params":{"name":"pause"}}),
            json!({"jsonrpc":"2.0", "id":1, "method":"tools/call", "params":{"name":"unknown"}}),
            json!({"jsonrpc":"2.0", "id":1, "method":"tools/call", "params":{"name":["pause"]}}),
        ] {
            let request = serde_json::from_value(request).expect("JSON-RPC request");
            assert_eq!(mcp_request_work_lane(&request), ControlWorkLane::Work);
        }
        let request = serde_json::from_value(json!({
            "jsonrpc":"2.0", "id":1, "method":"tools/call", "params":{"name":"pause"}
        }))
        .expect("known owner command");
        assert_eq!(mcp_request_work_lane(&request), ControlWorkLane::Command);
    }

    #[tokio::test]
    async fn control_work_pressure_preserves_real_step_retry_and_mcp_refusal_identity() {
        let (handle, owner) = handle();
        let before = handle
            .read_snapshot()
            .expect("initial publication")
            .world
            .tick;
        let slots = ControlWorkSlots::new(1, 1);
        let busy_work = slots
            .try_admit(ControlWorkLane::Work)
            .expect("occupy work capacity");
        let state = mcp_http_test_state(handle.clone(), ServerBuilder::new("work-capacity", "0"));
        let initialize = serde_json::from_value(json!({
            "jsonrpc":"2.0", "id":1, "method":"initialize",
            "params":{"protocolVersion":"2024-11-05", "capabilities":{},
                "clientInfo":{"name":"work-capacity", "version":"0"}}
        }))
        .expect("initialize request");
        let response = dispatch_mcp_http_request(state.clone(), initialize, &slots).await;
        assert_eq!(response.status(), StatusCode::OK);

        let query = serde_json::from_value(json!({
            "jsonrpc":"2.0", "id":"refused-query", "method":"tools/call",
            "params":{"name":"narrative_search", "arguments":{"query":"birth"}}
        }))
        .expect("query request");
        let response = dispatch_mcp_http_request(state.clone(), query, &slots).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = axum::body::to_bytes(response.into_body(), 16_384)
            .await
            .expect("refusal body");
        let response: Value = serde_json::from_slice(&body).expect("JSON-RPC refusal");
        assert_eq!(response["id"], "refused-query");
        assert_eq!(response["error"]["code"], -32000);
        assert_eq!(response["error"]["data"]["retryable"], true);
        assert_eq!(response["error"]["data"]["operation_started"], false);

        let first_handle = handle.clone();
        let first = slots
            .run(ControlWorkLane::Command, move || {
                first_handle.step_count(1, Some("capacity-exact-step"))
            })
            .await
            .expect("work pressure leaves command admission available");
        owner.wait_applied(&first);
        let retry = serde_json::from_value(json!({
            "jsonrpc":"2.0", "id":3, "method":"tools/call", "params":{
                "name":"step", "arguments":{"count":1, "idempotency_key":"capacity-exact-step"}}
        }))
        .expect("exact retry request");
        let response = dispatch_mcp_http_request(state.clone(), retry, &slots).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 16_384)
            .await
            .expect("retry body");
        let response: Value = serde_json::from_slice(&body).expect("MCP response");
        let retried: CommandStatusDto = serde_json::from_str(
            response["result"]["content"][0]["text"]
                .as_str()
                .expect("command receipt text"),
        )
        .expect("canonical receipt");
        owner.wait_applied(&retried);
        assert_eq!(retried.command_id, first.command_id);
        assert_eq!(handle.read_snapshot().unwrap().world.tick, before + 1);

        let busy_commands = slots
            .try_admit(ControlWorkLane::Command)
            .expect("occupy command capacity");
        let notification = serde_json::from_value(json!({
            "jsonrpc":"2.0", "method":"notifications/initialized"
        }))
        .expect("notification");
        let response = dispatch_mcp_http_request(state, notification, &slots).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            axum::body::to_bytes(response.into_body(), 16_384)
                .await
                .unwrap()
                .is_empty()
        );
        drop((busy_work, busy_commands));
    }

    #[test]
    fn published_latest_tick_does_not_wait_for_the_blocking_pool() {
        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 64,
            world_height: 64,
            food_cell_size: 16,
            rng_seed: Some(42),
            persistence_interval: 0,
            closed: true,
            ..ScriptBotsConfig::default()
        })
        .expect("published read world");
        world
            .try_spawn_agent(scriptbots_core::AgentData::default())
            .expect("nonempty published population");
        world.step().expect("completed scientific tick");
        let owner = crate::control::tests::TestHost::spawn(world);
        let handle = owner.handle();
        let expected = handle.latest_summary().expect("published summary");
        assert_eq!(expected.tick.0, 1);
        assert_eq!(expected.agent_count, 1);
        let expected = TickSummaryDto::from(expected);
        let queued_handle = handle.clone();
        let websocket_handle = handle.clone();
        let mcp_state = mcp_http_test_state(
            handle.clone(),
            ServerBuilder::new("http-dispatch-test", "0"),
        );
        let state = ApiState {
            handle,
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let mut initial_world = WorldState::new(ScriptBotsConfig {
            world_width: 64,
            world_height: 64,
            food_cell_size: 16,
            rng_seed: Some(42),
            persistence_interval: 0,
            closed: true,
            ..ScriptBotsConfig::default()
        })
        .expect("initial read world");
        initial_world
            .try_spawn_agent(scriptbots_core::AgentData {
                age: 17,
                ..scriptbots_core::AgentData::default()
            })
            .expect("nonempty initial population");
        let initial_owner = crate::control::tests::TestHost::spawn(initial_world);
        let initial_handle = initial_owner.handle();
        let initial_snapshot = initial_handle.read_snapshot().expect("initial publication");
        assert!(initial_snapshot.completed_summary.is_none());
        assert!(initial_snapshot.summary_history.is_empty());
        let initial_expected = initial_handle.latest_summary().expect("initial summary");
        assert_eq!(initial_expected.tick.0, 0);
        assert_eq!(initial_expected.agent_count, 1);
        assert_eq!(initial_expected.max_age, 17);
        let initial_expected = TickSummaryDto::from(initial_expected);
        let initial_state = ApiState {
            handle: initial_handle,
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .expect("one-slot blocking pool");
        let (entered, started) = mpsc::sync_channel(1);
        let (release, wait) = mpsc::channel();
        let occupied = runtime.spawn_blocking(move || {
            entered.send(()).expect("occupied blocking slot");
            wait.recv().expect("release blocking slot");
        });
        started
            .recv_timeout(Duration::from_secs(5))
            .expect("blocking operation started");

        let (
            queued,
            initial_wait,
            initial_read,
            websocket_wait,
            websocket_command,
            mcp_wait,
            mcp_request,
            latest,
        ) = runtime.block_on(async {
            // This real queued operation must time out: otherwise the fixture
            // never occupied the pool and cannot discriminate the old handlers.
            let queued = tokio::time::timeout(
                Duration::from_millis(100),
                run_control(ControlWorkLane::Work, move || {
                    queued_handle.latest_summary()
                }),
            )
            .await;
            let mut initial_read = tokio::spawn(get_latest_tick_summary(State(initial_state)));
            let initial_wait =
                tokio::time::timeout(Duration::from_millis(100), &mut initial_read).await;
            let mut websocket_command = tokio::spawn(apply_ws_control_message(
                websocket_handle,
                "pause".to_owned(),
            ));
            let websocket_wait =
                tokio::time::timeout(Duration::from_millis(100), &mut websocket_command).await;
            let initialize = serde_json::from_value(json!({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "occupied-pool-test", "version": "0"}}
            }))
            .expect("MCP initialize request");
            let mut mcp_request = tokio::spawn(handle_mcp_http_request(
                State(mcp_state.clone()),
                Json(initialize),
            ));
            let mcp_wait = tokio::time::timeout(Duration::from_millis(100), &mut mcp_request).await;
            let latest = tokio::time::timeout(
                Duration::from_secs(1),
                get_latest_tick_summary(State(state)),
            )
            .await;
            (
                queued,
                initial_wait,
                initial_read,
                websocket_wait,
                websocket_command,
                mcp_wait,
                mcp_request,
                latest,
            )
        });

        // Release before asserting so the old handlers fail without leaving
        // queued work or a blocked thread behind during runtime teardown.
        release.send(()).expect("release unrelated blocking work");
        runtime.block_on(occupied).expect("blocking work joined");
        let initial_summary = runtime
            .block_on(initial_read)
            .expect("initial read task joined")
            .expect("initial summary handler")
            .0;
        let mcp_response = runtime.block_on(mcp_request).expect("MCP task joined");
        let mcp_body = runtime
            .block_on(axum::body::to_bytes(mcp_response.into_body(), 16_384))
            .expect("MCP response body");
        let mcp_response: Value = serde_json::from_slice(&mcp_body).expect("MCP response JSON");
        assert!(mcp_wait.is_err(), "MCP dispatch must use the occupied pool");
        assert!(mcp_response.get("error").is_none(), "{mcp_response}");
        assert_eq!(mcp_response["result"]["protocolVersion"], "2024-11-05");
        assert!(queued.is_err(), "the blocking pool was not occupied");
        assert!(
            initial_wait.is_err(),
            "the population-dependent initial read must use the occupied pool"
        );
        assert_eq!(initial_summary, initial_expected);
        let receipt = websocket_receipt(
            runtime
                .block_on(websocket_command)
                .expect("WebSocket command task joined"),
        );
        assert!(
            websocket_wait.is_err(),
            "WebSocket owner admission must use the occupied pool"
        );
        let applied = owner.wait_applied(&receipt);
        assert_eq!(applied.command_id, receipt.command_id);
        let pause = serde_json::from_value(json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "pause", "arguments": {}}
        }))
        .expect("MCP pause request");
        let pause_response =
            runtime.block_on(handle_mcp_http_request(State(mcp_state), Json(pause)));
        let pause_body = runtime
            .block_on(axum::body::to_bytes(pause_response.into_body(), 16_384))
            .expect("MCP pause body");
        let pause_response: Value = serde_json::from_slice(&pause_body).expect("MCP pause JSON");
        assert!(pause_response.get("error").is_none(), "{pause_response}");
        let receipt: CommandStatusDto = serde_json::from_str(
            pause_response["result"]["content"][0]["text"]
                .as_str()
                .expect("MCP receipt text"),
        )
        .expect("MCP owner receipt");
        let applied = owner.wait_applied(&receipt);
        assert_eq!(applied.command_id, receipt.command_id);
        let summary = latest
            .expect("published summary must bypass the occupied pool")
            .expect("latest summary handler")
            .0;
        assert_eq!(summary, expected);
    }

    fn websocket_receipt(reply: WsControlReply) -> CommandStatusDto {
        assert_eq!(reply.protocol_version, WS_CONTROL_PROTOCOL_VERSION);
        match reply.outcome {
            WsControlOutcome::Receipt { receipt } => receipt,
            WsControlOutcome::StepBatch { batch } => {
                panic!("expected one command receipt, got batch {}", batch.batch_id)
            }
            WsControlOutcome::Error { status, message } => {
                panic!("expected owner receipt, got {status}: {message}")
            }
        }
    }

    #[test]
    fn websocket_control_messages_return_owner_receipts() {
        let world = WorldState::new(ScriptBotsConfig {
            world_width: 64,
            world_height: 64,
            food_cell_size: 16,
            rng_seed: Some(42),
            persistence_interval: 0,
            closed: true,
            ..ScriptBotsConfig::default()
        })
        .expect("WebSocket command world");
        let owner = crate::control::tests::TestHost::spawn(world);
        let handle = owner.handle();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("WebSocket command runtime");

        for message in [
            "pause",
            "{\"command\":\"speed\",\"speed\":2}",
            "step",
            "resume",
            "pause",
        ] {
            let receipt = websocket_receipt(
                runtime.block_on(apply_ws_control_message(handle.clone(), message.to_owned())),
            );
            let applied = owner.wait_applied(&receipt);
            assert_eq!(applied.command_id, receipt.command_id);
            let snapshot = handle.read_snapshot().expect("applied publication");
            match message {
                "pause" => assert!(snapshot.playback.paused),
                "resume" => assert!(!snapshot.playback.paused),
                "step" => assert_eq!(snapshot.world.tick, 1),
                _ => assert_eq!(snapshot.playback.speed_multiplier, 2.0),
            }
        }
        let before = handle.read_snapshot().expect("before invalid commands");
        for message in [
            "unknown",
            "{",
            "{\"command\":\"speed\"}",
            r#"{"command":"speed","speed":-1}"#,
            r#"{"command":"speed","speed":1e100}"#,
            r#"{"command":"step","protocol_version":2}"#,
            r#"{"command":"step","request_id":"  "}"#,
            r#"{"command":"step","speed":2}"#,
            r#"{"command":"step","count":2}"#,
            r#"{"command":"status"}"#,
        ] {
            let reply =
                runtime.block_on(apply_ws_control_message(handle.clone(), message.to_owned()));
            let wire = serde_json::to_value(&reply).expect("error reply JSON");
            assert_eq!(wire["type"], "error", "{message}: {wire}");
            assert_eq!(wire["status"], 400, "{message}: {wire}");
            assert!(
                wire["message"]
                    .as_str()
                    .is_some_and(|message| !message.is_empty())
            );
        }
        let after = handle.read_snapshot().expect("after invalid commands");
        assert_eq!(after.world, before.world);
        assert_eq!(after.revisions, before.revisions);
        assert_eq!(
            handle
                .read_snapshot()
                .expect("unchanged playback")
                .playback
                .speed_multiplier,
            2.0
        );
    }

    #[test]
    fn websocket_pause_rules_require_complete_exact_source_and_rule_fields() {
        let valid = json!({
            "protocol_version": 1,
            "request_id": "native-rule-edit",
            "command": "pause_rules",
            "session_id": u64::MAX.to_string(),
            "expected_config_revision": "9007199254740993",
            "rules": {
                "auto_pause_on_spike_hit": true,
                "auto_pause_age_above": u32::MAX,
                "auto_pause_population_below": 0,
            },
        });
        let parsed = parse_ws_control_message(&valid.to_string()).unwrap();
        assert_eq!(parsed.session_id.as_deref(), Some("18446744073709551615"));
        assert_eq!(
            parsed.expected_config_revision.as_deref(),
            Some("9007199254740993")
        );
        assert_eq!(
            parsed.rules.unwrap(),
            scriptbots_core::ControlSettings {
                auto_pause_on_spike_hit: true,
                auto_pause_age_above: Some(u32::MAX),
                auto_pause_population_below: Some(0),
            }
        );
        let mut disabled = valid.clone();
        disabled["rules"] = json!({
            "auto_pause_on_spike_hit": false,
            "auto_pause_age_above": null,
            "auto_pause_population_below": null,
        });
        assert_eq!(
            parse_ws_control_message(&disabled.to_string())
                .unwrap()
                .rules
                .unwrap(),
            scriptbots_core::ControlSettings::default()
        );

        for field in valid.as_object().unwrap().keys() {
            let mut missing = valid.clone();
            missing.as_object_mut().unwrap().remove(field);
            assert!(
                parse_ws_control_message(&missing.to_string()).is_err(),
                "missing {field}"
            );
        }
        for field in valid["rules"].as_object().unwrap().keys() {
            let mut missing = valid.clone();
            missing["rules"].as_object_mut().unwrap().remove(field);
            assert!(
                parse_ws_control_message(&missing.to_string()).is_err(),
                "missing {field}"
            );
        }
        for field in [
            "speed",
            "command_id",
            "count",
            "idempotency_key",
            "unrecognized",
        ] {
            let mut extra = valid.clone();
            extra[field] = Value::Null;
            assert!(
                parse_ws_control_message(&extra.to_string()).is_err(),
                "extra {field}"
            );
        }
        let mut extra_rule = valid.clone();
        extra_rule["rules"]["future_condition"] = Value::Null;
        assert!(parse_ws_control_message(&extra_rule.to_string()).is_err());
        for field in ["session_id", "expected_config_revision"] {
            for invalid in [
                json!(0),
                json!(null),
                json!("01"),
                json!("+1"),
                json!("18446744073709551616"),
                json!(" 1"),
                json!("1.0"),
            ] {
                let mut request = valid.clone();
                request[field] = invalid;
                assert!(
                    parse_ws_control_message(&request.to_string()).is_err(),
                    "{field}: {request}"
                );
            }
        }
        for field in ["auto_pause_age_above", "auto_pause_population_below"] {
            for invalid in [
                json!(-1),
                json!(1.5),
                json!(4294967296_u64),
                json!("1"),
                json!(false),
            ] {
                let mut request = valid.clone();
                request["rules"][field] = invalid;
                assert!(
                    parse_ws_control_message(&request.to_string()).is_err(),
                    "{field}: {request}"
                );
            }
        }
        for invalid in [json!(null), json!(0), json!("true")] {
            let mut request = valid.clone();
            request["rules"]["auto_pause_on_spike_hit"] = invalid;
            assert!(parse_ws_control_message(&request.to_string()).is_err());
        }
        for invalid in [json!(""), json!(" edited-key "), json!(null)] {
            let mut request = valid.clone();
            request["request_id"] = invalid;
            assert!(parse_ws_control_message(&request.to_string()).is_err());
        }
        for field in ["rules", "expected_config_revision"] {
            let mut request = json!({"command": "step"});
            request[field] = Value::Null;
            assert!(parse_ws_control_message(&request.to_string()).is_err());
        }
    }

    #[test]
    fn websocket_pause_rules_return_owner_receipts_and_recover_without_resubmission() {
        let (handle, owner) = handle();
        let before = handle.read_snapshot().unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let key = "native-pause-edit-with-lost-reply";
        let request = json!({
            "protocol_version": 1,
            "request_id": key,
            "command": "pause_rules",
            "session_id": before.session_id.get().to_string(),
            "expected_config_revision": before.revisions.config.get().to_string(),
            "rules": {
                "auto_pause_on_spike_hit": true,
                "auto_pause_age_above": 123,
                "auto_pause_population_below": 7,
            },
        });
        let admission = websocket_receipt(runtime.block_on(apply_ws_control_message(
            handle.clone(),
            request.to_string(),
        )));
        let applied = owner.wait_applied(&admission);
        let after = handle.read_snapshot().unwrap();
        let mut expected = before.config.as_ref().clone();
        expected.control = scriptbots_core::ControlSettings {
            auto_pause_on_spike_hit: true,
            auto_pause_age_above: Some(123),
            auto_pause_population_below: Some(7),
        };
        assert_eq!(after.config.as_ref(), &expected);
        assert_eq!(after.world.tick, before.world.tick);
        assert_eq!(after.playback, before.playback);

        let recovery = json!({
            "protocol_version": 1,
            "request_id": "recover-native-rule-edit",
            "command": "status_by_key",
            "idempotency_key": key,
            "session_id": before.session_id.get().to_string(),
        });
        let recovered = websocket_receipt(runtime.block_on(apply_ws_control_message(
            handle.clone(),
            recovery.to_string(),
        )));
        assert_eq!(recovered.command_id, applied.command_id);
        assert_eq!(recovered.application_state, "applied");
        assert_eq!(recovered.config_revision, after.revisions.config.get());
        assert!(Arc::ptr_eq(&after, &handle.read_snapshot().unwrap()));
        let status = serde_json::to_value(handle.remote_owner_status().unwrap()).unwrap();
        assert_eq!(status["pauseRules"], request["rules"]);
        assert!(status["autoPauseReason"].is_null());

        let mut stale = request.clone();
        stale["request_id"] = json!("stale-rule-edit");
        let refusal = runtime.block_on(apply_ws_control_message(handle.clone(), stale.to_string()));
        assert!(matches!(
            refusal.outcome,
            WsControlOutcome::Error { status: 409, .. }
        ));
        let mut foreign = request;
        foreign["request_id"] = json!("foreign-rule-edit");
        foreign["session_id"] = json!("18446744073709551615");
        foreign["expected_config_revision"] = json!(after.revisions.config.get().to_string());
        let refusal = runtime.block_on(apply_ws_control_message(
            handle.clone(),
            foreign.to_string(),
        ));
        assert!(matches!(
            refusal.outcome,
            WsControlOutcome::Error { status: 409, .. }
        ));
        assert!(Arc::ptr_eq(&after, &handle.read_snapshot().unwrap()));
    }

    #[test]
    fn websocket_status_by_key_recovers_lost_reply_without_resubmission() {
        let (handle, owner) = handle();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("WebSocket recovery runtime");
        let key = "lost-first-step-reply";
        let expected_id = handle
            .prepare_control_command(scriptbots_core::ControlCommand::Step, Some(key))
            .unwrap()
            .command_id
            .to_string();
        let lost = runtime.block_on(apply_ws_control_message(
            handle.clone(),
            json!({"protocol_version": 1, "request_id": key, "command": "step"}).to_string(),
        ));
        drop(lost);
        let applied = owner.wait_finished(&expected_id);
        assert_eq!(applied.application_state, "applied");
        assert_eq!(applied.applied_tick, Some(1));
        let before = handle.read_snapshot().unwrap();
        let session = handle.session_id().get().to_string();

        for index in 0..3 {
            let request_id = format!("recover-lost-step-{index}");
            let reply = runtime.block_on(apply_ws_control_message(
                owner.handle(),
                json!({
                    "protocol_version": 1,
                    "request_id": request_id,
                    "command": "status_by_key",
                    "idempotency_key": key,
                    "session_id": session
                })
                .to_string(),
            ));
            assert_eq!(reply.request_id.as_deref(), Some(request_id.as_str()));
            assert_eq!(websocket_receipt(reply), applied);
        }
        for (lookup_key, lookup_session, expected_status) in [
            ("never-admitted", session.clone(), 404),
            (key, (handle.session_id().get() + 1).to_string(), 409),
        ] {
            let reply = runtime.block_on(apply_ws_control_message(
                handle.clone(),
                json!({
                    "protocol_version": 1,
                    "request_id": "refused-lookup",
                    "command": "status_by_key",
                    "idempotency_key": lookup_key,
                    "session_id": lookup_session
                })
                .to_string(),
            ));
            let wire = serde_json::to_value(reply).unwrap();
            assert_eq!(wire["request_id"], "refused-lookup");
            assert_eq!(wire["type"], "error");
            assert_eq!(wire["status"], expected_status);
        }
        let after = handle.read_snapshot().unwrap();
        assert_eq!(after.world, before.world);
        assert_eq!(after.revisions, before.revisions);
        assert_eq!(after.last_applied_command, before.last_applied_command);
        assert_eq!(after.command_queue_depth, 0);
        let next = handle.pause(None).unwrap();
        assert_eq!(
            next.admission_sequence,
            applied.admission_sequence.map(|sequence| sequence + 1)
        );
        owner.wait_applied(&next);
        assert_eq!(handle.status().unwrap().tick, 1);
    }

    #[test]
    fn websocket_status_by_key_never_reapplies_after_volatile_history_eviction() {
        let world = WorldState::new(ScriptBotsConfig {
            world_width: 64,
            world_height: 64,
            food_cell_size: 16,
            rng_seed: Some(42),
            persistence_interval: 0,
            population_minimum: 0,
            population_spawn_interval: 0,
            closed: true,
            ..ScriptBotsConfig::default()
        })
        .expect("bounded recovery world");
        let owner = crate::control::tests::TestHost::spawn_with_command_history(world, 1);
        let handle = owner.handle();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("bounded recovery runtime");
        let key = "evicted-step-reply";
        let expected_id = handle
            .prepare_control_command(scriptbots_core::ControlCommand::Step, Some(key))
            .unwrap()
            .command_id
            .to_string();
        drop(runtime.block_on(apply_ws_control_message(
            handle.clone(),
            json!({"protocol_version": 1, "request_id": key, "command": "step"}).to_string(),
        )));
        owner.wait_finished(&expected_id);
        let mut later = Vec::new();
        for index in 0..3 {
            let receipt = websocket_receipt(
                runtime.block_on(apply_ws_control_message(
                    handle.clone(),
                    json!({
                        "protocol_version": 1,
                        "request_id": format!("later-step-{index}"),
                        "command": "step"
                    })
                    .to_string(),
                )),
            );
            later.push(owner.wait_applied(&receipt));
        }
        assert!(
            handle.command_status(&expected_id).unwrap().is_none(),
            "both the actual owner history and its channel mirror must evict the original"
        );
        let before = handle.read_snapshot().unwrap();
        assert_eq!(before.world.tick, 4);
        for index in 0..3 {
            let reply = runtime.block_on(apply_ws_control_message(
                owner.handle(),
                json!({
                    "protocol_version": 1,
                    "request_id": format!("recover-evicted-step-{index}"),
                    "command": "status_by_key",
                    "idempotency_key": key,
                    "session_id": handle.session_id().get().to_string()
                })
                .to_string(),
            ));
            let wire = serde_json::to_value(reply).unwrap();
            assert_eq!(wire["type"], "error");
            assert_eq!(wire["status"], 404);
        }
        let after = handle.read_snapshot().unwrap();
        assert_eq!(after.world, before.world);
        assert_eq!(after.revisions, before.revisions);
        assert_eq!(after.last_applied_command, before.last_applied_command);
        assert_eq!(after.command_queue_depth, 0);
        let next = handle.pause(None).unwrap();
        assert_eq!(
            next.admission_sequence,
            later
                .last()
                .unwrap()
                .admission_sequence
                .map(|sequence| sequence + 1),
            "absent lookups must not consume any admission order"
        );
        owner.wait_applied(&next);
        assert_eq!(handle.status().unwrap().tick, 4);
    }

    #[test]
    fn websocket_status_by_key_requires_an_exact_session_scoped_read_shape() {
        let valid = json!({
            "protocol_version": 1,
            "request_id": "read-original",
            "command": "status_by_key",
            "idempotency_key": "original-step",
            "session_id": u64::MAX.to_string()
        });
        assert!(parse_ws_control_message(&valid.to_string()).is_ok());
        for missing in [
            "protocol_version",
            "request_id",
            "idempotency_key",
            "session_id",
        ] {
            let mut request = valid.clone();
            request.as_object_mut().unwrap().remove(missing);
            assert!(parse_ws_control_message(&request.to_string()).is_err());
        }
        for (field, value) in [
            ("command_id", json!("00000000000000000000000000000001")),
            ("speed", json!(1.0)),
            ("count", json!(1)),
            ("batch_id", json!("batch")),
            ("offset", json!(0)),
            ("limit", json!(1)),
        ] {
            for value in [value, Value::Null] {
                let mut request = valid.clone();
                request[field] = value;
                assert!(parse_ws_control_message(&request.to_string()).is_err());
            }
        }
        for session in [
            Value::Null,
            json!(1),
            json!(""),
            json!("01"),
            json!("+1"),
            json!("1 "),
            json!("1.0"),
            json!("18446744073709551616"),
        ] {
            let mut request = valid.clone();
            request["session_id"] = session;
            assert!(parse_ws_control_message(&request.to_string()).is_err());
        }
        for key in [json!(""), json!("k".repeat(1025)), json!("read-original")] {
            let mut request = valid.clone();
            request["idempotency_key"] = key;
            assert!(parse_ws_control_message(&request.to_string()).is_err());
        }
        for command in [
            json!({"command": "step"}),
            json!({"command": "status", "command_id": "00000000000000000000000000000001"}),
            json!({"command": "step_batch_create", "count": 1}),
            json!({"command": "step_batch_advance", "batch_id": "retained"}),
            json!({"command": "step_batch_status", "batch_id": "retained"}),
        ] {
            for session in [json!("1"), Value::Null] {
                let mut request = command.clone();
                request["session_id"] = session;
                assert!(parse_ws_control_message(&request.to_string()).is_err());
            }
        }
    }

    #[test]
    fn websocket_control_bounds_apply_before_parsing_or_dispatch() {
        let message = r#"{"command":"step","protocol_version":1,"request_id":"bounded"}"#;
        for len in [
            MAX_WS_CONTROL_MESSAGE_BYTES - 1,
            MAX_WS_CONTROL_MESSAGE_BYTES,
        ] {
            let padded = format!("{message}{}", " ".repeat(len - message.len()));
            assert!(parse_ws_control_message(&padded).is_ok());
        }
        let oversized = format!(
            "{message}{}",
            " ".repeat(MAX_WS_CONTROL_MESSAGE_BYTES + 1 - message.len())
        );
        assert_eq!(
            parse_ws_control_message(&oversized).unwrap_err().status,
            StatusCode::PAYLOAD_TOO_LARGE
        );
        for len in [1023, 1024, 1025] {
            let message = json!({"command":"step", "request_id":"k".repeat(len)}).to_string();
            assert_eq!(parse_ws_control_message(&message).is_ok(), len <= 1024);
        }
        // Same normalization as keyed HTTP/MCP commands; no generated identity
        // is introduced for a client that did not supply one.
        assert_eq!(parse_ws_control_message("step").unwrap().request_id, None);
        assert_eq!(
            parse_ws_control_message(r#"{"command":"step","request_id":" retry "}"#)
                .unwrap()
                .request_id
                .as_deref(),
            Some("retry")
        );
    }

    #[test]
    fn websocket_disconnect_cancels_control_work_still_queued_on_the_blocking_pool() {
        let (handle, owner) = handle();
        let envelope = handle
            .prepare_control_command(
                scriptbots_core::ControlCommand::Step,
                Some("disconnected-queued-step"),
            )
            .expect("stable disconnected request identity");
        let command_id = envelope.command_id.to_string();
        let request_handle = handle.clone();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .expect("one-slot WebSocket blocking pool");
        let (entered, started) = mpsc::sync_channel(1);
        let (release, wait) = mpsc::channel();
        let occupied = runtime.spawn_blocking(move || {
            entered.send(()).expect("blocking slot occupied");
            let _ = wait.recv();
        });
        started
            .recv_timeout(Duration::from_secs(5))
            .expect("blocking work started");
        let (was_waiting, cancelled) = runtime.block_on(async {
            let mut request = tokio::spawn(apply_ws_control_message(
                request_handle,
                r#"{"protocol_version":1,"command":"step","request_id":"disconnected-queued-step"}"#
                    .to_owned(),
            ));
            let was_waiting = tokio::time::timeout(Duration::from_millis(100), &mut request)
                .await
                .is_err();
            request.abort();
            let cancelled = request.await.is_err_and(|error| error.is_cancelled());
            (was_waiting, cancelled)
        });
        // Unblock and join before asserting, including on the old detached-task
        // implementation, so the failing control cannot strand runtime teardown.
        release.send(()).expect("release occupied blocking slot");
        runtime.block_on(occupied).expect("blocking work joined");
        runtime
            .block_on(runtime.spawn_blocking(|| ()))
            .expect("blocking queue drained after cancellation");
        let status = handle
            .command_status(&command_id)
            .expect("authoritative absent-command lookup");
        assert!(was_waiting, "the command must encounter the occupied pool");
        assert!(cancelled, "disconnect must drop the pending command future");
        assert!(
            status.is_none(),
            "queued work survived disconnect: {status:?}"
        );
        assert_eq!(owner.handle().status().unwrap().tick, 0);
    }

    #[test]
    fn websocket_projection_capacity_survives_cancellation_and_timeout_until_worker_exit() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(2)
            .build()
            .unwrap();
        runtime.block_on(async {
            for expire in [false, true] {
                let slots = Arc::new(tokio::sync::Semaphore::new(1));
                let (entered, started) = tokio::sync::oneshot::channel();
                let (release, wait) = mpsc::channel();
                let projection =
                    tokio::spawn(run_remote_projection(Arc::clone(&slots), move || {
                        entered.send(()).expect("actual projection worker entered");
                        wait.recv_timeout(Duration::from_secs(10))
                            .map_err(|error| RemoteSubscriptionError::Request(error.to_string()))?;
                        Ok(())
                    }));
                started.await.unwrap();
                let caller_finished = if expire {
                    projection.await.unwrap().is_err_and(|error| {
                        error.status == StatusCode::SERVICE_UNAVAILABLE
                            && error.message.contains("projection deadline exceeded")
                    })
                } else {
                    projection.abort();
                    projection.await.is_err_and(|error| error.is_cancelled())
                };

                // The pool has another real thread available. Only the production
                // admission permit can prevent this successor from entering it.
                let (successor_entered, mut successor_started) = tokio::sync::oneshot::channel();
                let successor =
                    tokio::spawn(run_remote_projection(Arc::clone(&slots), move || {
                        successor_entered.send(()).unwrap();
                        Ok(())
                    }));
                let entered_early =
                    tokio::time::timeout(Duration::from_millis(100), &mut successor_started)
                        .await
                        .is_ok();
                let retained_while_running = slots.available_permits();

                // Release actual work before any assertion can unwind the runtime.
                release.send(()).unwrap();
                let successor_result = successor.await.unwrap();
                assert!(
                    caller_finished,
                    "caller outcome must match cancellation/timeout"
                );
                assert!(
                    !entered_early,
                    "cancelled caller released a running worker's slot"
                );
                assert_eq!(retained_while_running, 0);
                successor_result.unwrap();
                assert_eq!(slots.available_permits(), 1);
            }
        });
    }

    #[test]
    fn websocket_projection_cancelled_before_admission_never_enters_the_blocking_pool() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let slots = Arc::new(tokio::sync::Semaphore::new(1));
            let held = Arc::clone(&slots).try_acquire_owned().unwrap();
            let entered = Arc::new(AtomicBool::new(false));
            let observed = Arc::clone(&entered);
            let mut projection =
                tokio::spawn(run_remote_projection(Arc::clone(&slots), move || {
                    observed.store(true, Ordering::SeqCst);
                    Ok(())
                }));
            let waited = tokio::time::timeout(Duration::from_millis(100), &mut projection)
                .await
                .is_err();
            projection.abort();
            let cancelled = projection.await.is_err_and(|error| error.is_cancelled());
            drop(held);
            run_remote_projection(Arc::clone(&slots), || Ok(()))
                .await
                .unwrap();
            assert!(waited, "exhausted admission must not start projection work");
            assert!(cancelled);
            assert!(!entered.load(Ordering::SeqCst));
            assert_eq!(slots.available_permits(), 1);

            slots.close();
            let refused = run_remote_projection(Arc::clone(&slots), || Ok(())).await;
            assert_eq!(refused.unwrap_err().status, StatusCode::SERVICE_UNAVAILABLE);
        });
    }

    #[test]
    fn websocket_completed_projection_retains_capacity_until_its_frames_are_dropped() {
        let (handle, owner) = handle();
        let snapshot = handle.read_snapshot().unwrap();
        let digest = owner.port.scientific_digest_v1().unwrap();
        let request = RemoteSubscriptionRequest::parse(
            r#"{"protocol_version":1,"command":"subscribe","channels":["telemetry"],"max_fps":60}"#,
        )
        .unwrap();
        let subscription = RemoteSubscription::new(&request, &snapshot).unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let slots = Arc::new(tokio::sync::Semaphore::new(1));
            let completed = prepare_remote_frames(
                subscription.clone(),
                Arc::clone(&snapshot),
                Vec::new(),
                Arc::clone(&slots),
            )
            .await
            .unwrap();
            assert_eq!(completed.value.len(), 1);
            let expected = completed.value[0].bytes.clone();
            let encoded = scriptbots_runtime::remote::decode_remote_frame(&expected).unwrap();
            assert_eq!(
                encoded.identity,
                scriptbots_runtime::remote::RemoteFrameIdentity::from(snapshot.as_ref())
            );
            assert_eq!(slots.available_permits(), 0);

            // These are complete real encoded frames. A fast producer cannot
            // replace their admission merely because a slow socket has not
            // finished sending them yet.
            let mut successor = tokio::spawn(prepare_remote_frames(
                subscription,
                Arc::clone(&snapshot),
                Vec::new(),
                Arc::clone(&slots),
            ));
            let waited = tokio::time::timeout(Duration::from_millis(100), &mut successor)
                .await
                .is_err();
            drop(completed);
            let delivered = successor.await.unwrap().unwrap();
            assert!(
                waited,
                "completed output released its admission before delivery/drop"
            );
            assert_eq!(delivered.value.len(), 1);
            assert_eq!(delivered.value[0].bytes, expected);
            assert_eq!(slots.available_permits(), 0);
            drop(delivered);
            assert_eq!(slots.available_permits(), 1);
        });
        assert_eq!(owner.port.scientific_digest_v1().unwrap(), digest);
    }

    fn connect_websocket(address: SocketAddr) -> TcpStream {
        let mut socket = TcpStream::connect(address).expect("connect WebSocket client");
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("WebSocket read bound");
        socket
            .set_write_timeout(Some(Duration::from_secs(5)))
            .expect("WebSocket write bound");
        write!(socket,
            "GET /api/ws/stream HTTP/1.1\r\nHost: {address}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
        ).expect("write real upgrade");
        let mut header = Vec::new();
        while !header.ends_with(b"\r\n\r\n") {
            let mut byte = [0];
            socket.read_exact(&mut byte).expect("read upgrade response");
            header.push(byte[0]);
            assert!(header.len() <= 4096, "bounded upgrade header");
        }
        assert!(
            String::from_utf8(header)
                .unwrap()
                .starts_with("HTTP/1.1 101")
        );
        socket
    }

    fn send_websocket_text(socket: &mut TcpStream, text: &str) {
        let mask = [0x12, 0x34, 0x56, 0x78];
        let mut frame = vec![0x81];
        let len = text.len();
        if len < 126 {
            frame.push(0x80 | u8::try_from(len).unwrap());
        } else {
            frame.push(0x80 | 126);
            frame.extend_from_slice(
                &u16::try_from(len)
                    .expect("bounded test message")
                    .to_be_bytes(),
            );
        }
        frame.extend_from_slice(&mask);
        frame.extend(
            text.bytes()
                .enumerate()
                .map(|(index, byte)| byte ^ mask[index % 4]),
        );
        socket.write_all(&frame).expect("write masked client frame");
    }

    fn read_remote_websocket_message(socket: &mut TcpStream) -> (u8, Vec<u8>) {
        let mut header = [0; 2];
        socket
            .read_exact(&mut header)
            .expect("actual server frame header");
        assert_eq!(header[0] & 0x80, 0x80);
        assert_eq!(header[1] & 0x80, 0);
        let len = match header[1] & 0x7f {
            126 => {
                let mut length = [0; 2];
                socket.read_exact(&mut length).unwrap();
                usize::from(u16::from_be_bytes(length))
            }
            127 => {
                let mut length = [0; 8];
                socket.read_exact(&mut length).unwrap();
                usize::try_from(u64::from_be_bytes(length)).unwrap()
            }
            len => usize::from(len),
        };
        assert!(len <= scriptbots_runtime::remote::REMOTE_MAX_FRAME_BYTES);
        let mut payload = vec![0; len];
        socket
            .read_exact(&mut payload)
            .expect("actual server frame payload");
        (header[0] & 0x0f, payload)
    }

    fn read_remote_json(socket: &mut TcpStream, negotiated: bool) -> Value {
        for _ in 0..16 {
            let (opcode, payload) = read_remote_websocket_message(socket);
            if opcode == 1 {
                let json: Value = serde_json::from_slice(&payload).unwrap();
                if json["type"] != "stream_rate" {
                    return json;
                }
            } else {
                assert_eq!(opcode, 2);
                if negotiated {
                    let frame = scriptbots_runtime::remote::decode_remote_frame(&payload)
                        .expect("negotiated binary frame");
                    acknowledge_remote_frame(socket, &frame);
                } else {
                    postcard::from_bytes::<TickSummaryDto>(&payload)
                        .expect("only initial legacy telemetry before acknowledgment");
                }
            }
        }
        panic!("no JSON response in bounded frame count");
    }

    fn read_remote_binary(socket: &mut TcpStream) -> RemoteFrame {
        for _ in 0..16 {
            let (opcode, payload) = read_remote_websocket_message(socket);
            if opcode == 2 {
                let frame = scriptbots_runtime::remote::decode_remote_frame(&payload)
                    .expect("actual SBWS frame");
                acknowledge_remote_frame(socket, &frame);
                return frame;
            }
            assert_eq!(opcode, 1);
            let notice: Value = serde_json::from_slice(&payload).unwrap();
            assert_eq!(notice["type"], "stream_rate", "unexpected JSON {notice}");
        }
        panic!("no binary frame in bounded frame count");
    }

    fn acknowledge_remote_frame(socket: &mut TcpStream, frame: &RemoteFrame) {
        let channel = match &frame.payload {
            scriptbots_runtime::remote::RemoteFramePayload::Canvas(_) => "canvas",
            scriptbots_runtime::remote::RemoteFramePayload::Telemetry(_) => "telemetry",
            scriptbots_runtime::remote::RemoteFramePayload::Events(_) => "events",
        };
        let mut ack = json!({
            "protocol_version":1, "command":"stream_ack", "channel":channel,
            "session_id":frame.identity.session_id.to_string(),
            "publication_revision":frame.identity.publication_revision.to_string(),
        });
        if let scriptbots_runtime::remote::RemoteFramePayload::Events(page) = &frame.payload {
            ack["after_event"] = json!(page.next_after_event().to_string());
        }
        send_websocket_text(socket, &ack.to_string());
    }

    #[test]
    fn websocket_pending_projection_keeps_acks_controls_and_replacement_live() {
        use scriptbots_runtime::remote::{RemoteFrameIdentity, RemoteFramePayload};

        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 64,
            world_height: 64,
            food_cell_size: 16,
            rng_seed: Some(42),
            persistence_interval: 0,
            closed: true,
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        world
            .try_spawn_agent(scriptbots_core::AgentData::default())
            .unwrap();
        let owner = crate::control::tests::TestHost::spawn(world);
        let handle = owner.handle();
        let state = ApiState {
            handle: handle.clone(),
            scenario: None,
            presented_frame: empty_presented_frame(),
        };
        // Isolate this listener's actual projection admission from parallel
        // tests while running the same socket loop, codec and owner boundary.
        let slots = Arc::new(tokio::sync::Semaphore::new(1));
        let mut held = None;
        let listener_slots = Arc::clone(&slots);
        let app = Router::new()
            .route(
                "/api/ws/stream",
                get(move |ws: WebSocketUpgrade, State(state): State<ApiState>| {
                    let slots = Arc::clone(&listener_slots);
                    async move {
                        ws.max_message_size(MAX_WS_CONTROL_MESSAGE_BYTES)
                            .max_frame_size(MAX_WS_CONTROL_MESSAGE_BYTES)
                            .on_upgrade(move |socket| handle_ws_stream(socket, state, slots))
                    }
                }),
            )
            .with_state(state);
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let (shutdown, stopped) = tokio::sync::oneshot::channel();
        let server = thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                axum::serve(tokio::net::TcpListener::from_std(listener).unwrap(), app)
                    .with_graceful_shutdown(async {
                        let _ = stopped.await;
                    })
                    .await
                    .unwrap();
            });
        });
        let mut socket = connect_websocket(address);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            send_websocket_text(
                &mut socket,
                r#"{"protocol_version":1,"command":"subscribe","request_id":"before-projection-block","channels":["canvas","telemetry"],"max_fps":60}"#,
            );
            assert_eq!(read_remote_json(&mut socket, false)["type"], "subscribed");
            let (opcode, bytes) = read_remote_websocket_message(&mut socket);
            assert_eq!(opcode, 2);
            let canvas = scriptbots_runtime::remote::decode_remote_frame(&bytes).unwrap();
            assert!(matches!(canvas.payload, RemoteFramePayload::Canvas(_)));
            let (opcode, bytes) = read_remote_websocket_message(&mut socket);
            assert_eq!(opcode, 2);
            let telemetry = scriptbots_runtime::remote::decode_remote_frame(&bytes).unwrap();
            assert!(matches!(
                telemetry.payload,
                RemoteFramePayload::Telemetry(_)
            ));
            assert_eq!(canvas.identity, telemetry.identity);
            // Bytes can reach the client before the server finishes the send
            // branch and drops its completed-batch permit. Observe that release
            // instead of assuming socket delivery also completed the branch.
            let release_deadline = std::time::Instant::now() + WS_WRITE_TIMEOUT;
            held = Some(loop {
                match Arc::clone(&slots).try_acquire_owned() {
                    Ok(permit) => break permit,
                    Err(error) => {
                        assert!(
                            std::time::Instant::now() < release_deadline,
                            "completed initial batch retained its permit: {error}"
                        );
                        thread::sleep(Duration::from_millis(1));
                    }
                }
            });
            // Returning just canvas credit schedules a batch while telemetry
            // still awaits its ACK. With capacity withheld, that batch must not
            // block the later ACK or the following real control round trips.
            acknowledge_remote_frame(&mut socket, &canvas);
            thread::sleep(Duration::from_millis(100));
            socket
                .set_read_timeout(Some(Duration::from_secs(1)))
                .unwrap();
            acknowledge_remote_frame(&mut socket, &telemetry);
            let step =
                r#"{"protocol_version":1,"command":"step","request_id":"step-during-projection"}"#;
            send_websocket_text(&mut socket, step);
            let reply = read_remote_json(&mut socket, true);
            assert_eq!(reply["type"], "receipt");
            assert_eq!(reply["request_id"], "step-during-projection");
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while handle.status().unwrap().tick != 1 {
                assert!(std::time::Instant::now() < deadline);
                thread::sleep(Duration::from_millis(1));
            }
            send_websocket_text(&mut socket, step);
            let retry = read_remote_json(&mut socket, true);
            assert_eq!(
                retry["receipt"]["command_id"],
                reply["receipt"]["command_id"]
            );
            assert_eq!(handle.status().unwrap().tick, 1);
            let cut = handle.read_snapshot().unwrap();
            let digest = owner.port.scientific_digest_v1().unwrap();

            send_websocket_text(
                &mut socket,
                r#"{"protocol_version":1,"command":"subscribe","request_id":"replacement-telemetry","channels":["telemetry"],"max_fps":60}"#,
            );
            let replacement = read_remote_json(&mut socket, true);
            assert_eq!(replacement["type"], "subscribed");
            assert_eq!(replacement["request_id"], "replacement-telemetry");
            assert_eq!(replacement["channels"], json!(["telemetry"]));
            // This acknowledgement is impossible unless the socket processed
            // telemetry's outstanding credit while projection was waiting.
            drop(held.take());
            let delivered = read_remote_binary(&mut socket);
            assert!(
                matches!(delivered.payload, RemoteFramePayload::Telemetry(_)),
                "the retired canvas projection must not publish on its replacement"
            );
            assert_eq!(delivered.identity, RemoteFrameIdentity::from(cut.as_ref()));
            assert_eq!(owner.port.scientific_digest_v1().unwrap(), digest);
        }));
        drop(held);
        drop(socket);
        let _ = shutdown.send(());
        let joined = server.join();
        if let Err(failure) = result {
            std::panic::resume_unwind(failure);
        }
        joined.unwrap();
        assert_eq!(slots.available_permits(), 1);
    }

    #[test]
    fn websocket_pending_owner_admission_keeps_acknowledgements_and_backpressure_live() {
        use scriptbots_runtime::{
            CommandEnvelope, CommandId, FixedDeadlineHost, HostCommand, HostCore, HostCoreOptions,
            HostPort, HostSessionId, ManualInstant, PlaybackSnapshot,
            channel::{ChannelHostDriver, ChannelHostOptions},
        };

        let (ready, receive) = mpsc::sync_channel(1);
        let (release, wait) = mpsc::channel();
        let worker = thread::spawn(move || {
            let mut world = WorldState::new(ScriptBotsConfig {
                world_width: 64,
                world_height: 64,
                food_cell_size: 16,
                rng_seed: Some(42),
                persistence_interval: 0,
                closed: true,
                ..ScriptBotsConfig::default()
            })
            .expect("blocked-admission world");
            world
                .try_spawn_agent(scriptbots_core::AgentData::default())
                .expect("nonempty canvas");
            let core = HostCore::new(
                HostSessionId::new(0x5b05),
                world,
                HostCoreOptions {
                    initial_playback: PlaybackSnapshot {
                        paused: true,
                        speed_multiplier: 1.0,
                    },
                    ..HostCoreOptions::default()
                },
            )
            .expect("blocked-admission owner");
            let (mut driver, port) =
                ChannelHostDriver::new(FixedDeadlineHost::new(core), ChannelHostOptions::default())
                    .expect("real channel owner");
            ready.send(port).expect("published initial owner snapshot");
            // No ingress, including the actual Step request, can be admitted
            // until the client-side assertions explicitly release this gate.
            let _ = wait.recv();
            let epoch = std::time::Instant::now();
            driver
                .run(|| {
                    ManualInstant::from_nanos(
                        u64::try_from(epoch.elapsed().as_nanos()).expect("bounded test clock"),
                    )
                })
                .expect("released channel owner");
        });
        let mut port = receive
            .recv_timeout(Duration::from_secs(5))
            .expect("blocked owner port");
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        })
        .expect("reserve real WebSocket server");
        let address = reservation.rest_address().unwrap();
        let (server, _) = reservation.launch(port.clone(), false).unwrap();
        let handle = server.control_handle().unwrap();
        let mut socket = connect_websocket(address);
        let blocked_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            send_websocket_text(
                &mut socket,
                r#"{"protocol_version":1,"command":"subscribe","request_id":"before-block","channels":["canvas"],"max_fps":60}"#,
            );
            assert_eq!(read_remote_json(&mut socket, false)["type"], "subscribed");
            let (opcode, payload) = read_remote_websocket_message(&mut socket);
            assert_eq!(opcode, 2);
            let initial = scriptbots_runtime::remote::decode_remote_frame(&payload).unwrap();
            assert_eq!(initial.identity.tick, 0);
            // The owner wait starts before this outstanding frame's ACK reaches
            // the server. An inline wait therefore blocks both following replies.
            send_websocket_text(
                &mut socket,
                r#"{"protocol_version":1,"command":"step","request_id":"blocked-step"}"#,
            );
            acknowledge_remote_frame(&mut socket, &initial);
            send_websocket_text(
                &mut socket,
                r#"{"protocol_version":1,"command":"step","request_id":"overflow-step"}"#,
            );
            socket
                .set_read_timeout(Some(Duration::from_secs(1)))
                .expect("response deadline shorter than the owner's admission deadline");
            let overflow = read_remote_json(&mut socket, true);
            assert_eq!(overflow["type"], "error");
            assert_eq!(overflow["status"], 429);
            assert_eq!(overflow["request_id"], "overflow-step");
            send_websocket_text(&mut socket, r#"{"command":"speed","speed":-1}"#);
            assert_eq!(read_remote_json(&mut socket, true)["status"], 400);
            send_websocket_text(
                &mut socket,
                r#"{"protocol_version":1,"command":"subscribe","request_id":"while-blocked","channels":["canvas"],"max_fps":60}"#,
            );
            let replacement = read_remote_json(&mut socket, true);
            assert_eq!(replacement["type"], "subscribed");
            assert_eq!(replacement["request_id"], "while-blocked");
            // Replacement is allowed only after the first ACK released credit.
            // It also proves fresh projection work can proceed during admission.
            let projected = read_remote_binary(&mut socket);
            assert_eq!(projected.identity, initial.identity);
            assert_eq!(handle.status().unwrap().tick, 0);
        }));
        // Always release the actual owner before surfacing a failed assertion;
        // the negative control must not leave an unjoinable test owner behind.
        release.send(()).expect("release actual owner admission");
        let completion_result = if blocked_result.is_ok() {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let reply = read_remote_json(&mut socket, true);
                assert_eq!(reply["type"], "receipt");
                assert_eq!(reply["request_id"], "blocked-step");
                let first: CommandStatusDto =
                    serde_json::from_value(reply["receipt"].clone()).unwrap();
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while handle.status().unwrap().tick != 1 {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "first Step did not apply"
                    );
                    thread::sleep(Duration::from_millis(1));
                }
                send_websocket_text(
                    &mut socket,
                    r#"{"protocol_version":1,"command":"step","request_id":"overflow-step"}"#,
                );
                let retry = read_remote_json(&mut socket, true);
                assert_eq!(retry["type"], "receipt");
                assert_eq!(retry["request_id"], "overflow-step");
                let second: CommandStatusDto =
                    serde_json::from_value(retry["receipt"].clone()).unwrap();
                assert_eq!(
                    second.admission_sequence,
                    first.admission_sequence.map(|sequence| sequence + 1),
                    "backpressure must not enqueue or reorder the rejected command"
                );
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while handle.status().unwrap().tick != 2 {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "retried Step did not apply"
                    );
                    thread::sleep(Duration::from_millis(1));
                }
                send_websocket_text(
                    &mut socket,
                    r#"{"protocol_version":1,"command":"step","request_id":"blocked-step"}"#,
                );
                let duplicate = read_remote_json(&mut socket, true);
                assert_eq!(duplicate["receipt"]["command_id"], first.command_id);
                assert_eq!(handle.status().unwrap().tick, 2, "retry applied Step twice");
            }))
        } else {
            Ok(())
        };
        drop(socket);
        let server_result = server.shutdown();
        let owner_result = port.submit(CommandEnvelope::new(
            CommandId::new(u128::MAX - 1),
            HostCommand::Shutdown,
        ));
        let joined = worker.join();
        if let Err(failure) = blocked_result.and(completion_result) {
            std::panic::resume_unwind(failure);
        }
        server_result.expect("WebSocket server shutdown");
        owner_result.expect("owner shutdown admission");
        joined.expect("real owner joined");
    }

    #[test]
    fn websocket_subscriptions_deliver_independent_channels_and_session_bound_resume() {
        use scriptbots_runtime::remote::{RemoteFramePayload, RemoteSequencedEvent};
        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 64,
            world_height: 64,
            food_cell_size: 16,
            persistence_interval: 0,
            rng_seed: Some(42),
            closed: true,
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        world
            .try_spawn_agent(scriptbots_core::AgentData::default())
            .unwrap();
        let owner = crate::control::tests::TestHost::spawn(world);
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        })
        .unwrap();
        let address = reservation.rest_address().unwrap();
        let (server, _) = reservation.launch(owner.port.clone(), false).unwrap();
        let handle = server.control_handle().unwrap();
        let initial = handle.read_snapshot().unwrap();

        let mut telemetry = connect_websocket(address);
        let mut canvas = connect_websocket(address);
        let mut stalled = connect_websocket(address);
        for (socket, id, channels) in [
            (&mut telemetry, "telemetry-viewer", json!(["telemetry"])),
            (&mut canvas, "canvas-viewer", json!(["canvas", "events"])),
        ] {
            send_websocket_text(
                socket,
                &json!({
                    "protocol_version":1, "request_id":id, "command":"subscribe",
                    "channels":channels, "max_fps":60,
                })
                .to_string(),
            );
            let ack = read_remote_json(socket, false);
            assert_eq!(ack["type"], "subscribed");
            assert_eq!(ack["request_id"], id);
            assert_eq!(ack["channels"], channels);
            assert_eq!(ack["stream_protocol_version"], REMOTE_PROTOCOL_VERSION);
            assert_eq!(ack["session_id"], initial.session_id.get().to_string());
        }
        send_websocket_text(
            &mut stalled,
            r#"{"protocol_version":1,"command":"subscribe","channels":["canvas","events"],"max_fps":120}"#,
        );
        // This client withholds its consumption credits. The other clients and
        // the real owner must still complete their own work.
        let summary = read_remote_binary(&mut telemetry);
        assert!(matches!(summary.payload, RemoteFramePayload::Telemetry(_)));
        let image = read_remote_binary(&mut canvas);
        let RemoteFramePayload::Canvas(world) = image.payload else {
            panic!("canvas channel")
        };
        assert_eq!(world, initial.world);
        assert_eq!(
            image.environment.as_deref(),
            Some(
                &scriptbots_runtime::remote::RemoteEnvironmentSnapshot::capture(&initial).unwrap()
            )
        );
        let events = read_remote_binary(&mut canvas);
        let RemoteFramePayload::Events(page) = events.payload else {
            panic!("events channel")
        };
        assert_eq!(page.events, Vec::<RemoteSequencedEvent>::new());
        assert_eq!(
            handle.status().unwrap().tick,
            0,
            "subscribing never advances science"
        );
        assert_eq!(read_remote_json(&mut stalled, false)["type"], "subscribed");
        let mut withheld = Vec::new();
        for _ in 0..2 {
            let (opcode, payload) = read_remote_websocket_message(&mut stalled);
            assert_eq!(opcode, 2);
            withheld.push(scriptbots_runtime::remote::decode_remote_frame(&payload).unwrap());
        }

        send_websocket_text(
            &mut canvas,
            r#"{"protocol_version":1,"request_id":"remote-step","command":"step"}"#,
        );
        let response = read_remote_json(&mut canvas, true);
        let receipt: CommandStatusDto =
            serde_json::from_value(response["receipt"].clone()).unwrap();
        owner.wait_applied(&receipt);
        let advanced = read_remote_binary(&mut telemetry);
        let RemoteFramePayload::Telemetry(summary) = &advanced.payload else {
            panic!("mask must remain telemetry-only")
        };
        assert_eq!(summary.tick, 1);
        assert_eq!(advanced.identity.tick, 1);
        assert_eq!(
            advanced.identity.session_id,
            u128::from(initial.session_id.get())
        );

        // A malformed replacement cannot remove the current valid subscription.
        send_websocket_text(
            &mut telemetry,
            r#"{"protocol_version":2,"request_id":"bad-version","command":"subscribe","channels":["canvas"]}"#,
        );
        let refused = read_remote_json(&mut telemetry, true);
        assert_eq!(refused["status"], 400);
        assert_eq!(refused["request_id"], "bad-version");
        drop(telemetry);
        let mut reconnected = connect_websocket(address);
        send_websocket_text(&mut reconnected, &json!({
            "protocol_version":1, "request_id":"resume-view", "command":"subscribe",
            "channels":["canvas","events"], "max_fps":60,
            "resume": {"session_id":advanced.identity.session_id.to_string(),
                "after_revision":advanced.identity.publication_revision.to_string(), "after_event":"0"},
        }).to_string());
        assert_eq!(
            read_remote_json(&mut reconnected, false)["type"],
            "subscribed"
        );
        // A resumed event lane confirms its cursor even if no narratives occurred.
        let mut confirmation = read_remote_binary(&mut reconnected);
        if matches!(confirmation.payload, RemoteFramePayload::Canvas(_)) {
            // Journal-state publication may have followed the telemetry sample
            // used as the resume cursor; that newer canvas is valid as well.
            confirmation = read_remote_binary(&mut reconnected);
        }
        assert!(matches!(
            confirmation.payload,
            RemoteFramePayload::Events(_)
        ));
        let applied = handle
            .submit_command(
                scriptbots_core::ControlCommand::SetSpeed(2.0),
                Some("remote-paused-speed"),
            )
            .unwrap();
        owner.wait_applied(&applied);
        let changed = read_remote_binary(&mut reconnected);
        assert!(matches!(changed.payload, RemoteFramePayload::Canvas(_)));
        assert_eq!(
            changed.identity.tick, 1,
            "a paused control publication must reach viewers without a scientific tick"
        );
        assert_eq!(changed.playback.speed_multiplier, 2.0);
        assert!(changed.identity.publication_revision > advanced.identity.publication_revision);

        send_websocket_text(
            &mut stalled,
            &json!({
                "protocol_version":1, "command":"status", "request_id":"stalled-control",
                "command_id":applied.command_id,
            })
            .to_string(),
        );
        let mut observed_control = false;
        for _ in 0..16 {
            let (opcode, payload) = read_remote_websocket_message(&mut stalled);
            assert_eq!(
                opcode, 1,
                "no second binary frame may queue before its channel is acknowledged"
            );
            let reply: Value = serde_json::from_slice(&payload).unwrap();
            if reply["type"] == "stream_rate" {
                continue;
            }
            assert_eq!(reply["request_id"], "stalled-control");
            assert_eq!(reply["receipt"]["application_state"], "applied");
            observed_control = true;
            break;
        }
        assert!(
            observed_control,
            "withheld display credit must not block controls"
        );
        for frame in &withheld {
            acknowledge_remote_frame(&mut stalled, frame);
        }
        let caught_up = read_remote_binary(&mut stalled);
        assert!(matches!(caught_up.payload, RemoteFramePayload::Canvas(_)));
        assert_eq!(caught_up.identity.tick, 1);
        assert_eq!(caught_up.playback.speed_multiplier, 2.0);
        assert!(
            caught_up.coalesced_publications > 0,
            "released credit catches up from the newest publication"
        );

        send_websocket_text(&mut reconnected, &json!({
            "protocol_version":1,"request_id":"foreign-session","command":"subscribe","channels":["canvas"],
            "resume":{"session_id":(initial.session_id.get() ^ 1).to_string(),"after_revision":"0"},
        }).to_string());
        assert_eq!(read_remote_json(&mut reconnected, true)["status"], 409);
        assert_eq!(handle.status().unwrap().tick, 1);
        drop(reconnected);
        drop(canvas);
        drop(stalled);
        server.shutdown().unwrap();
    }

    #[test]
    fn websocket_publication_schedule_has_no_idle_or_credit_blocked_timer() {
        let mut schedule = WsStreamSchedule::default();
        let cadence = Duration::from_millis(20);
        let first = Duration::from_millis(10);
        assert_eq!(schedule.remaining(first, cadence, true), None);

        schedule.request();
        assert_eq!(schedule.remaining(first, cadence, false), None);
        assert_eq!(
            schedule.remaining(first, cadence, true),
            Some(Duration::ZERO)
        );
        schedule.start(first);
        assert_eq!(schedule.remaining(first, cadence, true), None);

        // A publication or an ACK requests one attempt. The production select
        // stops awaiting publications while this bit is set, coalescing their
        // wakes as well as their frames. Repeated requests never move the deadline.
        schedule.request();
        let later = Duration::from_millis(15);
        assert_eq!(
            schedule.remaining(later, cadence, true),
            Some(Duration::from_millis(15))
        );
        schedule.request();
        assert_eq!(
            schedule.remaining(Duration::from_millis(25), cadence, true),
            Some(Duration::from_millis(5))
        );
        assert_eq!(
            schedule.remaining(Duration::from_secs(2), cadence, false),
            None
        );
        assert_eq!(
            schedule.remaining(Duration::from_secs(2), cadence, true),
            Some(Duration::ZERO),
            "returned credit catches up even without another publication"
        );

        // Adaptive backoff changes the next allowed instant, not a polling rate.
        assert_eq!(
            schedule.remaining(later, Duration::from_millis(80), true),
            Some(Duration::from_millis(75))
        );
        schedule.start(Duration::from_secs(2));
        assert_eq!(
            schedule.remaining(Duration::from_secs(9), cadence, true),
            None
        );
    }

    #[test]
    fn websocket_publication_capacity_is_explicit_and_replacements_reuse_the_watcher() {
        let owner = crate::control::tests::TestHost::spawn(
            WorldState::new(ScriptBotsConfig {
                world_width: 64,
                world_height: 64,
                food_cell_size: 16,
                persistence_interval: 0,
                rng_seed: Some(42),
                closed: true,
                ..ScriptBotsConfig::default()
            })
            .unwrap(),
        );
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        })
        .unwrap();
        let address = reservation.rest_address().unwrap();
        let (server, _) = reservation.launch(owner.port.clone(), false).unwrap();
        let handle = server.control_handle().unwrap();
        let hub = handle.snapshot_hub();
        let mut occupied = (0..scriptbots_runtime::MAX_SNAPSHOT_WATCHERS)
            .map(|_| {
                hub.watch()
                    .expect("fill the actual bounded observer registry")
            })
            .collect::<Vec<_>>();
        let mut socket = connect_websocket(address);
        send_websocket_text(
            &mut socket,
            r#"{"protocol_version":2,"command":"subscribe","request_id":"invalid-before-capacity","channels":["canvas"]}"#,
        );
        assert_eq!(read_remote_json(&mut socket, false)["status"], 400);
        send_websocket_text(
            &mut socket,
            r#"{"protocol_version":1,"command":"subscribe","request_id":"full","channels":["canvas"]}"#,
        );
        let refused = read_remote_json(&mut socket, false);
        assert_eq!(refused["status"], 503);
        assert_eq!(refused["request_id"], "full");
        let (opcode, bytes) = read_remote_websocket_message(&mut socket);
        assert_eq!(opcode, 2);
        postcard::from_bytes::<TickSummaryDto>(&bytes)
            .expect("capacity refusal preserves the unnegotiated legacy format");

        drop(occupied.pop().expect("release one observer slot"));
        send_websocket_text(
            &mut socket,
            r#"{"protocol_version":1,"command":"subscribe","request_id":"admitted","channels":["canvas"],"max_fps":60}"#,
        );
        assert_eq!(read_remote_json(&mut socket, false)["type"], "subscribed");
        let initial = read_remote_binary(&mut socket);
        assert!(
            hub.watch().is_err(),
            "the socket owns the final available slot"
        );
        send_websocket_text(
            &mut socket,
            r#"{"protocol_version":1,"command":"subscribe","request_id":"replacement","channels":["events"],"max_fps":60}"#,
        );
        let replacement = read_remote_json(&mut socket, true);
        assert_eq!(replacement["type"], "subscribed");
        assert_eq!(replacement["request_id"], "replacement");
        let events = read_remote_binary(&mut socket);
        assert_eq!(events.identity, initial.identity);
        assert!(matches!(
            events.payload,
            scriptbots_runtime::remote::RemoteFramePayload::Events(_)
        ));
        assert!(
            hub.watch().is_err(),
            "replacement reuses its existing observer"
        );

        drop(socket);
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let released = loop {
            if let Ok(watcher) = hub.watch() {
                break watcher;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "disconnect leaked a publication observer"
            );
            thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(handle.status().unwrap().tick, 0);
        drop(released);
        drop(occupied);
        server.shutdown().unwrap();
    }

    #[test]
    fn websocket_unacknowledged_frame_expires_without_publications_or_dispatch_credit() {
        let owner = crate::control::tests::TestHost::spawn(
            WorldState::new(ScriptBotsConfig {
                world_width: 64,
                world_height: 64,
                food_cell_size: 16,
                persistence_interval: 0,
                rng_seed: Some(42),
                closed: true,
                ..ScriptBotsConfig::default()
            })
            .unwrap(),
        );
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        })
        .unwrap();
        let address = reservation.rest_address().unwrap();
        let (server, _) = reservation.launch(owner.port.clone(), false).unwrap();
        let handle = server.control_handle().unwrap();
        let mut socket = connect_websocket(address);
        socket
            .set_read_timeout(Some(WS_WRITE_TIMEOUT + Duration::from_secs(2)))
            .unwrap();
        send_websocket_text(
            &mut socket,
            r#"{"protocol_version":1,"command":"subscribe","channels":["canvas"],"max_fps":60}"#,
        );
        assert_eq!(read_remote_json(&mut socket, false)["type"], "subscribed");
        let (opcode, bytes) = read_remote_websocket_message(&mut socket);
        assert_eq!(opcode, 2);
        let withheld = scriptbots_runtime::remote::decode_remote_frame(&bytes).unwrap();
        let before = handle.read_snapshot().unwrap();
        assert_eq!(
            withheld.identity.publication_revision,
            before.revision.get()
        );
        // There is no owner command, subsequent publication, or returned credit
        // to drive this timeout. The independent acknowledgement deadline must.
        let mut timeout_reply = None;
        for _ in 0..16 {
            let (opcode, bytes) = read_remote_websocket_message(&mut socket);
            assert_eq!(opcode, 1, "withheld credit must not admit another frame");
            let reply: Value = serde_json::from_slice(&bytes).unwrap();
            if reply["type"] != "stream_rate" {
                timeout_reply = Some(reply);
                break;
            }
        }
        let reply = timeout_reply.expect("idle acknowledgement deadline must fire");
        assert_eq!(reply["type"], "error");
        assert_eq!(reply["status"], 503);
        assert!(
            reply["message"]
                .as_str()
                .unwrap()
                .contains("acknowledgement deadline exceeded")
        );
        let after = handle.read_snapshot().unwrap();
        assert_eq!(after.revision, before.revision);
        assert_eq!(after.world, before.world);
        drop(socket);
        server.shutdown().unwrap();
    }

    #[test]
    fn websocket_acknowledgements_drain_real_narrative_pages_from_one_paused_publication() {
        use scriptbots_core::{AgentData, Intervention, Region};
        use scriptbots_runtime::remote::{REMOTE_MAX_EVENTS, RemoteFramePayload};

        let mut world = WorldState::new(ScriptBotsConfig {
            world_width: 64,
            world_height: 64,
            food_cell_size: 16,
            population_minimum: 0,
            population_spawn_interval: 0,
            closed: true,
            metabolism_drain: 0.0,
            movement_drain: 0.0,
            temperature_discomfort_rate: 0.0,
            aging_health_decay_rate: 0.0,
            spike_damage: 0.0,
            spike_energy_cost: 0.0,
            reproduction_energy_threshold: f32::MAX,
            food_growth_rate: 0.0,
            history_capacity: 16,
            narrative_interval: 8,
            narrative_capacity: REMOTE_MAX_EVENTS + 1,
            persistence_interval: 0,
            rng_seed: Some(42),
            ..ScriptBotsConfig::default()
        })
        .unwrap();
        // Actual extinction detection produces the backlog. Each cycle is
        // longer than the detector's cooldown; no narrative rows are fabricated.
        let cooldown = scriptbots_core::narrative::NarrativePolicy::default().cooldown_ticks;
        for _ in 0..=REMOTE_MAX_EVENTS {
            world
                .try_spawn_agent(AgentData {
                    health: 2.0,
                    ..AgentData::default()
                })
                .unwrap();
            for _ in 0..8 {
                world.step().unwrap();
            }
            world
                .enqueue_intervention(Intervention::Meteor {
                    region: Region::All,
                    lethality: 10.0,
                    scorch: 0.0,
                })
                .unwrap();
            for _ in 0..cooldown {
                world.step().unwrap();
            }
            if world.narrative_events().len() > REMOTE_MAX_EVENTS {
                break;
            }
        }
        assert_eq!(world.narrative_events().len(), REMOTE_MAX_EVENTS + 1);
        let owner = crate::control::tests::TestHost::spawn(world);
        let before = owner.port.scientific_digest_v1().unwrap();
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        })
        .unwrap();
        let address = reservation.rest_address().unwrap();
        let (server, _) = reservation.launch(owner.port.clone(), false).unwrap();
        let handle = server.control_handle().unwrap();
        let snapshot = handle.read_snapshot().unwrap();
        let mut socket = connect_websocket(address);
        send_websocket_text(
            &mut socket,
            r#"{"protocol_version":1,"command":"subscribe","channels":["events"],"max_fps":120}"#,
        );
        assert_eq!(read_remote_json(&mut socket, false)["type"], "subscribed");
        let (opcode, bytes) = read_remote_websocket_message(&mut socket);
        assert_eq!(opcode, 2);
        let first = scriptbots_runtime::remote::decode_remote_frame(&bytes).unwrap();
        let RemoteFramePayload::Events(first_page) = &first.payload else {
            panic!("events channel")
        };
        assert_eq!(first_page.events.len(), REMOTE_MAX_EVENTS);
        assert_eq!(
            first_page.earliest_retained,
            snapshot.narrative_dropped_events + 1
        );
        assert_eq!(first_page.events[0].sequence, first_page.earliest_retained);
        assert_eq!(
            first_page.gap.is_some(),
            snapshot.narrative_dropped_events != 0
        );

        // A parsing refusal is an ordered socket barrier and creates no owner
        // publication. A second page before its ACK would violate channel credit.
        send_websocket_text(&mut socket, r#"{"command":"speed","speed":-1}"#);
        let mut refusal = None;
        for _ in 0..16 {
            let (opcode, bytes) = read_remote_websocket_message(&mut socket);
            assert_eq!(opcode, 1, "unacknowledged event pages must not queue");
            let reply: Value = serde_json::from_slice(&bytes).unwrap();
            if reply["type"] != "stream_rate" {
                refusal = Some(reply);
                break;
            }
        }
        assert_eq!(refusal.expect("invalid control reply")["status"], 400);
        acknowledge_remote_frame(&mut socket, &first);
        let second = read_remote_binary(&mut socket);
        assert_eq!(
            second.identity, first.identity,
            "ACK must drain the same publication"
        );
        let RemoteFramePayload::Events(second_page) = &second.payload else {
            panic!("events channel")
        };
        assert_eq!(second_page.events.len(), 1);
        assert_eq!(second_page.after_event, first_page.next_after_event());
        assert_eq!(second_page.gap, None);
        let records = first_page
            .events
            .iter()
            .chain(&second_page.events)
            .map(|event| event.record.to_event_record().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(records, *snapshot.narrative_events);

        let mut resumed = connect_websocket(address);
        send_websocket_text(
            &mut resumed,
            &json!({
                "protocol_version":1,"command":"subscribe","channels":["events"],"max_fps":120,
                "resume":{"session_id":first.identity.session_id.to_string(),
                    "after_revision":first.identity.publication_revision.to_string(),
                    "after_event":second_page.next_after_event().to_string()},
            })
            .to_string(),
        );
        assert_eq!(read_remote_json(&mut resumed, false)["type"], "subscribed");
        let confirmation = read_remote_binary(&mut resumed);
        let RemoteFramePayload::Events(page) = confirmation.payload else {
            panic!("events channel")
        };
        assert!(
            page.events.is_empty(),
            "reconnect must not duplicate consumed narrative"
        );
        assert_eq!(page.after_event, second_page.next_after_event());
        assert_eq!(handle.read_snapshot().unwrap().revision, snapshot.revision);
        assert_eq!(owner.port.scientific_digest_v1().unwrap(), before);
        drop(resumed);
        drop(socket);
        server.shutdown().unwrap();
    }

    #[test]
    fn websocket_cadence_backs_off_and_recovers_without_exceeding_requested_rate() {
        let requested = Duration::from_nanos(1_000_000_000 / 60);
        let mut cadence = WsStreamCadence::new(requested);
        assert_eq!(
            cadence.observe(Duration::from_millis(80)),
            Some("slow_consumer")
        );
        assert_eq!(cadence.current, Duration::from_millis(160));
        for _ in 0..7 {
            assert_eq!(cadence.observe(Duration::from_millis(1)), None);
        }
        assert_eq!(
            cadence.observe(Duration::from_millis(1)),
            Some("recovering")
        );
        assert_eq!(cadence.current, Duration::from_millis(120));
        for _ in 0..128 {
            cadence.observe(Duration::from_millis(1));
        }
        assert_eq!(cadence.current, requested);
        assert_eq!(
            cadence.observe(Duration::from_secs(4)),
            Some("slow_consumer")
        );
        assert_eq!(cadence.current, Duration::from_secs(1));
    }

    fn read_websocket_reply(socket: &mut TcpStream) -> Value {
        for _ in 0..64 {
            let mut header = [0; 2];
            socket
                .read_exact(&mut header)
                .expect("read server frame header");
            assert_eq!(header[0] & 0x80, 0x80, "small server frames are complete");
            assert_eq!(header[1] & 0x80, 0, "server frames are unmasked");
            let len = match header[1] & 0x7f {
                126 => {
                    let mut length = [0; 2];
                    socket.read_exact(&mut length).unwrap();
                    usize::from(u16::from_be_bytes(length))
                }
                127 => panic!("unexpected oversized server frame"),
                len => usize::from(len),
            };
            assert!(len <= MAX_WS_CONTROL_MESSAGE_BYTES);
            let mut payload = vec![0; len];
            socket
                .read_exact(&mut payload)
                .expect("read server payload");
            match header[0] & 0x0f {
                1 => return serde_json::from_slice(&payload).expect("typed control reply"),
                2 => {
                    let _: TickSummaryDto = postcard::from_bytes(&payload)
                        .expect("real binary tick stream remains available");
                }
                opcode => panic!("unexpected opcode {opcode}"),
            }
        }
        panic!("no control reply within bounded frame count");
    }

    #[test]
    fn websocket_reconnect_retries_step_once_and_recovers_its_owner_receipt() {
        let world = WorldState::new(ScriptBotsConfig {
            world_width: 64,
            world_height: 64,
            food_cell_size: 16,
            persistence_interval: 0,
            rng_seed: Some(42),
            closed: true,
            ..ScriptBotsConfig::default()
        })
        .expect("WebSocket real host");
        let owner = crate::control::tests::TestHost::spawn(world);
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        })
        .expect("reserve WebSocket listener");
        let address = reservation.rest_address().unwrap();
        let (server, _) = reservation
            .launch(owner.port.clone(), false)
            .expect("launch real Axum server");
        let handle = server.control_handle().unwrap();
        let request = r#"{"protocol_version":1,"request_id":"ws-step-once","command":"step"}"#;
        let mut first = connect_websocket(address);
        send_websocket_text(&mut first, request);
        let reply = read_websocket_reply(&mut first);
        assert_eq!(reply["protocol_version"], 1);
        assert_eq!(reply["request_id"], "ws-step-once");
        assert_eq!(reply["type"], "receipt", "{reply}");
        let receipt: CommandStatusDto = serde_json::from_value(reply["receipt"].clone()).unwrap();
        owner.wait_applied(&receipt);
        drop(first);

        // A second connection shares only the owner's ledger, not a socket cache.
        let mut second = connect_websocket(address);
        send_websocket_text(&mut second, request);
        let retry = read_websocket_reply(&mut second);
        assert_eq!(retry["receipt"]["command_id"], receipt.command_id);
        assert_eq!(
            retry["receipt"]["admission_sequence"],
            serde_json::to_value(receipt.admission_sequence).unwrap()
        );
        assert_eq!(
            handle.status().unwrap().tick,
            1,
            "retry must not advance a second tick"
        );

        send_websocket_text(&mut second, &json!({
            "protocol_version":1, "request_id":"receipt-lookup", "command":"status", "command_id":receipt.command_id,
        }).to_string());
        let observed = read_websocket_reply(&mut second);
        assert_eq!(observed["request_id"], "receipt-lookup");
        assert_eq!(observed["receipt"]["application_state"], "applied");

        send_websocket_text(
            &mut second,
            r#"{"protocol_version":1,"request_id":"ws-step-once","command":"resume"}"#,
        );
        let conflict = read_websocket_reply(&mut second);
        assert_eq!(conflict["type"], "error");
        assert_eq!(conflict["status"], 409);
        assert_eq!(conflict["request_id"], "ws-step-once");
        let after = handle.status().unwrap();
        assert_eq!(after.tick, 1);
        assert!(after.paused);

        send_websocket_text(
            &mut second,
            r#"{"protocol_version":2,"request_id":"foreign-version","command":"step"}"#,
        );
        let refused = read_websocket_reply(&mut second);
        assert_eq!(refused["type"], "error");
        assert_eq!(refused["status"], 400);
        assert_eq!(handle.status().unwrap().tick, 1);
        drop(second);

        // Discard the actual response before reading it. Recover by the original
        // key on a new socket without replaying a mutation or knowing its command ID.
        let lost_request =
            r#"{"protocol_version":1,"request_id":"lost-step-receipt","command":"step"}"#;
        let mut lost = connect_websocket(address);
        send_websocket_text(&mut lost, lost_request);
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while handle.status().unwrap().tick != 2 {
            assert!(
                std::time::Instant::now() < deadline,
                "first lost-receipt step never applied"
            );
            thread::sleep(Duration::from_millis(5));
        }
        drop(lost);
        let before_recovery = handle.read_snapshot().unwrap();
        let mut recovered = connect_websocket(address);
        send_websocket_text(
            &mut recovered,
            &json!({
                "protocol_version": 1,
                "request_id": "lost-receipt-lookup",
                "command": "status_by_key",
                "idempotency_key": "lost-step-receipt",
                "session_id": handle.session_id().get().to_string()
            })
            .to_string(),
        );
        let recovered_reply = read_websocket_reply(&mut recovered);
        assert_eq!(recovered_reply["request_id"], "lost-receipt-lookup");
        assert_eq!(recovered_reply["type"], "receipt", "{recovered_reply}");
        assert_eq!(recovered_reply["receipt"]["application_state"], "applied");
        assert_eq!(recovered_reply["receipt"]["applied_tick"], 2);
        let after_recovery = handle.read_snapshot().unwrap();
        assert_eq!(after_recovery.world, before_recovery.world);
        assert_eq!(after_recovery.revisions, before_recovery.revisions);
        assert_eq!(
            after_recovery.last_applied_command,
            before_recovery.last_applied_command
        );
        assert_eq!(after_recovery.command_queue_depth, 0);
        assert_eq!(
            handle.status().unwrap().tick,
            2,
            "read-only recovery must not double-step"
        );
        drop(recovered);
        server.shutdown().expect("WebSocket server shutdown");
    }

    #[test]
    fn sse_and_ndjson_resume_filtering_and_gap_events() {
        let (handle, _receiver) = handle();
        let last_sent = std::sync::atomic::AtomicU64::new(0);
        let has_filter = std::sync::atomic::AtomicBool::new(false);

        let initial_events = poll_tick_summaries_for_sse(&handle, &last_sent, &has_filter);
        assert_eq!(
            initial_events.len(),
            1,
            "initial SSE poll must yield current summary"
        );
        assert!(has_filter.load(std::sync::atomic::Ordering::Relaxed));

        let second_events = poll_tick_summaries_for_sse(&handle, &last_sent, &has_filter);
        assert_eq!(
            second_events.len(),
            0,
            "no duplicate events when tick has not advanced"
        );

        let last_sent_nd = std::sync::atomic::AtomicU64::new(0);
        let has_filter_nd = std::sync::atomic::AtomicBool::new(false);
        let nd_lines = poll_tick_summaries_for_ndjson(&handle, &last_sent_nd, &has_filter_nd);
        assert_eq!(
            nd_lines.len(),
            1,
            "initial NDJSON poll must yield current summary line"
        );
    }

    #[test]
    fn tick_history_reports_each_missing_range_including_an_empty_ring() {
        let (handle, _owner) = handle();
        let mut snapshot = (*handle.read_snapshot().unwrap()).clone();
        let mut current = current_tick_summary_from_snapshot(&snapshot);
        current.tick = Tick(10);
        snapshot.world.tick = 10;
        snapshot.completed_summary = Some(current.clone());
        snapshot.summary_history = Arc::new(Vec::new());
        let messages = tick_history_messages(&snapshot, Some(3));
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].event, "gap");
        let gap: Value = serde_json::from_str(&messages[0].data).unwrap();
        assert_eq!(gap["first_missing"], 4);
        assert_eq!(gap["last_missing"], 9);
        assert_eq!(messages[1].id.as_deref(), Some("10"));

        snapshot.summary_history = Arc::new(
            [4, 7, 8]
                .into_iter()
                .map(|tick| {
                    let mut summary = current.clone();
                    summary.tick = Tick(tick);
                    summary
                })
                .collect(),
        );
        let messages = tick_history_messages(&snapshot, Some(3));
        let kinds: Vec<_> = messages.iter().map(|message| message.event).collect();
        assert_eq!(kinds, ["tick", "gap", "tick", "tick", "gap", "tick"]);
        let first: Value = serde_json::from_str(&messages[1].data).unwrap();
        let second: Value = serde_json::from_str(&messages[4].data).unwrap();
        assert_eq!(
            (
                first["first_missing"].as_u64(),
                first["last_missing"].as_u64()
            ),
            (Some(5), Some(6))
        );
        assert_eq!(
            (
                second["first_missing"].as_u64(),
                second["last_missing"].as_u64()
            ),
            (Some(9), Some(9))
        );
        assert!(tick_history_messages(&snapshot, Some(10)).is_empty());
        let reset = tick_history_messages(&snapshot, Some(u64::MAX));
        assert_eq!(reset.len(), 2);
        assert!(reset[0].data.contains("world_reset_or_future_cursor"));
        assert_eq!(reset[0].id, None);
        assert_eq!(reset[1].id.as_deref(), Some("10"));
        assert_eq!(tick_history_messages(&snapshot, None).len(), 1);
    }

    #[test]
    fn tick_stream_cursor_modes_reject_conflicts_and_bind_reconnect_identity() {
        let (handle, _owner) = handle();
        let snapshot = handle.read_snapshot().unwrap();
        let cursor = format!(
            "pub:{}:{}",
            snapshot.session_id.get(),
            snapshot.revision.get()
        );
        let mut headers = HeaderMap::new();
        headers.insert("last-event-id", cursor.parse().unwrap());
        let query = StreamResumeQuery::default()
            .with_sse_cursor(&headers)
            .unwrap();
        assert_eq!(query.session_id, Some(snapshot.session_id.get()));
        assert_eq!(query.after_revision, Some(snapshot.revision.get()));
        let event_source = StreamResumeQuery {
            after_revision: Some(0),
            ..StreamResumeQuery::default()
        }
        .with_sse_cursor(&headers)
        .unwrap();
        assert_eq!(event_source.after_revision, query.after_revision);
        assert_eq!(event_source.session_id, query.session_id);
        let mut subscription = query.publication_subscription(&snapshot).unwrap().unwrap();
        assert!(
            poll_tick_publication(&snapshot, &mut subscription)
                .unwrap()
                .is_none()
        );

        for query in [
            StreamResumeQuery {
                after_tick: Some(0),
                after_revision: Some(0),
                session_id: None,
            },
            StreamResumeQuery {
                after_tick: Some(0),
                after_revision: None,
                session_id: Some(1),
            },
            StreamResumeQuery {
                after_tick: None,
                after_revision: Some(0),
                session_id: Some(0),
            },
        ] {
            assert_eq!(
                query.validate().unwrap_err().status,
                StatusCode::BAD_REQUEST
            );
        }
        for bad_cursor in [
            "bad",
            "+1",
            "01",
            "pub:0:1",
            "pub:1:",
            "pub:1:2:3",
            "pub:1:18446744073709551616",
        ] {
            headers.insert("last-event-id", bad_cursor.parse().unwrap());
            assert!(
                StreamResumeQuery::default()
                    .with_sse_cursor(&headers)
                    .is_err(),
                "{bad_cursor}"
            );
        }
        // A deliberately supplied tick cursor overrides a stale reconnect header.
        let explicit = StreamResumeQuery {
            after_tick: Some(3),
            ..StreamResumeQuery::default()
        }
        .with_sse_cursor(&headers)
        .unwrap();
        assert_eq!(explicit.after_tick, Some(3));
        for query in [
            StreamResumeQuery {
                after_revision: Some(snapshot.revision.get() + 1),
                ..StreamResumeQuery::default()
            },
            StreamResumeQuery {
                after_revision: Some(0),
                session_id: Some(snapshot.session_id.get() + 1),
                ..StreamResumeQuery::default()
            },
        ] {
            assert_eq!(
                query
                    .publication_subscription(&snapshot)
                    .unwrap_err()
                    .status,
                StatusCode::CONFLICT
            );
        }
    }

    async fn read_tick_publication_response(
        response: &mut reqwest::Response,
        buffer: &mut Vec<u8>,
        sse: bool,
    ) -> Value {
        tokio::time::timeout(Duration::from_secs(5), async {
            let delimiter: &[u8] = if sse { b"\n\n" } else { b"\n" };
            loop {
                if let Some(end) = buffer
                    .windows(delimiter.len())
                    .position(|part| part == delimiter)
                {
                    assert!(end < 16 * 1024, "bounded publication message");
                    let record = String::from_utf8(buffer.drain(..end + delimiter.len()).collect())
                        .expect("complete publication is UTF-8");
                    let record = &record[..end];
                    let json = if sse {
                        assert!(record.lines().any(|line| line == "event: publication"));
                        assert!(record.lines().any(|line| line.starts_with("id: pub:")));
                        record
                            .lines()
                            .find_map(|line| line.strip_prefix("data: "))
                            .unwrap()
                    } else {
                        record
                    };
                    return serde_json::from_str(json).unwrap();
                }
                assert!(buffer.len() < 16 * 1024, "bounded publication message");
                let chunk = response
                    .chunk()
                    .await
                    .unwrap()
                    .expect("stream remains open");
                buffer.extend_from_slice(&chunk);
            }
        })
        .await
        .expect("actual HTTP stream produced a publication")
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sse_and_ndjson_revision_resume_deliver_same_tick_owner_changes() {
        let owner = test_host();
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        })
        .unwrap();
        let address = reservation.rest_address().unwrap();
        let (server, _) = reservation.launch(owner.port.clone(), false).unwrap();
        let handle = server.control_handle().unwrap();
        let client = reqwest::Client::new();
        for (route, sse, speed) in [("stream", true, 2.0), ("ndjson", false, 3.0)] {
            let url = format!("http://{address}/api/ticks/{route}");
            let mut response = client
                .get(format!("{url}?after_revision=0"))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap();
            let mut buffer = Vec::new();
            let first = read_tick_publication_response(&mut response, &mut buffer, sse).await;
            assert_eq!(first["schema"], "scriptbots.tick-publication.v1");
            assert_eq!(first["playback"]["paused"], true);
            let receipt = handle
                .submit_command(
                    scriptbots_core::ControlCommand::SetSpeed(speed),
                    Some(&format!("revision-stream-{route}")),
                )
                .unwrap();
            owner.wait_applied(&receipt);
            let second = tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let observed =
                        read_tick_publication_response(&mut response, &mut buffer, sse).await;
                    if observed["playback"]["speed_multiplier"] == f64::from(speed) {
                        break observed;
                    }
                }
            })
            .await
            .expect("stream observes applied owner speed");
            assert_eq!(second["summary"]["tick"], first["summary"]["tick"]);
            assert_eq!(second["scientific_revision"], first["scientific_revision"]);
            assert_eq!(second["playback"]["speed_multiplier"], f64::from(speed));
            assert_ne!(second["control_revision"], first["control_revision"]);
            assert_ne!(
                second["publication_revision"],
                first["publication_revision"]
            );

            let session = first["session_id"].as_str().unwrap();
            let revision = first["publication_revision"].as_str().unwrap();
            let reconnect = if sse {
                client
                    .get(format!("{url}?after_revision=0"))
                    .header("Last-Event-ID", format!("pub:{session}:{revision}"))
            } else {
                client.get(format!(
                    "{url}?after_revision={revision}&session_id={session}"
                ))
            };
            let mut resumed = reconnect.send().await.unwrap().error_for_status().unwrap();
            let resumed = read_tick_publication_response(&mut resumed, &mut Vec::new(), sse).await;
            assert_eq!(
                resumed["publication_revision"],
                second["publication_revision"]
            );
            assert_eq!(resumed["summary"], second["summary"]);
            for query in [
                "after_revision=18446744073709551615",
                "after_revision=0&session_id=1",
                "after_revision=0&after_tick=0",
            ] {
                let refused = client.get(format!("{url}?{query}")).send().await.unwrap();
                assert!(matches!(refused.status().as_u16(), 400 | 409), "{query}");
            }
        }
        assert_eq!(
            handle.status().unwrap().tick,
            0,
            "monitoring never advances science"
        );
        server.shutdown().unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial(experiment_comparison_http)]
    async fn experiment_comparison_http_refuses_invalid_requests_without_advancing_science() {
        let owner = test_host();
        let reservation = ControlServerReservation::prepare(ControlServerConfig {
            rest_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            mcp_transport: McpTransportConfig::Disabled,
            ..ControlServerConfig::default()
        })
        .unwrap();
        let address = reservation.rest_address().unwrap();
        let (server, _) = reservation.launch(owner.port.clone(), false).unwrap();
        let handle = server.control_handle().unwrap();
        let client = reqwest::Client::new();
        let url = format!("http://{address}/api/v1/experiments/not-created/compare");
        let valid = json!({
            "baseline_variant": "baseline",
            "challenger_variant": "treatment",
            "metric": "alive_agents",
        });
        let missing = client.post(&url).json(&valid).send().await.unwrap();
        assert_eq!(missing.status().as_u16(), 404);
        for (body, expected_status) in [
            (
                json!({"baseline_variant":"same", "challenger_variant":"same", "metric":"alive_agents"}),
                400,
            ),
            (
                json!({"baseline_variant":"baseline", "challenger_variant":"treatment", "metric":"invented_fitness"}),
                400,
            ),
            (
                json!({"baseline_variant":"baseline", "challenger_variant":"treatment", "metric":"alive_agents", "after_tick":1}),
                422,
            ),
            (
                json!({"baseline_variant":"baseline", "challenger_variant":"treatment"}),
                422,
            ),
        ] {
            let response = client.post(&url).json(&body).send().await.unwrap();
            assert_eq!(response.status().as_u16(), expected_status, "{body}");
        }
        let oversized = json!({
            "baseline_variant": "b".repeat(4096),
            "challenger_variant": "treatment",
            "metric": "alive_agents",
        });
        assert_eq!(
            client
                .post(&url)
                .json(&oversized)
                .send()
                .await
                .unwrap()
                .status()
                .as_u16(),
            413
        );
        let plain_request = client
            .post(&url)
            .header(
                reqwest::header::CONTENT_TYPE,
                reqwest::header::HeaderValue::from_static("text/plain"),
            )
            .body(valid.to_string());
        let plain_response = plain_request.send().await.unwrap();
        assert_eq!(plain_response.status().as_u16(), 415);
        let family_url = format!("http://{address}/api/v1/experiments/not-created/compare-family");
        let family = json!({
            "baseline_variant":"baseline", "challenger_variants":["treatment"],
            "metrics":["alive_agents", "total_food"]
        });
        assert_eq!(
            client
                .post(&family_url)
                .json(&family)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND,
        );
        for (field, value, expected) in [
            ("challenger_variants", json!([]), StatusCode::BAD_REQUEST),
            (
                "challenger_variants",
                json!(["baseline"]),
                StatusCode::BAD_REQUEST,
            ),
            (
                "challenger_variants",
                json!(["treatment", "treatment"]),
                StatusCode::BAD_REQUEST,
            ),
            ("metrics", json!([]), StatusCode::BAD_REQUEST),
            (
                "metrics",
                json!(["alive_agents", "alive_agents"]),
                StatusCode::BAD_REQUEST,
            ),
            (
                "metrics",
                json!(["invented_fitness"]),
                StatusCode::BAD_REQUEST,
            ),
            (
                "metrics",
                json!("alive_agents"),
                StatusCode::UNPROCESSABLE_ENTITY,
            ),
            ("after_tick", json!(1), StatusCode::UNPROCESSABLE_ENTITY),
            (
                "baseline_variant",
                json!("b".repeat(4096)),
                StatusCode::PAYLOAD_TOO_LARGE,
            ),
        ] {
            let mut body = family.clone();
            body[field] = value;
            assert_eq!(
                client
                    .post(&family_url)
                    .json(&body)
                    .send()
                    .await
                    .unwrap()
                    .status(),
                expected,
                "{body}",
            );
        }
        let wrong_session = handle.session_id().get().wrapping_add(1);
        assert_eq!(
            client
                .post(&family_url)
                .header("X-ScriptBots-Session", wrong_session.to_string())
                .json(&family)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT,
            "family analysis must cross the same owner-session fence as other Lab reads",
        );
        assert_eq!(
            handle.status().unwrap().tick,
            0,
            "analysis requests never step the owner"
        );
        server.shutdown().unwrap();
    }

    #[test]
    fn raw_body_handlers_require_a_json_content_type() {
        use axum::http::{HeaderValue, header::CONTENT_TYPE};
        let mut headers = HeaderMap::new();
        // An empty or whitespace body keeps its documented default meaning.
        assert!(require_json_content_type(&headers, b"").is_ok());
        assert!(require_json_content_type(&headers, b" \n").is_ok());
        // A body without a JSON content type is the CORS-simple cross-origin shape.
        let refused = require_json_content_type(&headers, b"{\"count\":1}").unwrap_err();
        assert_eq!(refused.status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/plain"));
        assert!(require_json_content_type(&headers, b"{}").is_err());
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("Application/JSON; charset=utf-8"),
        );
        assert!(require_json_content_type(&headers, b"{}").is_ok());
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("application/problem+json"),
        );
        assert!(require_json_content_type(&headers, b"{}").is_ok());
    }
}
