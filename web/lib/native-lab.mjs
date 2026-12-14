import { RemoteStreamClient, describeRemoteOwnerFault, readReplayObservation, MAX_CHECKPOINT_CANVAS_BYTES, MAX_REPLAY_PACKAGE_BYTES,
  remoteControlApplicationPending, remotePauseDockState } from "./remote.js";
import { CheckpointLabController, renderCheckpointLab, archiveStudyTreatment,
  validateLabIntervention } from "./checkpoint-lab.js";
import { renderStudyReport, renderStudyTrajectories } from "./study-report.js";
import { nativeExperiments } from "./native-experiments.mjs";
import { nativeControls } from "./native-controls.mjs";
import { nativeInspector } from "./native-inspector.mjs";
import { CanvasRenderer } from "./renderers/canvas.js";
import { bindNarrativeInvestigation } from "./narrative.js";
import { reviewPortableReplay } from "./portable-replay.mjs";

const CONNECTION_DEADLINE_MS = 20000;
const PLAYBACK_RECEIPT_TIMEOUT_MS = 20000;
const POLL_MS = 1000;
const LIVE_MAX_FPS = 20;
const errorText = (error) => String(error?.message || error || "Unknown host failure").slice(0, 1024);
const DECIMAL = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

async function loadDecoder() {
  // A protocol decoder is enough: connecting never constructs a simulation owner.
  const wasm = await import("../assets/wasm/scriptbots_web.js");
  await wasm.default();
  return wasm;
}

function endpoint(value) {
  if (typeof value !== "string" || value.length > 2048) throw new Error("Enter a native host endpoint of at most 2048 characters.");
  const url = new URL(value.trim());
  if (!["ws:", "wss:"].includes(url.protocol) || url.username || url.password || url.search || url.hash
      || !url.pathname.endsWith("/api/ws/stream")) {
    throw new Error("Use a ws:// or wss:// endpoint ending in /api/ws/stream, without credentials, query parameters or a fragment.");
  }
  if (url.protocol === "ws:") {
    const page = new URL(globalThis.location.href);
    const sameInsecureHost = page.protocol === "http:" && url.host === page.host;
    if (!sameInsecureHost && !["localhost", "127.0.0.1"].includes(url.hostname)) {
      throw new Error("Use wss:// for a remote host. Unencrypted connections are limited to localhost, 127.0.0.1 or this page's HTTP host.");
    }
  }
  return url.href;
}

/** Native saved studies have their own source and never borrow the local world's owner. */
export function nativeLab({ loadWasm = loadDecoder, createReplayWorker, onReview, onLive, onPlaybackChange } = {}) {
  const byId = (id) => document.getElementById(id);
  const panel = byId("native-lab");
  const address = byId("native-host-url");
  const connectButton = byId("native-connect");
  const disconnectButton = byId("native-disconnect");
  const connectionStatus = byId("native-connection-status");
  const downloadStatus = byId("native-download-status");
  const ownerStatus = byId("native-owner-status");
  const form = byId("lab-branch-form");
  const formError = byId("lab-form-error");
  let visible = false;
  let generation = 0;
  let client = null;
  let frameReady = false;
  let pendingConnection = null;
  let decoder = null;
  let connectionTimer = null;
  let pollTimer = null;
  let downloadUrl = null;
  let pendingDownload = null;
  let fileRead = null;
  let packageRead = null;
  let acceptedPackage = null;
  let renderedReport;
  let renderedReplay;
  let renderedPreview = null;
  let liveWatch = null;
  let liveSequence = 0;
  let playbackSourceId = null;
  let liveNotice = "Not watching a native world. Connect to its owner, then choose Watch.";

  const controls = nativeControls({
    getClient: () => client,
    connectTo: (url) => { address.value = url; connect(); },
    disconnect,
  });
  const creatureInspector = nativeInspector({ getClient: () => client });
  const controller = new CheckpointLabController({
    tabStorage: () => window.sessionStorage,
    list: (request, signal) => sourceClient(request).listCheckpoints({ ...request, signal }),
    listStudies: (request, signal) => sourceClient(request).listCheckpointBranches({ ...request, signal }),
    save: (request, signal) => sourceClient(request).saveCheckpoint(request, { signal }),
    archive: (request, signal) => sourceClient(request).checkpointArchive(request.checkpoint.checkpoint_id,
      { sessionId: request.sessionId, expected: request.checkpoint, cursor: request.cursor, signal }),
    review: (request, signal) => sourceClient(request).checkpointCanvas(request.checkpoint.checkpoint_id,
      { sessionId: request.sessionId, expected: request.checkpoint, signal, includeObservationFile: true }),
    replay: (request, signal) => sourceClient(request).checkpointReplay(request.checkpoint.checkpoint_id,
      { sessionId: request.sessionId, expected: request.checkpoint, targetTick: request.targetTick, signal, includeObservationFile: true }),
    launch: (request, signal) => sourceClient(request).launchCheckpointBranch(request, { signal }),
    status: (request, signal) => sourceClient(request).checkpointBranchStatus(request.branchId,
      { sessionId: request.sessionId, signal }),
    cancel: (request, signal) => sourceClient(request).cancelCheckpointBranch(request.branchId,
      { sessionId: request.sessionId, signal }),
    artifacts: (request, signal) => sourceClient(request).checkpointBranchArtifacts(request.branchId,
      { ...request, signal }),
    download: (request, signal) => sourceClient(request).downloadArtifact(request.artifactId,
      { sessionId: request.sessionId, expected: request.expected, maxBytes: request.maxBytes, signal }),
    onChange: render,
  });
  controller.setOwnerWritable(false);
  const experiments = nativeExperiments({ sourceClient });
  const investigation = bindNarrativeInvestigation(byId("narrative-investigation"));

  function sourceClient(request) {
    if (!frameReady || !client || client.state !== "connected"
        || client.tracker.sessionId !== request.sessionId) {
      throw new Error("Reconnect to the observed native owner before using its Lab services.");
    }
    return client;
  }

  function isVisible() { return visible && panel.open && !document.hidden; }

  function liveContext(watch, activate = false) {
    return { endpoint: watch.endpoint, sessionId: watch.sessionId, sourceId: watch.sourceId, activate };
  }

  function liveSourceIsCurrent(watch) {
    return Boolean(watch && liveWatch === watch && client === watch.owner && generation === watch.ownerGeneration
      && frameReady && client?.state === "connected" && client.tracker.sessionId === watch.sessionId
      && client.url === watch.endpoint && !document.hidden);
  }

  function playbackWatch() {
    const watch = liveWatch;
    return watch?.sourceId === playbackSourceId && liveSourceIsCurrent(watch)
      && watch.frame !== null && watch.deliveryEnabled ? watch : null;
  }

  function playbackRequest(watch) {
    const requestId = watch.playbackAttempt?.requestId;
    return requestId ? watch.owner.controlRequests().find((request) => request.requestId === requestId) : null;
  }

  function pollPlaybackReceipt(watch) {
    const attempt = watch.playbackAttempt;
    if (!attempt?.requestId || performance.now() - attempt.startedAt >= PLAYBACK_RECEIPT_TIMEOUT_MS) return;
    const request = playbackRequest(watch);
    if (request?.receipt?.application_state !== "admitted" || request.error) return;
    // The initial response can report admission before the owner applies the
    // command. Read its retained outcome on the existing control connection.
    try { watch.owner.retryControl(request.requestId); }
    catch {
      // An earlier lookup may still occupy the shared slot. The next poll can
      // retry the read, and Lab keeps the original reference if it times out.
    }
  }

  function livePlayback() {
    const watch = playbackWatch();
    if (!watch) return null;
    const { paused } = watch.frame.playback;
    // Watch is disposable. The control connection retains original mutations from every view.
    const dock = remotePauseDockState(watch.frame, watch.owner.controlRequests(), watch.sessionId);
    const attempt = watch.playbackAttempt;
    let message = attempt?.message ?? "";
    let pending = false;
    if (attempt?.requestId) {
      const request = playbackRequest(watch);
      const receipt = request?.receipt;
      if (receipt?.application_state === "applied") {
        pending = remoteControlApplicationPending(receipt, watch.frame.identity.controlRevision);
        message = pending ? "Waiting for the native frame that reflects the command."
          : receipt.journal_state === "failed" ? "Native playback applied. See its journal error in Lab." : "";
        if (!pending) watch.playbackAttempt = message ? { message } : null;
      } else if (receipt && receipt.application_state !== "admitted") {
        message = `Native command ${receipt.application_state}. See its outcome in Lab.`;
        watch.playbackAttempt = { message };
      } else {
        pending = true;
        message = request?.error || message || performance.now() - attempt.startedAt >= PLAYBACK_RECEIPT_TIMEOUT_MS
          ? "Native command unconfirmed. Open Lab to recover its outcome."
          : "Waiting for the native playback command.";
      }
    }
    if (!pending && (dock.playbackPending || dock.rulesPending)) {
      pending = true;
      message = "A retained native command is awaiting its application boundary. Open Lab to recover its outcome.";
    }
    const current = watch.owner.ownerAllowsMutation
      && BigInt(watch.owner.ownerStatus.identity.controlRevision) <= BigInt(watch.frame.identity.controlRevision);
    if (!message && !current) {
      message = watch.owner.ownerStatusAvailable && !watch.owner.ownerAllowsMutation
        ? "Native playback controls are unavailable. See owner status in Lab."
        : "Waiting for current native playback state.";
    }
    const status = watch.owner.ownerStatusAvailable ? watch.owner.ownerStatus : null;
    const frame = watch.frame;
    const sameConfig = status?.identity.configRevision === frame.identity.configRevision;
    const ruleSource = sameConfig && status.pauseRules ? {
      sourceId: watch.sourceId, sessionId: watch.sessionId,
      configRevision: status.identity.configRevision, rules: status.pauseRules,
    } : null;
    const pauseReason = paused && status?.playback.paused
      && status.identity.controlRevision === frame.identity.controlRevision
      && status.identity.tick === frame.identity.tick ? status.autoPauseReason ?? null : null;
    return { stopped: dock.paused, enabled: current && !pending, message, ruleSource, pauseReason };
  }

  function applyLivePauseRules(draft, rules) {
    const watch = playbackWatch();
    const state = livePlayback();
    const current = state?.ruleSource;
    if (!state?.enabled || !current || !draft || current.sourceId !== draft.sourceId
        || current.sessionId !== draft.sessionId || current.configRevision !== draft.configRevision) {
      throw new Error("Native pause rules changed or the owner is unavailable. Review the current values before applying.");
    }
    const attempt = controls.sendToOwner(watch.owner, "pause_rules", {
      sessionId: draft.sessionId, expectedConfigRevision: draft.configRevision, rules,
    });
    if (liveWatch === watch && attempt) watch.playbackAttempt = { ...attempt, startedAt: performance.now() };
    onPlaybackChange?.();
    return Boolean(attempt?.requestId);
  }

  function controlLivePlayback(action) {
    const watch = playbackWatch();
    const state = livePlayback();
    if (!watch || !state?.enabled || (action !== "toggle" && action !== "step")) return;
    if (action === "step" && !state.stopped) return;
    const command = action === "step" ? "step" : state.stopped ? "resume" : "pause";
    const attempt = controls.sendToOwner(watch.owner, command);
    if (liveWatch === watch && attempt) watch.playbackAttempt = { ...attempt, startedAt: performance.now() };
    onPlaybackChange?.();
  }

  function inspectionSourceIsCurrent(watch, uid, { sourceId, sessionId, epoch }) {
    return liveSourceIsCurrent(watch) && watch.sourceId === sourceId && watch.sessionId === sessionId
      && watch.frame !== null && watch.frame.payload.epoch === epoch
      && watch.frame.payload.agents.some((agent) => agent.uid === uid);
  }

  function cancelLiveInspections(watch, frame = null) {
    for (const [action, read] of watch.inspections) {
      if (frame && read.epoch === frame.payload.epoch && frame.payload.agents.some((agent) => agent.uid === read.uid)) continue;
      watch.inspections.delete(action);
      read.abort.abort();
    }
  }

  /** Read only the selected live owner's bounded detail, independently of Lab visibility or mutation health. */
  async function inspectLive(action, uid, { sourceId, sessionId, epoch, locusOffset = 0, deltaOffset = 0, signal } = {}) {
    const method = action === "inspect" ? "inspectAgent" : action === "brain" ? "inspectBrain"
      : action === "genome" ? "inspectGenome" : null;
    if (!method) throw new Error("Native live inspection supports only creature, brain and genome reads.");
    const watch = liveWatch;
    const source = { sourceId, sessionId, epoch };
    if (!inspectionSourceIsCurrent(watch, uid, source)) {
      throw new Error("The selected creature is no longer in this observed native source.");
    }
    if (signal?.aborted) throw signal.reason ?? new Error("Native inspection cancelled.");
    // Retain one current read per action. A new selection supersedes its older
    // request without waiting for an HTTP transport that may ignore cancellation.
    const previous = watch.inspections.get(action);
    const read = { uid, epoch, abort: new AbortController() };
    watch.inspections.set(action, read);
    previous?.abort.abort();
    const cancel = () => read.abort.abort(signal?.reason);
    const requireCurrent = () => {
      if (read.abort.signal.aborted) throw read.abort.signal.reason ?? new Error("Native inspection cancelled.");
      if (watch.inspections.get(action) !== read || !inspectionSourceIsCurrent(watch, uid, source)) {
        throw new Error("The native inspection source changed while its read was pending.");
      }
    };
    try {
      signal?.addEventListener("abort", cancel, { once: true });
      if (signal?.aborted) cancel();
      requireCurrent();
      const options = { sessionId, epoch, signal: read.abort.signal };
      if (action === "genome") Object.assign(options, { locusOffset, deltaOffset });
      const detail = await watch.owner[method](uid, options);
      requireCurrent();
      return detail;
    } finally {
      signal?.removeEventListener("abort", cancel);
      if (watch.inspections.get(action) === read) watch.inspections.delete(action);
    }
  }

  function renderLive() {
    const watch = liveWatch;
    byId("native-live-watch").disabled = !isVisible() || !frameReady || client?.state !== "connected" || Boolean(watch);
    byId("native-live-stop").disabled = !watch;
    byId("native-live-open").disabled = !watch?.frame || typeof onLive !== "function";
    byId("native-live-status").textContent = liveNotice
      + (watch?.displayError ? " World display unavailable: " + watch.displayError
        + " The latest native state remains available here. Open live World retries its display." : "");
    const field = byId("native-live-field"), caption = byId("native-live-caption");
    const frame = watch?.frame;
    if (!frame) {
      field.replaceChildren();
      caption.textContent = "";
      return;
    }
    const description = "Host " + watch.endpoint + " · owner " + watch.sessionId
      + " · last accepted tick " + frame.identity.tick + " · publication " + frame.identity.publicationRevision
      + " · observed " + (frame.playback.paused ? "paused" : "unpaused")
      + " · speed " + frame.playback.speedMultiplier + "×.";
    caption.textContent = description + (watch.inlineError ? " Canvas unavailable: " + watch.inlineError : "");
    // Only the latest accepted frame is retained. Remember a scalar drawing key,
    // not a second historical frame while the Lab panel is hidden.
    if (!isVisible() || watch.renderedPublication === frame.identity.publicationRevision) return;
    watch.renderedPublication = frame.identity.publicationRevision;
    try {
      if (!watch.renderer) {
        watch.canvas = document.createElement("canvas");
        watch.renderer = new CanvasRenderer(watch.canvas);
      }
      const { width, height } = frame.payload.world;
      const scale = Math.min(720 / width, 480 / height);
      const canvasWidth = Math.max(1, Math.round(width * scale));
      const canvasHeight = Math.max(1, Math.round(height * scale));
      if (watch.canvas.width !== canvasWidth) watch.canvas.width = canvasWidth;
      if (watch.canvas.height !== canvasHeight) watch.canvas.height = canvasHeight;
      watch.canvas.setAttribute("aria-label", "Observed native world at tick " + frame.identity.tick);
      watch.renderer.render(frame.payload,
        { environment: frame.environment, identity: frame.identity, generation: watch.sourceId });
      if (field.children[0] !== watch.canvas) field.replaceChildren(watch.canvas);
      watch.inlineError = null;
      caption.textContent = description;
    } catch (error) {
      watch.renderer?.destroy();
      watch.renderer = null;
      watch.canvas = null;
      watch.inlineError = errorText(error);
      field.replaceChildren();
      caption.textContent = description + " Canvas unavailable: " + watch.inlineError;
    }
  }

  function presentLive(watch, activate) {
    if (!liveSourceIsCurrent(watch) || !watch.frame || typeof onLive !== "function") return false;
    try {
      onLive(watch.frame, liveContext(watch, activate));
      if (liveWatch !== watch) return false;
      const retryingDisplay = !watch.deliveryEnabled;
      watch.deliveryEnabled = true;
      watch.displayError = null;
      if (retryingDisplay) updateEnabled();
      return true;
    } catch (error) {
      if (liveWatch !== watch) return false;
      watch.deliveryEnabled = false;
      watch.displayError = errorText(error);
      try { onLive(null, liveContext(watch)); }
      catch (closeError) { watch.displayError += " Could not close the previous World display: " + errorText(closeError); }
      renderLive();
      return false;
    }
  }

  function stopLive(message = "Native watching stopped. Choose Watch to start again.", sourceId) {
    const watch = liveWatch;
    if (!watch || (sourceId !== undefined && sourceId !== watch.sourceId)) return false;
    // Retire the source before disconnecting or notifying a reentrant consumer.
    liveWatch = null;
    cancelLiveInspections(watch);
    clearTimeout(watch.deadline);
    watch.observer?.disconnect();
    watch.renderer?.destroy();
    liveNotice = message;
    try { onLive?.(null, liveContext(watch)); }
    catch (error) { liveNotice += " Could not close the World display: " + errorText(error); }
    renderLive();
    return true;
  }

  function openLive() {
    const watch = liveWatch;
    if (!watch?.frame || typeof onLive !== "function") return;
    if (!liveSourceIsCurrent(watch)) {
      stopLive("The native source changed. Reconnect to its owner and choose Watch again.");
      return;
    }
    presentLive(watch, true);
    renderLive();
  }

  function startLive() {
    if (byId("native-live-watch").disabled || !isVisible() || !frameReady
        || !client || client.state !== "connected" || !decoder?.value || liveWatch) return;
    const owner = client, ownerGeneration = generation, sessionId = client.tracker.sessionId;
    controller.returnToLive();
    if (client !== owner || generation !== ownerGeneration || !frameReady || client.state !== "connected") return;
    const watch = { owner, ownerGeneration, sessionId, endpoint: owner.url,
      sourceId: "native-watch-" + (++liveSequence), observer: null, deadline: null,
      frame: null, renderer: null, canvas: null, renderedPublication: null,
      inspections: new Map(), playbackAttempt: null,
      deliveryEnabled: typeof onLive === "function", displayError: null, inlineError: null };
    liveWatch = watch;
    liveNotice = "Connecting a read-only native World stream…";
    try {
      // This observer never replaces the main command/intervention connection
      // or resets the original identities of its pending work.
      const observer = new RemoteStreamClient({
        url: watch.endpoint,
        channels: ["canvas"],
        maxFps: LIVE_MAX_FPS,
        decodeFrame: decoder.value.decode_remote_frame_binary,
        onState: (state) => {
          if (liveWatch !== watch) return;
          if (!liveSourceIsCurrent(watch)) {
            stopLive("The connected native owner changed. Choose Watch again after reconnecting.");
            return;
          }
          if (state.state === "connected") {
            if (state.sessionId !== watch.sessionId) {
              stopLive("The World stream belongs to a different native owner session. Reconnect and choose Watch again.");
              return;
            }
            liveNotice = watch.frame ? "Receiving native publications."
              : "Native World stream subscribed. Waiting for its first verified publication…";
          } else if (["error", "disconnected"].includes(state.state)) {
            stopLive("Native World stream ended: " + state.message + ". Choose Watch to try again.");
            return;
          } else liveNotice = state.message;
          renderLive();
        },
        onFrame: (frame) => {
          if (!liveSourceIsCurrent(watch)) return false;
          if (frame.schema !== "scriptbots.remote-frame.v2" || frame.kind !== "canvas"
              || frame.identity.sessionId !== watch.sessionId) {
            stopLive("The native World publication differs from the selected owner. Reconnect and choose Watch again.");
            return false;
          }
          const first = watch.frame === null;
          // Publish acceptance before callbacks can hide Lab. The stream ACK
          // records synchronous consumption, not successful painting in World.
          watch.frame = frame;
          cancelLiveInspections(watch, frame);
          clearTimeout(watch.deadline);
          watch.deadline = null;
          liveNotice = "Receiving native publications.";
          if (watch.deliveryEnabled) presentLive(watch, first);
          if (liveWatch === watch) renderLive();
          return true;
        },
      });
      watch.observer = observer;
      watch.deadline = setTimeout(() => {
        if (liveWatch === watch && !watch.frame) {
          stopLive("The native World stream did not publish within 20 seconds. Choose Watch to try again.");
        }
      }, CONNECTION_DEADLINE_MS);
      observer.connect();
    } catch (error) {
      if (liveWatch === watch) stopLive("Native World stream unavailable: " + errorText(error) + ". Choose Watch to try again.");
    }
    renderLive();
  }

  function returnToLive() {
    stopLive("Native watching stopped. Returned to the local live World.");
    controller.returnToLive();
  }

  function renderReplay() {
    const preview = controller.canvasPreview;
    byId("lab-replay-close").disabled = !preview && !controller.reviewPending;
    byId("lab-replay-world").disabled = !preview || typeof onReview !== "function";
    byId("lab-replay-save").disabled = !preview?.observationFile;
    byId("lab-replay-package").disabled = !controller.canOperate || !controller.selected;
    if (preview === renderedReplay) return;
    renderedReplay = preview;
    paintReplay(preview, byId("lab-replay-field"), byId("lab-replay-caption"));
  }

  function paintReplay(preview, field, caption, fromFile = false, reconstruction = "native") {
    field.replaceChildren();
    caption.textContent = "";
    if (!preview) return;
    const { frame, checkpoint, verification = { kind: "saved_cut" } } = preview;
    const source = "Host session " + preview.sourceSessionId + ". Checkpoint " + checkpoint.checkpoint_id
      + " at tick " + checkpoint.tick + ", digest " + checkpoint.world_digest_v1 + ". ";
    const evidence = fromFile ? "File reports host verification"
      : reconstruction === "browser" ? "Browser verified" : "Host verified";
    const proof = verification.kind === "captured_interval"
      ? evidence + " through tick " + verification.verifiedThroughTick + ", endpoint digest "
        + verification.capturedCurrentDigest + ". This is not a separate target-tick digest."
      : evidence + (fromFile ? " of the saved cut." : " the saved cut.");
    const count = frame.snapshot.agents.length;
    caption.textContent = (fromFile ? "Local observation. " : "") + "Viewing tick " + frame.identity.tick + " · " + count
      + (count === 1 ? " creature. " : " creatures. ") + source + proof;
    try {
      const canvas = document.createElement("canvas");
      const { width, height } = frame.snapshot.world;
      const scale = Math.min(720 / width, 480 / height);
      canvas.width = Math.max(1, Math.round(width * scale));
      canvas.height = Math.max(1, Math.round(height * scale));
      canvas.setAttribute("aria-label", "Reconstructed native world at tick " + frame.identity.tick);
      new CanvasRenderer(canvas).render(frame.snapshot, { environment: frame.environment, identity: frame.identity });
      field.append(canvas);
    } catch (error) {
      caption.textContent += " Canvas unavailable: " + errorText(error);
    }
  }

  function presentReview(preview) {
    // Installing a preview can switch panels and synchronously render again.
    // Mark it delivered first; hiding Lab only cancels unaccepted reads.
    renderedPreview = preview;
    if (preview !== null) stopLive("Native watching stopped to review the selected saved state.");
    const context = { endpoint: controller.source?.token ?? null };
    try { onReview?.(preview, context); }
    catch (error) {
      let detail = errorText(error);
      // A valid inline reconstruction remains useful when the local 3D field
      // cannot start. Retire an older World display without discarding its cut.
      if (preview !== null) {
        try { onReview?.(null, context); }
        catch (closeError) { detail += " Could not close the previous World view: " + errorText(closeError); }
      }
      controller.notice = "Could not display native review: " + detail
        + (preview ? " The accepted state remains available below. Open accepted state in World retries without reconstructing it again." : "");
      render();
    }
  }

  function renderPackageControls() {
    const file = byId("portable-review-file").files?.[0];
    const mode = byId("portable-review-engine").value;
    const helper = isVisible() && frameReady && client?.state === "connected";
    const browser = typeof createReplayWorker === "function" || typeof globalThis.Worker === "function";
    byId("portable-review-helper").textContent = mode === "browser"
      ? browser ? "Reconstruction runs in a separate browser worker. The file stays on this device; live playback stays independent."
        : "This browser cannot start a reconstruction worker. Choose a connected native host."
      : helper ? "Reconstruction host: " + client.url + " · session " + client.tracker.sessionId
        : "Connect to a native host to send it this package for reconstruction.";
    const submit = byId("portable-review-submit");
    submit.textContent = mode === "browser" ? "Reconstruct in browser" : "Send file and reconstruct";
    submit.disabled = !isVisible() || !(mode === "browser" ? browser : mode === "native" && helper)
      || !file || !file.size || file.size > MAX_REPLAY_PACKAGE_BYTES || !!packageRead;
    byId("portable-review-cancel").disabled = !packageRead;
    byId("portable-review-open").disabled = !acceptedPackage || typeof onReview !== "function";
  }

  function cancelPackageReview(message) {
    if (!packageRead) return;
    packageRead.cancellation.abort();
    if (message) byId("portable-review-status").textContent = message;
  }

  function openAcceptedPackage() {
    if (!isVisible() || !acceptedPackage || typeof onReview !== "function") return;
    stopLive("Native watching stopped to review a recorded package.");
    controller.returnToLive();
    try { onReview(acceptedPackage.preview, acceptedPackage.context); }
    catch (error) {
      byId("portable-review-status").textContent = "World display unavailable: " + errorText(error)
        + ". The reconstructed tick is available below.";
    }
  }

  function render() {
    renderPackageControls();
    renderCheckpointLab(panel, controller);
    renderLive();
    renderReplay();
    if (renderedReport !== controller.reportModel) {
      renderStudyReport(byId("lab-study-report"), controller.reportModel);
      renderedReport = controller.reportModel;
    }
    renderStudyTrajectories(byId("lab-study-trajectories"), controller.trajectoryModel);
    if (!controller.source) byId("lab-source").textContent = "Connect to a native host to browse its retained checkpoints and studies.";
    if (!controller.branch) byId("lab-branch-detail").textContent = "Choose a saved source for an independent study, or select a retained study to read its results.";
    if (!controller.notice) byId("lab-notice").textContent = "Choose a saved checkpoint or a retained study from this host.";
    const observed = client?.ownerStatus;
    const current = frameReady && client?.ownerStatusEnabled && client.ownerStatusAvailable
      && observed?.identity.sessionId === client.tracker.sessionId;
    ownerStatus.dataset.state = current ? observed.health : "unavailable";
    let ownerText = "Waiting for current owner health. Saving a new checkpoint is disabled.";
    if (observed) {
      ownerText = (current ? "Observed " : "Last observed ") + (observed.fault
        ? describeRemoteOwnerFault(observed)
        : "owner " + observed.lifecycle + ", " + observed.health
          + (observed.blocker ? " (" + observed.blocker + ")" : "") + "; "
          + (observed.playback.paused ? "paused" : "running") + " at tick " + observed.identity.tick + ".");
      ownerText += current && client.ownerAllowsMutation
        ? " Owner health permits checkpoint capture."
        : " Saving a new checkpoint is disabled. Retained sources and independent studies remain available while connected.";
    }
    if (client?.ownerStatusError) ownerText += " Status read failed: " + client.ownerStatusError;
    ownerStatus.textContent = ownerText;
    const connecting = pendingConnection !== null || ["connecting", "subscribing"].includes(client?.state);
    connectButton.disabled = !isVisible() || connecting;
    disconnectButton.disabled = pendingConnection === null && client === null;
    controls.render();
    const returnLive = byId("native-review-live");
    returnLive.disabled = controller.canvasPreview === null && !controller.reviewPending && !liveWatch;
    returnLive.textContent = controller.reviewPending ? "Cancel review" : "Return to local live World";
    if (renderedPreview !== controller.canvasPreview) presentReview(controller.canvasPreview);
    if (playbackSourceId !== null) onPlaybackChange?.();
  }

  function clearConnectionTimer() {
    if (connectionTimer !== null) clearTimeout(connectionTimer);
    connectionTimer = null;
  }

  function clearPollTimer() {
    if (pollTimer !== null) clearTimeout(pollTimer);
    pollTimer = null;
  }

  function revokeDownload() {
    if (downloadUrl !== null) URL.revokeObjectURL(downloadUrl);
    downloadUrl = null;
  }

  function poll() {
    pollTimer = null;
    const watch = playbackWatch();
    if (!controller.enabled && !watch) return;
    void client?.pollOwnerStatus();
    if (watch) pollPlaybackReceipt(watch);
    if (controller.enabled) {
      controller.poll();
      experiments.poll();
    }
    pollTimer = setTimeout(poll, POLL_MS);
  }

  function updateEnabled() {
    if (document.hidden && liveWatch) {
      stopLive("Native watching ended while this browser tab was hidden. Choose Watch again when you return.");
    } else if (!isVisible() && liveWatch && !liveWatch.frame) {
      stopLive("Native watching cancelled before its first publication. Open Lab and choose Watch again.");
    }
    if (!isVisible()) fileRead?.abort();
    if (!isVisible() || (packageRead?.mode === "native" && (!frameReady || client?.state !== "connected"))) {
      cancelPackageReview();
    }
    if (!isVisible() && pendingConnection !== null) {
      disconnect("Connection preparation cancelled. Open this panel and connect explicitly to continue.");
      return;
    }
    const enabled = isVisible() && frameReady && client?.state === "connected";
    controls.enable(isVisible(), Boolean(frameReady && client?.state === "connected"));
    creatureInspector.enable(isVisible(), Boolean(frameReady && client?.state === "connected"));
    experiments.enable(isVisible(), Boolean(frameReady && client?.state === "connected"));
    // Retained history is read only after an observed publication identifies the
    // native owner. Hiding the parent panel must also fence its nested queries.
    investigation.setSource(enabled ? client : null, enabled ? client.tracker.sessionId : null);
    const monitorOwner = enabled || Boolean(playbackWatch());
    client?.setOwnerStatusEnabled(monitorOwner);
    controller.setOwnerWritable(Boolean(enabled && client?.ownerAllowsMutation));
    controller.setEnabled(enabled);
    if (monitorOwner && pollTimer === null) pollTimer = setTimeout(poll, POLL_MS);
    if (!monitorOwner) clearPollTimer();
    if (!enabled) {
      if (pendingDownload !== null) {
        pendingDownload = null;
        downloadStatus.textContent = "Download cancelled because the native source or panel is inactive. Choose the artifact again to retry.";
      }
    }
    render();
  }

  function disconnect(message = "Native host disconnected. The local world and saved comparisons remain available.") {
    generation += 1;
    if (packageRead?.mode === "native") cancelPackageReview();
    stopLive("Native watching ended because the connected owner was disconnected.");
    pendingConnection = null;
    clearConnectionTimer();
    clearPollTimer();
    const previous = client;
    client = null;
    frameReady = false;
    controls.pause();
    creatureInspector.reset();
    previous?.disconnect();
    controller.setOwnerWritable(false);
    controller.reset("Connect explicitly to browse retained native checkpoints and studies.");
    controls.enable(isVisible(), false);
    experiments.reset();
    experiments.enable(isVisible(), false);
    investigation.setSource(null, null);
    revokeDownload();
    pendingDownload = null;
    downloadStatus.textContent = "";
    formError.textContent = "";
    connectionStatus.textContent = message;
    render();
  }

  function connectDecoded() {
    const request = pendingConnection;
    if (!request || !decoder?.value || request.generation !== generation || !isVisible()) return;
    pendingConnection = null;
    clearConnectionTimer();
    try {
      const next = new RemoteStreamClient({
        url: request.url,
        channels: ["telemetry", "canvas"],
        maxFps: 1,
        decodeFrame: decoder.value.decode_remote_frame_binary,
        onControlHistoryChange: (observed) => {
          if (client === next && request.generation === generation) {
            controls.changed(observed);
            if (playbackSourceId !== null) onPlaybackChange?.();
          }
        },
        onReceipt: (reply) => {
          if (client === next && request.generation === generation) controls.receipt(next, reply);
        },
        onOwnerStatus: (observed) => {
          if (client !== next || request.generation !== generation) return;
          controller.setOwnerWritable(Boolean(isVisible() && frameReady && observed.ownerAllowsMutation));
          render();
        },
        onState: (state) => {
          if (client !== next || request.generation !== generation) return;
          if (state.state !== "connected") {
            frameReady = false;
            creatureInspector.reset();
            stopLive("Native watching ended because its owner connection is unavailable. Reconnect and choose Watch again.");
            // An accepted read can outlive the Lab panel, but not its source.
            if (controller.canvasPreview !== null || controller.reviewPending) controller.returnToLive();
          }
          connectionStatus.textContent = state.state === "connected" && !frameReady
            ? "Native host subscribed. Waiting for its first verified publication…"
            : state.message;
          if (["error", "disconnected"].includes(state.state)) clearConnectionTimer();
          updateEnabled();
        },
        onFrame: (frame) => {
          if (client !== next || request.generation !== generation) return false;
          if (liveWatch && frame.identity.sessionId !== liveWatch.sessionId) {
            stopLive("Native watching ended because the observed owner session changed. Choose Watch again.");
          }
          controller.observe({ identity: frame.identity, snapshot: frame.payload }, next.url);
          experiments.observe(frame, next.url);
          frameReady = true;
          controls.observe(frame);
          creatureInspector.observe(frame, generation);
          clearConnectionTimer();
          connectionStatus.textContent = "Connected to " + next.url + " · owner " + frame.identity.sessionId
            + " · observed tick " + frame.identity.tick + ".";
          updateEnabled();
          return true;
        },
      });
      controls.prepare(next);
      client = next;
      connectionTimer = setTimeout(() => {
        if (client === next && request.generation === generation && !frameReady) {
          disconnect("The native host did not publish within 20 seconds. Check its endpoint and allowed browser Origin, then connect again.");
        }
      }, CONNECTION_DEADLINE_MS);
      next.connect();
      render();
    } catch (error) {
      if (request.generation === generation) disconnect("Native connection unavailable: " + errorText(error));
    }
  }

  function prepareDecoder() {
    if (decoder !== null) return decoder.ready;
    const slot = { value: null };
    decoder = slot;
    slot.ready = Promise.resolve().then(loadWasm).then((wasm) => {
      if (typeof wasm?.decode_remote_frame_binary !== "function") throw new Error("The shared WASM remote-frame decoder is unavailable.");
      slot.value = wasm;
      return wasm;
    }).catch((error) => {
      if (decoder === slot) decoder = null;
      throw error;
    });
    return slot.ready;
  }

  function connect() {
    if (!isVisible() || connectButton.disabled) return;
    let url;
    try { url = endpoint(address.value); controls.assertEndpoint(url); }
    catch (error) { connectionStatus.textContent = errorText(error); return; }
    disconnect("Preparing the native host protocol…");
    address.value = url;
    pendingConnection = { generation, url };
    const request = pendingConnection;
    connectionTimer = setTimeout(() => {
      if (pendingConnection === request) {
        disconnect("Native protocol initialization exceeded 20 seconds. Connect explicitly to try again.");
      }
    }, CONNECTION_DEADLINE_MS);
    render();
    void prepareDecoder().then(connectDecoded, (error) => {
      if (pendingConnection === request) disconnect("Native protocol unavailable: " + errorText(error));
    });
  }

  function action(id, operation) {
    const button = byId(id);
    button.addEventListener("click", async () => {
      if (button.disabled || !controller.canOperate) return;
      const source = client, revision = controller.generation;
      try { await operation(); }
      catch (error) {
        if (client === source && controller.generation === revision && controller.enabled) {
          controller.notice = errorText(error);
          controller.emit();
        }
      }
    });
  }

  function saveDownload(blob, filename) {
    revokeDownload();
    downloadUrl = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = downloadUrl;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
  }

  function download(id, operation) {
    const button = byId(id);
    button.addEventListener("click", async () => {
      if (button.disabled || !controller.canOperate) return;
      const source = client, revision = generation, observation = controller.generation;
      const pending = {};
      pendingDownload = pending;
      downloadStatus.textContent = "Verifying the selected artifact's recorded bytes…";
      try {
        const result = await operation();
        if (client !== source || generation !== revision || controller.generation !== observation || !controller.enabled) return;
        if (!result) {
          downloadStatus.textContent = "Download unavailable. " + (controller.notice || "No verified artifact was returned.");
          return;
        }
        saveDownload(result.blob, result.filename);
        downloadStatus.textContent = result.filename + " is ready to save. Its bytes match the recorded size and SHA-256; your browser manages the final save.";
      } catch (error) {
        if (client === source && generation === revision && controller.generation === observation && controller.enabled) {
          downloadStatus.textContent = "Download unavailable: " + errorText(error);
        }
      } finally {
        if (pendingDownload === pending) pendingDownload = null;
      }
    });
  }

  function number(id, label, optional = false) {
    const raw = byId(id).value.trim();
    if (optional && raw === "") return null;
    if (!raw || !DECIMAL.test(raw)) throw new Error(label + " requires a decimal number.");
    const value = Number(raw);
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new Error(label + " must be finite and within the simulation's numeric range.");
    }
    return value;
  }

  function treatment() {
    let value;
    switch (byId("lab-branch-kind").value) {
      case "unchanged": return null;
      case "drought": value = { type: "Drought", params: {
        region: null, duration_ticks: number("lab-drought-ticks", "Drought duration"),
        growth_scale: number("lab-growth-scale", "Food growth multiplier"),
      } }; break;
      case "resource_shock": value = { type: "ResourceShock", params: {
        region: null, bloom_amount: number("lab-bloom", "Food added per cell"),
        scorch: number("lab-scorch", "Fraction of food removed"),
      } }; break;
      case "temperature": value = { type: "TemperatureShift", params: {
        discomfort_rate: number("lab-discomfort", "Discomfort rate"),
        comfort_band: number("lab-comfort-band", "Temperature comfort band"),
      } }; break;
      case "cooperation": value = { type: "Cooperation", params: {
        food_sharing_rate: number("lab-sharing-rate", "Donor reserve fraction"),
        food_transfer_rate: number("lab-transfer-rate", "Sharing transfer amount"),
        food_sharing_distance: number("lab-sharing-distance", "Sharing distance"),
        reproduction_partner_chance: number("lab-partner-chance", "Crossover partner chance", true),
      } }; break;
      case "closed_world": {
        const policy = byId("lab-closed").value;
        if (!["true", "false"].includes(policy)) throw new Error("Choose an open or closed population injection policy.");
        value = { type: "ClosedWorld", params: { closed: policy === "true" } };
        break;
      }
      case "archive": return archiveStudyTreatment(number("lab-archive-count", "Archived cell count"),
        number("lab-archive-seed", "Archive placement seed"));
      default: throw new Error("Choose a supported study treatment.");
    }
    return validateLabIntervention(value);
  }

  function updateTreatmentFields() {
    const kind = byId("lab-branch-kind").value;
    for (const fields of form.querySelectorAll("[data-lab-kinds]")) {
      const active = fields.dataset.labKinds.split(" ").includes(kind);
      fields.hidden = !active;
      fields.disabled = !active;
    }
    formError.textContent = "";
    renderCheckpointLab(panel, controller);
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!controller.canLaunch || byId("lab-branch-launch").disabled || !form.reportValidity()) return;
    const source = client, revision = controller.generation;
    try {
      formError.textContent = "";
      const branchName = byId("lab-branch-name").value;
      const ticks = number("lab-branch-ticks", "Future tick horizon");
      if (byId("lab-branch-kind").value === "archive_elite") {
        await controller.launchArchive({ branchName, ticks });
      } else {
        const intervention = treatment();
        await controller.launch({ branchName, ticks, intervention,
          interventionDelayTicks: intervention === null ? 0 : number("lab-treatment-delay", "Treatment delay") });
      }
    } catch (error) {
      if (client === source && controller.generation === revision && controller.enabled) formError.textContent = errorText(error);
    }
  });
  byId("lab-branch-kind").addEventListener("change", updateTreatmentFields);
  byId("lab-archive-select").addEventListener("change", (event) => controller.selectArchiveElite(event.target.value));
  byId("lab-archive-placement-seed").addEventListener("input", (event) => controller.editArchiveSeed(event.target.value));

  for (const [id, operation] of [
    ["lab-checkpoint-save", () => controller.save()],
    ["lab-checkpoint-retry", () => controller.retrySave()],
    ["lab-checkpoint-refresh", () => controller.refresh(true)],
    ["lab-checkpoint-first", () => controller.firstPage()],
    ["lab-checkpoint-next", () => controller.nextPage()],
    ["lab-checkpoint-review", () => controller.reviewSelected()],
    ["lab-archive-inspect", () => controller.inspectArchive()],
    ["lab-archive-first", () => controller.inspectArchive()],
    ["lab-archive-next", () => controller.nextArchivePage()],
    ["lab-replay-seek", () => controller.seekReplay()],
    ["lab-history-refresh", () => controller.refreshHistory(true)],
    ["lab-history-first", () => controller.firstHistoryPage()],
    ["lab-history-next", () => controller.nextHistoryPage()],
    ["lab-branch-retry", () => controller.retryLaunch()],
    ["lab-branch-refresh", () => controller.refreshBranch(true)],
    ["lab-branch-cancel", () => controller.cancelBranch()],
    ["lab-recovery-refresh", () => controller.refreshRecovery()],
    ["lab-report-preview", () => controller.previewReport()],
    ["lab-trajectories-preview", () => controller.previewTrajectories()],
    ["lab-artifact-refresh", () => controller.refreshArtifacts(true)],
    ["lab-artifact-first", () => controller.firstArtifactPage()],
    ["lab-artifact-next", () => controller.nextArtifactPage()],
  ]) action(id, operation);
  action("lab-replay-package", async () => {
    const checkpoint = controller.selected;
    const sessionId = controller.source.sessionId;
    await controller.run("Download replay package", (signal) =>
      sourceClient({ sessionId }).downloadReplayPackage(checkpoint, { sessionId, signal }), (blob) => {
      if (controller.selected?.checkpoint_id !== checkpoint.checkpoint_id
          || controller.selected.checksum_blake3 !== checkpoint.checksum_blake3) return;
      saveDownload(blob, "scriptbots-" + checkpoint.checkpoint_id + ".sbreplay");
      controller.notice = "Replay package ready to save. Open it below to reconstruct recorded ticks in this browser, or use scriptbots-app replay --package with --target-tick offline.";
    });
  });
  byId("lab-replay-save").addEventListener("click", () => {
    const preview = controller.canvasPreview;
    if (isVisible() && controller.enabled && preview?.observationFile) {
      saveDownload(preview.observationFile, "scriptbots-replay-" + preview.sourceSessionId + "-tick-" + preview.frame.identity.tick + ".json");
    }
  });
  const packageFile = byId("portable-review-file");
  const packageEngine = byId("portable-review-engine");
  const packageStatus = byId("portable-review-status");
  const packageField = byId("portable-review-field"), packageCaption = byId("portable-review-caption");
  packageFile.addEventListener("change", () => {
    cancelPackageReview();
    acceptedPackage = null;
    paintReplay(null, packageField, packageCaption);
    const file = packageFile.files?.[0];
    packageStatus.textContent = file && (!file.size || file.size > MAX_REPLAY_PACKAGE_BYTES)
      ? "Choose a replay package between 1 byte and 32 MiB." : "";
    byId("portable-review-tick").value = "";
    renderPackageControls();
  });
  packageEngine.addEventListener("change", () => {
    cancelPackageReview("Cancelling reconstruction because its destination changed…");
    renderPackageControls();
  });
  byId("portable-review-tick").addEventListener("input", () => cancelPackageReview());
  byId("portable-review-cancel").addEventListener("click", () => cancelPackageReview("Cancelling reconstruction…"));
  byId("portable-review-open").addEventListener("click", openAcceptedPackage);
  byId("portable-review-submit").addEventListener("click", async () => {
    const file = packageFile.files?.[0], mode = packageEngine.value, helper = client;
    if (byId("portable-review-submit").disabled || !isVisible() || !file || packageRead) return;
    if (mode !== "browser" && (mode !== "native" || !helper)) return;
    const sessionId = mode === "native" ? helper.tracker.sessionId : null;
    const targetTick = byId("portable-review-tick").value.trim();
    const read = { mode, cancellation: new AbortController() };
    const { signal } = read.cancellation;
    packageRead = read;
    packageStatus.textContent = mode === "browser" ? "Reconstructing and verifying the recording in this browser…"
      : "Reconstructing the recording with " + helper.url + "…";
    renderPackageControls();
    try {
      const result = mode === "browser"
        ? await reviewPortableReplay(file, { targetTick, signal, createWorker: createReplayWorker })
        : await helper.reviewReplayPackage(file, { sessionId, targetTick, signal });
      if (signal.aborted || packageRead !== read || !isVisible() || packageFile.files?.[0] !== file
          || packageEngine.value !== mode || (mode === "native" && client !== helper)) return;
      const { preview, packageSha256, verifiedThroughTick, capturedCurrentDigest } = result;
      acceptedPackage = { preview, context: { endpoint: mode === "native" ? helper.url : null,
        helperSessionId: sessionId, reconstruction: mode, packageSha256, verifiedThroughTick, capturedCurrentDigest,
        targetDigest: result.targetDigest, targetDigestStatus: result.targetDigestStatus } };
      paintReplay(preview, packageField, packageCaption, false, mode);
      packageStatus.textContent = "Recorded session " + preview.sourceSessionId + " · ticks " + preview.checkpoint.tick
        + "–" + verifiedThroughTick + " · " + (mode === "browser" ? "browser-verified" : "host-verified")
        + " endpoint digest " + capturedCurrentDigest + "."
        + (result.targetDigestStatus === "computed" ? " Target world digest " + result.targetDigest + "."
          : result.targetDigestStatus === "pending_inputs"
            ? " The selected tick retains queued recorded inputs; it has no separate quiescent world digest." : "");
      openAcceptedPackage();
    } catch (error) {
      if (!signal.aborted && packageRead === read) packageStatus.textContent = "Package review failed: " + errorText(error);
    } finally {
      if (packageRead === read) {
        if (signal.aborted && /^(Reconstructing|Cancelling)/.test(packageStatus.textContent)) {
          packageStatus.textContent = "Reconstruction cancelled.";
        }
        packageRead = null;
      }
      renderPackageControls();
    }
  });
  const fileInput = byId("lab-replay-file"), fileStatus = byId("lab-replay-file-status");
  const fileField = byId("lab-replay-file-field"), fileCaption = byId("lab-replay-file-caption");
  const clearFile = byId("lab-replay-file-close");
  clearFile.addEventListener("click", () => {
    fileRead?.abort();
    paintReplay(null, fileField, fileCaption);
    fileStatus.textContent = "";
    clearFile.disabled = true;
  });
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (!isVisible() || fileRead || !file) return;
    if (!file.size || file.size > MAX_CHECKPOINT_CANVAS_BYTES) {
      fileStatus.textContent = "Choose a recorded replay JSON file between 1 byte and 12 MiB.";
      return;
    }
    const read = new AbortController();
    fileRead = read;
    fileInput.disabled = true;
    clearFile.disabled = false;
    fileStatus.textContent = "Reading observation…";
    try {
      const wasm = await prepareDecoder();
      const preview = await readReplayObservation(file, wasm.decode_remote_frame_binary, read.signal);
      if (read.signal.aborted || !isVisible()) return;
      paintReplay(preview, fileField, fileCaption, true);
      fileStatus.textContent = file.name || "Local replay observation";
    } catch (error) {
      if (!read.signal.aborted) fileStatus.textContent = "Observation unavailable: " + errorText(error);
    } finally {
      fileRead = null;
      fileInput.disabled = false;
      clearFile.disabled = !fileCaption.textContent;
      if (read.signal.aborted) fileStatus.textContent = "";
    }
  });
  for (const [id, delta] of [["lab-replay-back-ten", -10], ["lab-replay-back-one", -1],
    ["lab-replay-forward-one", 1], ["lab-replay-forward-ten", 10]]) {
    const button = byId(id);
    button.addEventListener("click", () => {
      if (!button.disabled) controller.stepReplayTick(delta);
    });
  }
  byId("lab-replay-tick").addEventListener("input", (event) => controller.editReplayTick(event.target.value));
  byId("lab-replay-tick").addEventListener("keydown", (event) => {
    if (event.key === "Enter") { event.preventDefault(); void controller.seekReplay(); }
  });
  byId("native-review-live").addEventListener("click", returnToLive);
  byId("native-live-watch").addEventListener("click", startLive);
  byId("native-live-stop").addEventListener("click", () => stopLive());
  byId("native-live-open").addEventListener("click", openLive);
  byId("lab-replay-close").addEventListener("click", () => {
    if (!byId("lab-replay-close").disabled) controller.returnToLive();
  });
  byId("lab-replay-world").addEventListener("click", () => {
    if (byId("lab-replay-world").disabled || !controller.canvasPreview) return;
    controller.notice = "Opening the accepted native state in World. No reconstruction request was sent.";
    presentReview(controller.canvasPreview);
    render();
  });
  for (const [id, select] of [
    ["lab-checkpoint-select", (value) => controller.select(value)],
    ["lab-history-select", (value) => controller.selectStudy(value)],
    ["lab-artifact-select", (value) => controller.selectArtifact(value)],
    ["lab-recovery-select", (value) => controller.selectRecoveryReference(value)],
  ]) {
    const input = byId(id);
    input.addEventListener("change", async () => {
      if (input.disabled || !controller.canOperate) return;
      const source = client, revision = controller.generation;
      try { await select(input.value); }
      catch (error) {
        if (client === source && controller.generation === revision && controller.enabled) {
          controller.notice = errorText(error);
          controller.emit();
        }
      }
    });
  }
  for (const [id, forget, description] of [
    ["lab-checkpoint-forget", () => controller.forgetSave(), "the original checkpoint save"],
    ["lab-branch-forget", () => controller.forgetLaunch(), "the original study"],
    ["lab-recovery-forget", () => controller.forgetRecoveryReference(), "the selected original request"],
  ]) {
    const button = byId(id);
    button.addEventListener("click", () => {
      if (button.disabled || !controller.canOperate) return;
      if (window.confirm("Forget the retry reference for " + description
          + "? It may already have run or may still finish. This does not cancel server work. Inspect retained checkpoints and studies before submitting another request.")) forget();
    });
  }
  download("lab-checkpoint-download", () => controller.downloadCheckpoint());
  download("lab-report-download", () => controller.downloadReport());
  download("lab-artifact-download", () => controller.downloadSelectedArtifact());
  connectButton.addEventListener("click", connect);
  disconnectButton.addEventListener("click", () => disconnect());
  address.addEventListener("input", () => {
    if (pendingConnection !== null) disconnect("The endpoint changed. Connect explicitly to the new address.");
  });
  address.addEventListener("keydown", (event) => {
    if (event.key === "Enter") { event.preventDefault(); connect(); }
  });
  panel.addEventListener("toggle", updateEnabled);
  document.addEventListener("visibilitychange", updateEnabled);
  window.addEventListener("pagehide", () => { cancelPackageReview(); disconnect(); });
  updateTreatmentFields();
  render();

  return {
    enable(value, sourceId = null) {
      const leavingPlayback = playbackSourceId !== null && sourceId === null;
      visible = Boolean(value);
      playbackSourceId = sourceId;
      updateEnabled();
      if (leavingPlayback) onPlaybackChange?.();
    },
    livePlayback,
    controlLivePlayback,
    applyLivePauseRules,
    returnToLive,
    closeReview() { controller.returnToLive(); },
    stopLive(sourceId) { return stopLive(undefined, sourceId); },
    openLive,
    inspectLive,
    disconnect,
  };
}
