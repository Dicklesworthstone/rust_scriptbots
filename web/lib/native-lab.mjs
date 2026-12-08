import { RemoteStreamClient, describeRemoteOwnerFault, readReplayObservation, MAX_CHECKPOINT_CANVAS_BYTES } from "./remote.js";
import { CheckpointLabController, renderCheckpointLab, archiveStudyTreatment,
  validateLabIntervention } from "./checkpoint-lab.js";
import { renderStudyReport, renderStudyTrajectories } from "./study-report.js";
import { nativeExperiments } from "./native-experiments.mjs";
import { nativeControls } from "./native-controls.mjs";
import { CanvasRenderer } from "./renderers/canvas.js";
import { bindNarrativeInvestigation } from "./narrative.js";

const CONNECTION_DEADLINE_MS = 20000;
const POLL_MS = 1000;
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
export function nativeLab({ loadWasm = loadDecoder, onReview } = {}) {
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
  let renderedReport;
  let renderedReplay;
  let renderedPreview = null;

  const controls = nativeControls({
    getClient: () => client,
    connectTo: (url) => { address.value = url; connect(); },
    disconnect,
  });
  const controller = new CheckpointLabController({
    tabStorage: () => window.sessionStorage,
    list: (request, signal) => sourceClient(request).listCheckpoints({ ...request, signal }),
    listStudies: (request, signal) => sourceClient(request).listCheckpointBranches({ ...request, signal }),
    save: (request, signal) => sourceClient(request).saveCheckpoint(request, { signal }),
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

  function renderReplay() {
    const preview = controller.canvasPreview;
    byId("lab-replay-close").disabled = !preview && !controller.reviewPending;
    byId("lab-replay-world").disabled = !preview || typeof onReview !== "function";
    byId("lab-replay-save").disabled = !preview?.observationFile;
    if (preview === renderedReplay) return;
    renderedReplay = preview;
    paintReplay(preview, byId("lab-replay-field"), byId("lab-replay-caption"));
  }

  function paintReplay(preview, field, caption, fromFile = false) {
    field.replaceChildren();
    caption.textContent = "";
    if (!preview) return;
    const { frame, checkpoint, verification = { kind: "saved_cut" } } = preview;
    const source = "Host session " + preview.sourceSessionId + ". Checkpoint " + checkpoint.checkpoint_id
      + " at tick " + checkpoint.tick + ", digest " + checkpoint.world_digest_v1 + ". ";
    const evidence = fromFile ? "File reports host verification" : "Host verified";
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

  function render() {
    renderCheckpointLab(panel, controller);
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
    returnLive.disabled = controller.canvasPreview === null && !controller.reviewPending;
    returnLive.textContent = controller.reviewPending ? "Cancel review" : "Return to local live World";
    if (renderedPreview !== controller.canvasPreview) presentReview(controller.canvasPreview);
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
    if (!controller.enabled) return;
    void client?.pollOwnerStatus();
    controller.poll();
    experiments.poll();
    pollTimer = setTimeout(poll, POLL_MS);
  }

  function updateEnabled() {
    if (!isVisible()) fileRead?.abort();
    if (!isVisible() && pendingConnection !== null) {
      disconnect("Connection preparation cancelled. Open this panel and connect explicitly to continue.");
      return;
    }
    const enabled = isVisible() && frameReady && client?.state === "connected";
    controls.enable(isVisible(), Boolean(frameReady && client?.state === "connected"));
    experiments.enable(isVisible(), Boolean(frameReady && client?.state === "connected"));
    // Retained history is read only after an observed publication identifies the
    // native owner. Hiding the parent panel must also fence its nested queries.
    investigation.setSource(enabled ? client : null, enabled ? client.tracker.sessionId : null);
    client?.setOwnerStatusEnabled(enabled);
    controller.setOwnerWritable(Boolean(enabled && client?.ownerAllowsMutation));
    controller.setEnabled(enabled);
    if (enabled && pollTimer === null) pollTimer = setTimeout(poll, POLL_MS);
    if (!enabled) {
      clearPollTimer();
      if (pendingDownload !== null) {
        pendingDownload = null;
        downloadStatus.textContent = "Download cancelled because the native source or panel is inactive. Choose the artifact again to retry.";
      }
    }
    render();
  }

  function disconnect(message = "Native host disconnected. The local world and saved comparisons remain available.") {
    generation += 1;
    pendingConnection = null;
    clearConnectionTimer();
    clearPollTimer();
    const previous = client;
    client = null;
    frameReady = false;
    controls.pause();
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
          if (client === next && request.generation === generation) controls.changed(observed);
        },
        onReceipt: (reply) => {
          if (client === next && request.generation === generation) controls.receipt(next, reply);
        },
        onOwnerStatus: (observed) => {
          if (client !== next || request.generation !== generation) return;
          controller.setOwnerWritable(Boolean(frameReady && observed.ownerAllowsMutation));
          render();
        },
        onState: (state) => {
          if (client !== next || request.generation !== generation) return;
          if (state.state !== "connected") {
            frameReady = false;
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
          controller.observe({ identity: frame.identity, snapshot: frame.payload }, next.url);
          experiments.observe(frame, next.url);
          frameReady = true;
          controls.observe(frame);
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
        food_sharing_rate: number("lab-sharing-rate", "Legacy sharing fraction"),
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
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!controller.canLaunch || byId("lab-branch-launch").disabled || !form.reportValidity()) return;
    const source = client, revision = controller.generation;
    try {
      formError.textContent = "";
      const intervention = treatment();
      await controller.launch({ branchName: byId("lab-branch-name").value,
        ticks: number("lab-branch-ticks", "Future tick horizon"), intervention,
        interventionDelayTicks: intervention === null ? 0 : number("lab-treatment-delay", "Treatment delay") });
    } catch (error) {
      if (client === source && controller.generation === revision && controller.enabled) formError.textContent = errorText(error);
    }
  });
  byId("lab-branch-kind").addEventListener("change", updateTreatmentFields);

  for (const [id, operation] of [
    ["lab-checkpoint-save", () => controller.save()],
    ["lab-checkpoint-retry", () => controller.retrySave()],
    ["lab-checkpoint-refresh", () => controller.refresh(true)],
    ["lab-checkpoint-first", () => controller.firstPage()],
    ["lab-checkpoint-next", () => controller.nextPage()],
    ["lab-checkpoint-review", () => controller.reviewSelected()],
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
  byId("lab-replay-save").addEventListener("click", () => {
    const preview = controller.canvasPreview;
    if (isVisible() && controller.enabled && preview?.observationFile) {
      saveDownload(preview.observationFile, "scriptbots-replay-" + preview.sourceSessionId + "-tick-" + preview.frame.identity.tick + ".json");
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
  byId("native-review-live").addEventListener("click", () => controller.returnToLive());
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
  window.addEventListener("pagehide", () => disconnect());
  updateTreatmentFields();
  render();

  return {
    enable(value) { visible = Boolean(value); updateEnabled(); },
    returnToLive() { controller.returnToLive(); },
    disconnect,
  };
}
