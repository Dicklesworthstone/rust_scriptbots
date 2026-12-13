import { remoteCommandHistoryView, describeRemoteCommandReceipt,
  REMOTE_CONTROL_RECOVERY_LIMITS, RemoteStepBatchController, STEP_BATCH_LIMITS } from "./remote.js";
import { RemoteCommandRecoveryStore } from "./continuation-store.js";
import { InterventionController, renderInterventions, validateInterventionAction } from "./interventions.js";
import { CanvasRenderer } from "./renderers/canvas.js";
import { worldProjection, visitWorldCopies } from "./world-view.js";

const errorText = (error) => String(error?.message || error || "Unknown native command failure").slice(0, 1024);
const DECIMAL = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

/** Native commands retain their original identities and never control a browser owner. */
export function nativeControls({ getClient, connectTo, disconnect }) {
  const byId = (name) => document.getElementById("native-owner-" + name);
  const panel = byId("controls");
  const history = byId("command-history");
  const batchElement = (name) => document.getElementById("native-batch-" + name);
  const batchPanel = batchElement("controls");
  const interventionField = (name) => document.getElementById("native-intervention-" + name);
  const interventionPanel = interventionField("toolbox");
  const recovery = new RemoteCommandRecoveryStore(() => window.sessionStorage);
  let visible = false;
  let available = false;
  let retainedClient = null;
  let selectedRequestId = null;
  let notice = null;
  let interventionEndpoint = null;
  let interventionFrame = null;
  let interventionGeneration = 0;
  let interventionNeedsAttach = true;
  let interventionConflict = null;
  let renderedInterventionFrame = null;
  let renderedInterventionDraft = null;
  let renderedInterventionBoundary = null;
  let interventionCanvas = null;
  let interventionRenderer = null;
  let interventionCanvasError = null;
  let regionSource = null;
  let regionPick = null;
  let regionNotice = "";

  recovery.read();
  const batch = new RemoteStepBatchController({
    getClient,
    canAdvance: () => isBatchVisible() && canMutate(),
    onChange: renderBatch,
    tabStorage: () => window.sessionStorage,
  });
  const interventions = new InterventionController({
    send: (request, signal) => interventionClient(request.sessionId, true).intervene(request, { signal }),
    status: (commandId, sessionId, signal) => interventionClient(sessionId).interventionStatus(commandId, { sessionId, signal }),
    history: (request, signal) => interventionClient(request.sessionId).interventionHistory({ ...request, signal }),
    onChange: renderInterventionView,
  });

  function isVisible() { return visible && panel.open && !document.hidden; }
  function isBatchVisible() { return isVisible() && batchPanel.open; }
  function isInterventionVisible() { return isVisible() && interventionPanel.open; }
  function historyClient() { return getClient() ?? retainedClient; }
  function canRead() { return isVisible() && available && getClient()?.state === "connected"; }
  function canMutate() { return canRead() && getClient().ownerAllowsMutation; }

  function canReadInterventions() {
    const client = getClient();
    return isInterventionVisible() && canRead() && !interventionNeedsAttach && !interventionConflict
      && !interventions.attachmentError && interventions.frame && client.url === interventionEndpoint
      && client.tracker.sessionId === interventions.frame.identity.sessionId;
  }

  function canStageInterventions() {
    return canReadInterventions() && canMutate() && interventions.frame.playback?.paused === true
      && getClient().ownerStatus?.playback.paused === true;
  }

  function interventionClient(sessionId, mutation = false) {
    const client = getClient();
    if (!canReadInterventions() || client.tracker.sessionId !== sessionId
        || (mutation && !canStageInterventions())) {
      throw new Error("Reconnect to the intervention's original native owner; staging also requires current health and its observed paused frame.");
    }
    return client;
  }

  function regionSourceKey(frame, endpoint = interventionEndpoint) {
    return frame ? JSON.stringify([interventionGeneration, endpoint, frame.identity.sessionId,
      frame.snapshot.epoch, frame.snapshot.world.width, frame.snapshot.world.height]) : null;
  }

  function interventionBoundary(frame) {
    return frame ? JSON.stringify([regionSourceKey(frame), frame.identity.tick,
      frame.identity.publicationRevision, frame.identity.scientificRevision,
      frame.identity.controlRevision, frame.identity.configRevision, frame.playback?.paused]) : null;
  }

  function cancelRegionPick(message = "") {
    if (regionPick) regionNotice = message;
    regionPick = null;
  }

  function resetRegionDraft(source = null, message = "") {
    regionSource = source;
    regionPick = null;
    regionNotice = message;
    for (const [name, value] of [["shape", "all"], ["x", "0"], ["y", "0"],
      ["radius", "10"], ["w", "20"], ["h", "20"]]) interventionField("region-" + name).value = value;
    interventionField("form-error").textContent = "";
  }

  function canEditRegion() {
    return canStageInterventions() && regionSource !== null
      && regionSource === regionSourceKey(interventions.frame);
  }

  function interventionRegion() {
    const frame = interventions.frame;
    if (!frame || regionSource !== regionSourceKey(frame)) {
      throw new Error("Wait for the current owner's verified world before choosing a region.");
    }
    const shape = interventionField("region-shape").value;
    if (shape === "all") return { shape };
    if (!["disc", "rect"].includes(shape)) throw new Error("Choose the whole world, a disc or a rectangle.");
    const region = { shape, x: interventionNumber("region-x"), y: interventionNumber("region-y") };
    const width = Math.fround(frame.snapshot.world.width), height = Math.fround(frame.snapshot.world.height);
    if (shape === "disc") {
      region.radius = interventionNumber("region-radius");
      const radius = Math.fround(region.radius), limit = Math.fround(Math.min(width, height) * 0.5);
      if (radius <= 0 || radius > limit) {
        throw new Error("Disc radius must be positive and at most " + limit + " native world units after f32 conversion.");
      }
    } else {
      region.w = interventionNumber("region-w");
      region.h = interventionNumber("region-h");
      if (Math.fround(region.w) <= 0 || Math.fround(region.h) <= 0
          || Math.fround(region.w) > width || Math.fround(region.h) > height) {
        throw new Error("Rectangle width and height must be positive and at most " + width + " × " + height
          + " native world units after f32 conversion.");
      }
    }
    // Keep the entered payload intact. The native owner converts its fields to f32;
    // world bounds compare those same converted scalars without clamping a draft.
    return region;
  }

  function regionDraft() {
    const kind = interventionField("kind").value;
    const signature = JSON.stringify([regionSource, kind, ...["shape", "x", "y", "radius", "w", "h"]
      .map((name) => interventionField("region-" + name).value)]);
    if (kind === "set_closed_world") return { region: null, error: null, signature, global: true };
    try { return { region: interventionRegion(), error: null, signature, global: false }; }
    catch (error) { return { region: null, error: errorText(error), signature, global: false }; }
  }

  function describeRegion(region) {
    if (!region) return "global population injection policy (no region)";
    if (region.shape === "all") return "the whole world";
    if (region.shape === "disc") return "disc centered at (" + region.x + ", " + region.y + "), radius " + region.radius;
    return "rectangle from (" + region.x + ", " + region.y + "), width " + region.w + ", height " + region.h;
  }

  function clearInterventionCanvas() {
    interventionRenderer?.destroy();
    interventionRenderer = null;
    interventionCanvas = null;
    renderedInterventionFrame = null;
    renderedInterventionDraft = null;
    renderedInterventionBoundary = null;
    interventionField("world").replaceChildren();
  }

  function paintRegion(region, frame) {
    const canvas = interventionCanvas, context = interventionRenderer.ctx;
    const projection = worldProjection(frame.snapshot.world, canvas.width, canvas.height);
    context.fillStyle = "rgba(251, 191, 36, 0.16)";
    context.strokeStyle = "rgb(251, 191, 36)";
    context.lineWidth = 1.5;
    if (region.shape === "all") {
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.strokeRect(0.75, 0.75, canvas.width - 1.5, canvas.height - 1.5);
      return;
    }
    // These bounded copies illustrate the draft only. No canvas sample predicts
    // native cell membership, affected creatures or queued ecological effects.
    const wrap = (value, extent) => {
      const remainder = Math.fround(value) % extent;
      const wrapped = remainder < 0 ? remainder + extent : remainder;
      return wrapped === extent ? 0 : wrapped;
    };
    const position = [wrap(region.x, projection.worldWidth), wrap(region.y, projection.worldHeight)];
    const width = Math.fround(region.shape === "disc" ? region.radius : region.w)
      * projection.periodX / projection.worldWidth;
    const height = Math.fround(region.shape === "disc" ? region.radius : region.h)
      * projection.periodY / projection.worldHeight;
    visitWorldCopies(position, projection, Math.max(width, height), (x, y) => {
      if (region.shape === "disc") {
        context.beginPath();
        context.ellipse(x, y, width, height, 0, 0, Math.PI * 2);
        context.fill();
        context.stroke();
      } else {
        context.fillRect(x, y, width, height);
        context.strokeRect(x, y, width, height);
      }
    });
  }

  function renderRegionDraft(draft) {
    const editable = canEditRegion(), shape = interventionField("region-shape").value;
    const fieldset = interventionField("region");
    fieldset.hidden = draft.global;
    fieldset.disabled = !editable || draft.global;
    interventionField("region-shape").disabled = fieldset.disabled;
    for (const fields of interventionPanel.querySelectorAll("[data-native-intervention-shapes]")) {
      fields.hidden = draft.global || !fields.dataset.nativeInterventionShapes.split(" ").includes(shape);
      for (const input of fields.querySelectorAll("input, select")) input.disabled = !editable || fields.hidden;
    }
    const canPlace = editable && !draft.global && ["disc", "rect"].includes(shape)
      && interventionCanvas && renderedInterventionBoundary === interventionBoundary(interventions.frame);
    if (regionPick && (!canPlace || regionPick.boundary !== renderedInterventionBoundary
        || regionPick.signature !== draft.signature)) {
      cancelRegionPick("Canvas placement cancelled because the draft, displayed publication or native authority changed. Choose placement again to use the current world.");
    }
    const place = interventionField("region-place");
    place.disabled = !canPlace;
    place.textContent = regionPick ? "Cancel canvas placement"
      : shape === "rect" ? "Place rectangle origin on canvas" : "Place disc center on canvas";
    place.setAttribute("aria-pressed", String(Boolean(regionPick)));
    interventionField("world").dataset.placing = String(Boolean(regionPick));
    if (!draft.global && !editable) interventionField("stage").disabled = true;
    const summary = interventionField("region-summary");
    summary.dataset.state = draft.global ? "global" : !editable ? "inactive" : draft.error ? "invalid" : regionPick ? "selecting" : "draft";
    summary.dataset.shape = draft.global ? "global" : shape;
    summary.dataset.selection = regionPick ? "armed" : "inactive";
    let message = draft.global ? "Population injection policy applies to the whole native world and has no region."
      : draft.error ? "Region draft is not ready: " + draft.error
        : "Draft for the next new request: " + describeRegion(draft.region)
          + ". Coordinates wrap across world edges. The shaded outline is illustrative; native f32 values determine actual membership. Effect counts come only from native history.";
    if (!draft.global && !editable) message += " Region editing requires the current, healthy native owner and its verified paused world.";
    if (regionPick) message += " Click this paused canvas to place the " + (shape === "disc" ? "center" : "origin")
      + ". Numeric fields provide the same placement without a pointer.";
    else if (regionNotice) message += " " + regionNotice;
    if (interventions.retained) message += " Retained original request: "
      + describeRegion(interventions.retained.request.intervention.region)
      + " at epoch " + interventions.retained.request.epoch
      + ". Retry sends that exact original request, regardless of this draft.";
    summary.textContent = message;
  }

  function renderInterventionView() {
    renderInterventions(interventionPanel, interventions, "native-intervention-");
    const frame = interventions.frame, frameStatus = interventionField("frame");
    const world = interventionField("world");
    const draft = regionDraft();
    if (!isInterventionVisible() || !frame) {
      if (interventionCanvas) clearInterventionCanvas();
      interventionCanvasError = null;
    } else if (renderedInterventionFrame !== frame || renderedInterventionDraft !== draft.signature) {
      interventionCanvasError = null;
      try {
        if (!interventionCanvas) {
          interventionCanvas = document.createElement("canvas");
          interventionCanvas.setAttribute("role", "img");
          interventionRenderer = new CanvasRenderer(interventionCanvas);
          world.append(interventionCanvas);
        }
        const canvas = interventionCanvas;
        const { width, height } = frame.snapshot.world;
        const scale = Math.min(480 / width, 320 / height);
        canvas.width = Math.max(1, Math.round(width * scale));
        canvas.height = Math.max(1, Math.round(height * scale));
        canvas.setAttribute("aria-label", "Observed native world at tick " + frame.identity.tick
          + (draft.region ? ". Illustrative draft region: " + describeRegion(draft.region) : "")
          + ". Region coordinates can also be entered numerically.");
        if (!interventionRenderer.render(frame.snapshot, { environment: frame.environment,
          identity: frame.identity, generation: interventionGeneration })) throw new Error("The native world canvas could not be drawn.");
        if (draft.region) paintRegion(draft.region, frame);
        renderedInterventionFrame = frame;
        renderedInterventionDraft = draft.signature;
        renderedInterventionBoundary = interventionBoundary(frame);
      } catch (error) {
        interventionCanvasError = errorText(error);
        clearInterventionCanvas();
      }
    }
    renderRegionDraft(draft);
    frameStatus.dataset.state = frame ? canReadInterventions() ? "current" : "last-observed" : "unavailable";
    frameStatus.dataset.preview = interventionCanvasError ? "unavailable" : world.children.length ? "rendered" : "inactive";
    frameStatus.textContent = frame
      ? (canReadInterventions() ? "Observed native canvas frame: " : "Last observed native canvas frame: ")
        + interventionEndpoint + "; owner " + frame.identity.sessionId + ", epoch " + frame.snapshot.epoch
        + ", tick " + frame.identity.tick + ", " + (frame.playback.paused ? "paused" : "running")
        + ", control revision " + frame.identity.controlRevision + "."
        + (canReadInterventions() ? "" : " This observation does not currently authorize intervention requests.")
      : "Waiting for a verified native canvas frame. Telemetry alone cannot authorize an ecological intervention.";
    if (interventionCanvasError) frameStatus.textContent += " Canvas preview unavailable: " + interventionCanvasError
      + ". The verified source still supports numeric region entry; canvas placement is disabled.";
    // Pausing a running owner must remain available while ecological staging is
    // waiting for a paused frame. These buttons use the same native command history.
    const playback = canReadInterventions() && canMutate();
    interventionField("pause").disabled = !playback || interventions.frame?.playback.paused === true;
    for (const action of ["step", "resume"]) interventionField(action).disabled = !playback
      || interventions.frame?.playback.paused !== true || Boolean(interventions.commandPending);
    const retained = interventions.retained, receipt = interventions.receipt;
    interventionField("request").dataset.requestId = retained?.request.requestId ?? "";
    interventionField("request").dataset.sessionId = retained?.request.sessionId ?? "";
    interventionField("receipt").dataset.applicationState = receipt?.applicationState ?? "";
    interventionField("receipt").dataset.journalState = receipt?.journalState ?? "";
    interventionField("original").textContent = retained ? JSON.stringify(retained.request, null, 2) : "No retained native intervention request.";
    const recoveryStatus = interventionField("recovery-status");
    recoveryStatus.dataset.state = interventionConflict ? "source-mismatch"
      : !interventions.enabled ? "inactive" : retained ? "retained" : "ready";
    recoveryStatus.textContent = retained
      ? "Original request retained in this page for " + interventionEndpoint + "; owner " + retained.request.sessionId
        + ". Retry preserves its complete original payload and revision guard. Reloading or closing this page loses this intervention reference."
      : "Native interventions apply to the connected host. Their original request is retained in this page only; it is not saved for reload.";
    if (interventionConflict) recoveryStatus.textContent += " " + interventionConflict;
    else if (interventions.attachmentError) recoveryStatus.textContent += " " + interventions.attachmentError;
    interventionField("reconnect").disabled = !isInterventionVisible() || !retained || !interventionEndpoint;
    interventionField("forget").disabled = !isInterventionVisible() || !retained;
  }

  function syncInterventions() {
    interventions.setMutationAllowed(Boolean(canStageInterventions()));
    interventions.setEnabled(Boolean(canReadInterventions()));
    renderInterventionView();
  }

  function observeIntervention(frame) {
    const client = getClient();
    if (!client || client.state !== "connected" || client.tracker.sessionId !== frame.identity.sessionId) return;
    interventionFrame = frame;
    const source = regionSourceKey(frame, client.url);
    if (regionSource !== source) resetRegionDraft(source, regionSource === null ? ""
      : "Region draft reset to the whole world because its owner, evolution epoch or world size changed.");
    const original = interventions.retained?.request;
    if (original && (interventionEndpoint !== client.url || original.sessionId !== frame.identity.sessionId)) {
      interventions.setEnabled(false);
      interventions.setMutationAllowed(false);
      interventionConflict = "The connected source differs from this retained request. Reconnect to its original endpoint and owner session, or explicitly forget it before staging on another owner.";
      renderInterventionView();
      return;
    }
    if (interventionEndpoint !== client.url) {
      interventions.setEnabled(false);
      interventions.reset();
      interventionNeedsAttach = true;
    }
    interventionEndpoint = client.url;
    interventionConflict = null;
    if (interventionNeedsAttach) {
      // A new presentation generation must not reset a same-owner original.
      interventionNeedsAttach = !interventions.reattachOwner(frame, interventionGeneration);
    } else interventions.observe(frame, interventionGeneration);
    syncInterventions();
  }

  function updateInterventionFields() {
    const kind = interventionField("kind").value;
    for (const fields of interventionPanel.querySelectorAll("[data-native-intervention-kinds]")) {
      fields.hidden = !fields.dataset.nativeInterventionKinds.split(" ").includes(kind);
      fields.disabled = fields.hidden;
      for (const input of fields.querySelectorAll("input, select")) input.disabled = fields.hidden;
    }
    interventionField("form-error").textContent = "";
    cancelRegionPick("Canvas placement cancelled because the intervention kind changed.");
    renderInterventionView();
  }

  function interventionNumber(name) {
    const raw = interventionField(name).value.trim();
    if (!raw || !DECIMAL.test(raw)) throw new Error("Enter a decimal " + name.replaceAll("-", " ") + ".");
    const value = Number(raw), scalar = Math.fround(value);
    // Native durations are u32; ecological amounts are f32. The shared action
    // validator supplies semantic bounds after rejecting malformed or lost scalars.
    if (!Number.isFinite(value) || !Number.isFinite(scalar) || (value !== 0 && scalar === 0)
        || (value === 0 && /[1-9]/.test(raw.split(/[eE]/)[0]))) {
      throw new Error("The " + name.replaceAll("-", " ") + " must remain finite and representable by the native owner.");
    }
    return value;
  }

  function interventionAction() {
    const kind = interventionField("kind").value;
    let action;
    if (kind === "set_closed_world") {
      const policy = interventionField("closed").value;
      if (!["true", "false"].includes(policy)) throw new Error("Choose an open or closed population injection policy.");
      action = { kind, closed: policy === "true" };
    } else {
      action = { kind, region: interventionRegion() };
      if (["drought", "embargo"].includes(kind)) action.ticks = interventionNumber("ticks");
      if (kind === "drought") action.growth_scale = interventionNumber("growth-scale");
      if (kind === "bloom") action.amount = interventionNumber("amount");
      if (kind === "meteor") Object.assign(action, { lethality: interventionNumber("lethality"), scorch: interventionNumber("scorch") });
    }
    return validateInterventionAction(action);
  }

  function renderBatch() {
    // Hidden or replaced sources also abort read-only requests. The canonical
    // controller separately interrupts continuation when mutation authority is lost.
    if (batch.pending && (!isBatchVisible() || !canRead() || !batch.connected)) {
      batch.pause("Batch request paused because its native source or panel is unavailable. Reconnect to the original owner and inspect its retained outcome before resuming.");
    }
    batch.syncAuthority();
    const shown = isBatchVisible(), pending = Boolean(batch.pending);
    const live = shown && canMutate();
    const readable = shown && canRead() && batch.connected && Boolean(batch.batchId) && !pending;
    batchElement("count").disabled = !shown || !batch.canStart;
    batchElement("run").disabled = !live || !batch.canStart;
    batchElement("resume").disabled = !live || !batch.canResume;
    batchElement("pause").disabled = !shown || !batch.pending?.continuation || batch.pending.abort.signal.aborted;
    batchElement("refresh").disabled = !readable;
    batchElement("first").disabled = !readable || !batch.page?.offset;
    batchElement("latest").disabled = !readable || !batch.page?.attempted_count;
    batchElement("next").disabled = !readable || batch.page?.next_offset == null;
    const id = batchElement("id");
    id.disabled = !shown || pending;
    if (id.dataset.boundId !== (batch.batchId ?? "")) {
      id.value = batch.batchId ?? "";
      id.dataset.boundId = batch.batchId ?? "";
    }
    batchElement("open").disabled = !shown || !canRead() || pending || !id.value.trim();
    batchElement("reference-refresh").disabled = !shown || !batch.canRefreshReference;
    batchElement("reference-clear").disabled = !shown || !batch.canClearReference;
    batchElement("reconnect").disabled = !shown || pending || !batch.source;

    const conflict = batch.conflictingSavedReference;
    const conflictText = conflict
      ? "Saved conflict: " + conflict.source.url + "; owner " + conflict.source.sessionId
        + "; original request " + (conflict.creation?.idempotency_key ?? "not retained")
        + "; requested steps " + (conflict.creation?.count ?? "not retained")
        + "; batch ID " + (conflict.batchId ?? "not retained")
        + ". Forget first removes this saved conflict and keeps the current reference. Server work remains unchanged."
      : "";
    const status = batchElement("status");
    status.textContent = [batch.notice, batch.recoveryWarning, conflictText].filter(Boolean).join(" ");
    status.dataset.state = batch.missing ? "missing" : batch.page?.phase ?? (batch.source ? "unconfirmed" : "idle");
    status.dataset.batchId = batch.batchId ?? "";
    status.dataset.sessionId = batch.source?.sessionId ?? "";
    status.dataset.pending = String(pending);
    const page = batch.page, progress = batchElement("progress");
    progress.dataset.requestedCount = String(page?.requested_count ?? batch.creation?.count ?? "");
    progress.dataset.appliedCount = String(page?.applied_count ?? "");
    progress.dataset.attemptedCount = String(page?.attempted_count ?? "");
    progress.dataset.settledCount = String(page?.settled_count ?? "");
    progress.textContent = page
      ? "Batch " + batch.batchId + "; owner " + batch.source.sessionId + ". "
        + page.applied_count + "/" + page.requested_count + " steps applied; "
        + page.attempted_count + " attempted; " + page.admitted_count + " admitted; "
        + page.settled_count + " settled. State: " + page.phase
        + (page.advancing ? " (advance in progress)" : "") + "."
        + (page.blocking_index == null ? "" : " Waiting at step " + (page.blocking_index + 1) + ".")
      : batch.creation ? "Requested " + batch.creation.count + " steps; owner " + batch.source.sessionId
        + ". The original creation request is retained unchanged until its outcome is known."
        : batch.batchId ? "Retained batch " + batch.batchId + "; owner " + batch.source.sessionId
          + ". No current receipt page has been read." : "";
    const receipts = batchElement("receipts");
    receipts.replaceChildren();
    for (const entry of page?.entries ?? []) {
      const item = document.createElement("li"), error = entry.observation_error;
      item.dataset.index = String(entry.index);
      item.dataset.commandId = entry.command_id;
      item.textContent = "Step " + (entry.index + 1) + ": " + (entry.receipt
        ? describeRemoteCommandReceipt(entry.receipt)
        : "submission " + entry.submission_state + "; command " + entry.command_id + "; no authoritative receipt available.")
        + (error ? " Receipt observation (" + error.code + "): " + error.message
          + (error.diagnostic_truncated ? " [diagnostic truncated]" : "") + "." : "");
      receipts.append(item);
    }
  }

  function renderHistory() {
    const view = remoteCommandHistoryView(historyClient(), selectedRequestId);
    selectedRequestId = view.selectedRequestId;
    const options = view.entries.length ? view.entries.map((entry) => ({ value: entry.requestId,
      text: entry.command + " · " + (entry.receipt
        ? entry.receipt.application_state + " / " + entry.receipt.journal_state : "outcome unconfirmed")
        + (entry.settled ? "" : " (unresolved)") + " · " + entry.requestId,
    })) : [{ value: "", text: "No retained native commands" }];
    const current = [...history.children];
    if (current.length !== options.length || options.some((option, index) =>
      current[index].value !== option.value || current[index].textContent !== option.text)) {
      history.replaceChildren(...options.map((item) => {
        const option = document.createElement("option");
        option.value = item.value;
        option.textContent = item.text;
        return option;
      }));
    }
    history.value = view.selectedRequestId ?? "";
    history.disabled = !isVisible() || view.entries.length === 0;
    byId("recover").disabled = !canRead() || !view.canRecover;
    byId("refresh").disabled = !canRead() || !view.canRefresh;
    const summary = byId("history-summary");
    summary.dataset.retainedCount = String(view.entries.length);
    summary.dataset.unresolvedCount = String(view.unresolvedCount);
    summary.textContent = view.entries.length
      ? view.entries.length + "/" + REMOTE_CONTROL_RECOVERY_LIMITS.entries + " retained commands; "
        + view.unresolvedCount + " unresolved. Select a command to inspect its observed outcome."
      : "No native commands retained in this page. Reconnect saved references below to inspect an earlier outcome.";
    if (view.lookupPending) summary.textContent += " An outcome lookup is pending. Wait for its reply or reconnect before another lookup.";
    else if (view.selected && !view.canRecover) summary.textContent += " Reconnect to the original endpoint and owner session to recover this command.";

    const selected = view.selected;
    const receipt = byId("receipt");
    receipt.dataset.requestId = selected?.requestId ?? "";
    receipt.dataset.commandId = selected?.commandId ?? "";
    let description = selected ? selected.receipt
      ? selected.command + " (" + selected.requestId + "), owner " + selected.sessionId + ". "
        + describeRemoteCommandReceipt(selected.receipt)
      : "Attempted " + selected.command + " (" + selected.requestId + "); owner " + selected.sessionId
        + ". Its outcome remains unconfirmed until the host returns a receipt." : "";
    if (selected?.error) {
      const lookup = ["status", "status_by_key"].includes(selected.error.operation);
      description += " Last " + (lookup ? "outcome lookup" : "command response") + " "
        + selected.error.status + ": " + selected.error.message + "."
        + (selected.settled ? " The retained owner receipt remains available."
          : " Missing evidence does not authorize repeating the mutation.");
    }
    if (view.lookupPending && view.lookupTargetRequestId === selected?.requestId) {
      description += " Recovering this command through a read-only lookup; the mutation will not be resent.";
    }
    receipt.textContent = description;
    byId("notice").textContent = notice && (notice.requestId === null || notice.requestId === view.selectedRequestId)
      ? notice.message : "";
    return view;
  }

  function renderRecovery() {
    const state = recovery.state;
    const client = historyClient();
    const entries = client?.controlRequests() ?? [];
    const unresolved = entries.filter((entry) => !entry.settled).length;
    const status = byId("recovery-status");
    status.dataset.state = state.status;
    status.dataset.count = String(state.count);
    status.dataset.endpoint = state.endpoint ?? "";
    status.textContent = state.count > 0
      ? (state.status === "saved" ? "Saved in this tab: " : "Last observed saved reference: ")
        + state.count + " unresolved command(s) for " + state.endpoint
        + ". Reconnect explicitly, select a command, and recover its outcome. Reloading never repeats a command."
      : "Original Pause, Run, Step and Speed lookup references are saved in this tab before sending. Closing the tab or clearing browser storage may remove them.";
    if (state.warning) status.textContent += " " + state.warning;
    if (unresolved && state.status !== "saved") status.textContent += " " + unresolved + " unresolved reference(s) remain in this page.";
    byId("recovery-connect").disabled = !isVisible() || !(state.count > 0 || entries.length > 0);
    byId("recovery-refresh").disabled = !isVisible();
    byId("recovery-save").hidden = !state.warning;
    byId("recovery-save").disabled = !isVisible() || entries.length === 0;
    byId("recovery-clear").disabled = !isVisible() || (entries.length === 0 && state.status === "empty");
  }

  function render() {
    for (const name of ["pause", "run", "step", "speed", "speed-apply"]) byId(name).disabled = !canMutate();
    const client = historyClient(), observed = client?.ownerStatus;
    const current = canRead() && client === getClient() && client.ownerStatusEnabled && client.ownerStatusAvailable
      && observed?.identity.sessionId === client.tracker.sessionId;
    byId("playback").textContent = observed
      ? (current ? "Observed native owner: " : "Last observed native owner: ")
        + (observed.playback.paused ? "paused" : "running") + ", speed " + observed.playback.speedMultiplier
        + "×, tick " + observed.identity.tick + ", session " + observed.identity.sessionId + "."
        + (current ? "" : " Current owner authority is unavailable.")
      : "Connect to the native host and wait for current owner health before controlling it.";
    renderHistory();
    renderRecovery();
    renderBatch();
    syncInterventions();
  }

  function assertEndpoint(url) {
    const prior = historyClient(), state = recovery.state;
    if ((prior?.controlRequests().some((entry) => !entry.settled) && prior.url !== url)
        || (state.count > 0 && state.endpoint !== url)) {
      throw new Error("Unresolved native commands belong to another endpoint. Reconnect to their original host or explicitly forget their references before switching hosts.");
    }
  }

  function send(command, options = {}) {
    if (canMutate()) sendToOwner(getClient(), command, options);
  }

  function sendToOwner(owner, command, options = {}) {
    if (owner !== getClient() || !owner.ownerAllowsMutation) return null;
    let attempt;
    try {
      notice = null;
      selectedRequestId = owner.sendControl(command, options);
      attempt = { requestId: selectedRequestId };
    } catch (error) {
      if (error.requestId) selectedRequestId = error.requestId;
      notice = { requestId: error.requestId ?? null, message: error.requestId
        ? "Command delivery is unconfirmed: " + errorText(error) + ". Reconnect and recover its outcome; the mutation will not be resent."
        : "Command was not sent: " + errorText(error) };
      attempt = notice;
    }
    render();
    return attempt;
  }

  for (const [name, command] of [["pause", "pause"], ["run", "resume"], ["step", "step"]]) {
    byId(name).addEventListener("click", () => { if (!byId(name).disabled) send(command); });
  }
  byId("speed-form").addEventListener("submit", (event) => {
    event.preventDefault();
    if (!canMutate() || byId("speed-apply").disabled) return;
    try {
      const raw = byId("speed").value.trim();
      if (!raw || !DECIMAL.test(raw)) throw new Error("Enter a decimal speed from 0 through 32.");
      const value = Number(raw), scientific = Math.fround(value);
      // WsControlRequest.speed is f32; ControlCommand::SetSpeed is bounded to
      // 0..32 when mapped to HostCommand. Do not silently turn a tiny rate into zero.
      if (!Number.isFinite(value) || value < 0 || value > 32 || !Number.isFinite(scientific)
          || (value > 0 && scientific === 0) || (value === 0 && /[1-9]/.test(raw.split(/[eE]/)[0]))) {
        throw new Error("Speed must be between 0 and 32 and remain representable by the native owner.");
      }
      send("speed", { speed: value });
    } catch (error) {
      notice = { requestId: null, message: "Speed was not sent: " + errorText(error) };
      render();
    }
  });
  history.addEventListener("change", () => {
    if (history.disabled || !isVisible()) return;
    selectedRequestId = history.value || null;
    notice = null;
    render();
  });
  for (const [name, refresh] of [["recover", false], ["refresh", true]]) {
    byId(name).addEventListener("click", () => {
      if (byId(name).disabled || !canRead()) return;
      const view = remoteCommandHistoryView(getClient(), selectedRequestId);
      if (!view.canRecover || (refresh && !view.canRefresh)) return;
      try {
        notice = null;
        if (refresh) getClient().sendControl("status", { commandId: view.selected.commandId });
        else getClient().retryControl(view.selectedRequestId);
      } catch (error) {
        notice = { requestId: view.selectedRequestId, message: "Outcome recovery failed: " + errorText(error) };
      }
      render();
    });
  }
  byId("recovery-connect").addEventListener("click", () => {
    if (byId("recovery-connect").disabled || !isVisible()) return;
    const prior = historyClient();
    const url = prior?.controlRequests().some((entry) => !entry.settled) ? prior.url
      : recovery.state.endpoint ?? prior?.url;
    if (url) connectTo(url);
  });
  byId("recovery-refresh").addEventListener("click", () => {
    if (!isVisible()) return;
    recovery.read();
    render();
  });
  byId("recovery-save").addEventListener("click", () => {
    if (byId("recovery-save").disabled || !isVisible()) return;
    recovery.read();
    const client = historyClient();
    if (client) recovery.save(client);
    render();
  });
  byId("recovery-clear").addEventListener("click", () => {
    if (byId("recovery-clear").disabled || !isVisible()) return;
    if (!window.confirm("Forget the retained native command references and disconnect? This does not cancel, undo, or repeat any server command. Unconfirmed outcomes may become unavailable in this tab.")) return;
    if (recovery.clear().status !== "empty") { render(); return; }
    disconnect("Native command references forgotten. No server command was cancelled or repeated. Connect explicitly to continue.");
    retainedClient = null;
    selectedRequestId = null;
    notice = null;
    render();
  });
  async function performBatch(operation) {
    try { await operation(); }
    catch (error) { batch.notice = errorText(error); }
    renderBatch();
  }
  for (const [name, operation] of [
    ["run", () => {
      const raw = batchElement("count").value.trim();
      if (!/^[0-9]+$/.test(raw)) throw new Error("Choose a whole number of native steps from 1 through " + STEP_BATCH_LIMITS.count + ".");
      return batch.start(Number(raw));
    }],
    ["resume", () => batch.resume()],
    ["pause", () => batch.pause()],
    ["open", () => batch.open(batchElement("id").value.trim())],
    ["refresh", () => batch.refresh()],
    ["first", () => batch.refresh(0)],
    ["latest", () => batch.refresh(Math.max(0, batch.page.attempted_count - 1))],
    ["next", () => batch.refresh(batch.page.next_offset)],
    ["reference-refresh", () => batch.refreshReference()],
    ["reference-clear", () => {
      if (window.confirm("Forget the selected batch reference? This does not cancel, undo, or repeat server work. Copy its batch ID before forgetting; an unconfirmed creation may become unavailable in this tab.")) {
        batch.clearReference();
      }
    }],
    ["reconnect", () => connectTo(batch.source.url)],
  ]) {
    const button = batchElement(name);
    button.addEventListener("click", () => {
      if (!button.disabled && isBatchVisible()) void performBatch(operation);
    });
  }
  batchElement("id").addEventListener("input", renderBatch);
  batchPanel.addEventListener("toggle", renderBatch);
  interventionField("kind").addEventListener("change", updateInterventionFields);
  for (const name of ["shape", "x", "y", "radius", "w", "h"]) {
    interventionField("region-" + name).addEventListener(name === "shape" ? "change" : "input", () => {
      regionNotice = "";
      cancelRegionPick("Canvas placement cancelled because the region draft changed.");
      interventionField("form-error").textContent = "";
      renderInterventionView();
    });
  }
  interventionField("region-place").addEventListener("click", () => {
    if (interventionField("region-place").disabled || !canEditRegion()) return;
    if (regionPick) cancelRegionPick("Canvas placement cancelled. The numeric region draft is unchanged.");
    else {
      regionNotice = "";
      regionPick = { boundary: renderedInterventionBoundary, signature: regionDraft().signature };
    }
    renderInterventionView();
  });
  interventionField("world").addEventListener("click", (event) => {
    if (!regionPick || event.target !== interventionCanvas) return;
    const pick = regionPick, canvas = interventionCanvas, frame = renderedInterventionFrame;
    if (!canEditRegion() || !frame || pick.boundary !== renderedInterventionBoundary
        || pick.boundary !== interventionBoundary(interventions.frame) || pick.signature !== regionDraft().signature) {
      cancelRegionPick("Canvas placement cancelled because its paused publication or region draft changed.");
      renderInterventionView();
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left, y = event.clientY - rect.top;
    if (![x, y, rect.width, rect.height].every(Number.isFinite) || rect.width <= 0 || rect.height <= 0
        || x < 0 || y < 0 || x > rect.width || y > rect.height) {
      cancelRegionPick("Canvas placement cancelled because the pointer was outside the displayed world.");
      renderInterventionView();
      return;
    }
    // The fit canvas has no pan or zoom. Map CSS pixels through the actual
    // painted dimensions; page styling cannot change the selected world point.
    const canvasX = x * canvas.width / rect.width, canvasY = y * canvas.height / rect.height;
    const worldX = canvasX * frame.snapshot.world.width / canvas.width;
    const worldY = canvasY * frame.snapshot.world.height / canvas.height;
    interventionField("region-x").value = String(worldX);
    interventionField("region-y").value = String(worldY);
    regionPick = null;
    regionNotice = "Draft " + (interventionField("region-shape").value === "disc" ? "center" : "origin")
      + " placed at (" + worldX + ", " + worldY + ") from displayed tick " + frame.identity.tick
      + ". Nothing was submitted.";
    interventionField("form-error").textContent = "";
    renderInterventionView();
  });
  interventionField("form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (interventionField("stage").disabled || !canStageInterventions()) return;
    cancelRegionPick("Canvas placement ended because the draft was submitted.");
    interventionField("form-error").textContent = "";
    try { await interventions.stage(interventionAction()); }
    catch (error) { interventionField("form-error").textContent = "Action was not submitted: " + errorText(error); }
    finally { renderInterventionView(); }
  });
  for (const [name, operation] of [
    ["retry", () => interventions.retry()],
    ["status-refresh", () => interventions.refreshReceipt()],
    ["history-refresh", () => interventions.refreshHistory(true)],
    ["history-first", () => interventions.historyPageAfter("0")],
    ["history-next", () => interventions.historyPageAfter(interventions.historyPage.nextAfterSeq)],
  ]) {
    const button = interventionField(name);
    button.addEventListener("click", () => {
      if (!button.disabled && canReadInterventions()) void operation();
    });
  }
  for (const command of ["pause", "step", "resume"]) {
    interventionField(command).addEventListener("click", () => {
      if (!interventionField(command).disabled && canReadInterventions()) send(command);
    });
  }
  interventionField("reconnect").addEventListener("click", () => {
    if (!interventionField("reconnect").disabled && isInterventionVisible()) connectTo(interventionEndpoint);
  });
  interventionField("forget").addEventListener("click", () => {
    if (interventionField("forget").disabled || !isInterventionVisible()) return;
    if (!window.confirm("Forget this native intervention's original request? It may already be queued or applied. Forgetting does not cancel or undo native work, and its outcome may become unavailable in this page.")) return;
    resetRegionDraft();
    interventions.setEnabled(false);
    interventions.reset();
    interventionEndpoint = null;
    interventionConflict = null;
    interventionNeedsAttach = true;
    if (interventionFrame && getClient()?.state === "connected") observeIntervention(interventionFrame);
    else syncInterventions();
  });
  interventionPanel.addEventListener("toggle", syncInterventions);
  panel.addEventListener("toggle", render);
  document.addEventListener("visibilitychange", render);
  updateInterventionFields();
  render();

  return {
    assertEndpoint,
    sendToOwner,
    pause() {
      resetRegionDraft(null, "Region draft cleared because the native connection changed.");
      clearInterventionCanvas();
      batch.pause("Native connection changed. Reconnect to the original owner and inspect the retained batch outcome before resuming.");
      interventions.setEnabled(false);
      interventions.setMutationAllowed(false);
      interventionFrame = null;
      interventionNeedsAttach = true;
    },
    prepare(next) {
      assertEndpoint(next.url);
      const prior = historyClient(), state = recovery.state;
      if (prior?.url === next.url && prior.controlRequests().length) next.inheritControlHistory(prior);
      else if (state.count > 0) next.restoreControlRecovery(state.raw);
      retainedClient = next;
      recovery.save(next);
      notice = null;
      interventionGeneration += 1;
      resetRegionDraft(null, "Region draft cleared for the new native connection.");
      interventionNeedsAttach = true;
    },
    observe(frame) {
      // Native telemetry has no epoch. Only the canonical full canvas payload
      // can supply the source guard for an ecological intervention.
      if (frame.kind === "canvas") observeIntervention({ identity: frame.identity,
        playback: frame.playback, snapshot: frame.payload, environment: frame.environment });
    },
    changed(next) {
      if (next !== retainedClient) return;
      // The canonical client invokes this synchronously before WebSocket.send.
      recovery.save(next);
      render();
    },
    receipt(next, reply) {
      if (next !== retainedClient) return;
      const view = remoteCommandHistoryView(next, selectedRequestId);
      const target = reply.request_id === view.lookupRequestId ? view.lookupTargetRequestId : reply.request_id;
      if (notice?.requestId === target) notice = null;
      render();
    },
    enable(value, ready) {
      visible = Boolean(value);
      available = Boolean(ready);
      render();
    },
    render,
  };
}
