import { remoteCommandHistoryView, describeRemoteCommandReceipt,
  REMOTE_CONTROL_RECOVERY_LIMITS, RemoteStepBatchController, STEP_BATCH_LIMITS } from "./remote.js";
import { RemoteCommandRecoveryStore } from "./continuation-store.js";

const errorText = (error) => String(error?.message || error || "Unknown native command failure").slice(0, 1024);
const DECIMAL = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

/** Native commands retain their original identities and never control a browser owner. */
export function nativeControls({ getClient, connectTo, disconnect }) {
  const byId = (name) => document.getElementById("native-owner-" + name);
  const panel = byId("controls");
  const history = byId("command-history");
  const batchElement = (name) => document.getElementById("native-batch-" + name);
  const batchPanel = batchElement("controls");
  const recovery = new RemoteCommandRecoveryStore(() => window.sessionStorage);
  let visible = false;
  let available = false;
  let retainedClient = null;
  let selectedRequestId = null;
  let notice = null;

  recovery.read();
  const batch = new RemoteStepBatchController({
    getClient,
    canAdvance: () => isBatchVisible() && canMutate(),
    onChange: renderBatch,
    tabStorage: () => window.sessionStorage,
  });

  function isVisible() { return visible && panel.open && !document.hidden; }
  function isBatchVisible() { return isVisible() && batchPanel.open; }
  function historyClient() { return getClient() ?? retainedClient; }
  function canRead() { return isVisible() && available && getClient()?.state === "connected"; }
  function canMutate() { return canRead() && getClient().ownerAllowsMutation; }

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
  }

  function assertEndpoint(url) {
    const prior = historyClient(), state = recovery.state;
    if ((prior?.controlRequests().some((entry) => !entry.settled) && prior.url !== url)
        || (state.count > 0 && state.endpoint !== url)) {
      throw new Error("Unresolved native commands belong to another endpoint. Reconnect to their original host or explicitly forget their references before switching hosts.");
    }
  }

  function send(command, options = {}) {
    if (!canMutate()) return;
    try {
      notice = null;
      selectedRequestId = getClient().sendControl(command, options);
    } catch (error) {
      if (error.requestId) selectedRequestId = error.requestId;
      notice = { requestId: error.requestId ?? null, message: error.requestId
        ? "Command delivery is unconfirmed: " + errorText(error) + ". Reconnect and recover its outcome; the mutation will not be resent."
        : "Command was not sent: " + errorText(error) };
    }
    render();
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
  panel.addEventListener("toggle", render);
  document.addEventListener("visibilitychange", render);
  render();

  return {
    assertEndpoint,
    pause() {
      batch.pause("Native connection changed. Reconnect to the original owner and inspect the retained batch outcome before resuming.");
    },
    prepare(next) {
      assertEndpoint(next.url);
      const prior = historyClient(), state = recovery.state;
      if (prior?.url === next.url && prior.controlRequests().length) next.inheritControlHistory(prior);
      else if (state.count > 0) next.restoreControlRecovery(state.raw);
      retainedClient = next;
      recovery.save(next);
      notice = null;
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
