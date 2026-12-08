import { BrowserContinuationStore, BrowserRecoveryController } from "./continuation-store.js";

const SCHEMA = "scriptbots.browser-continuation.v1";
const RECOVERY_SCHEMA = "scriptbots.browser-recovery.v1";
const RECOVERY_INTERVAL_MS = 30_000;
const CAPTURE_TIMEOUT_MS = 15_000;
const SOURCE_FIELDS = ["sessionId", "scientificRevision", "controlRevision", "configRevision", "tick"];
const count = new Intl.NumberFormat();
const message = (error) => error?.message || String(error);
const tickLabel = (tick) => count.format(BigInt(tick));
const sourceOf = (identity) => Object.fromEntries(SOURCE_FIELDS.map((field) => [field, identity[field]]));
const sameSource = (left, right) => SOURCE_FIELDS.every((field) => left?.[field] === right?.[field]);
const retainedRecord = (record) => record ? Object.freeze({ ...record,
  ...(record.source ? { source: Object.freeze({ ...record.source }) } : {}) }) : null;

/** Public manual continuation and opt-in recovery share one canonical store.
 * The store owns acknowledgement, bounds, deadlines and cross-tab replacement. */
export function browserContinuation({ request, runAction, getContext, onBusyChange = () => {} }) {
  const byId = (name) => document.getElementById("browser-continuation-" + name);
  const save = byId("save"), refresh = byId("refresh"), restore = byId("restore");
  const status = byId("status"), detail = byId("detail");
  const recoveryById = (name) => document.getElementById("browser-recovery-" + name);
  const recoveryEnabled = recoveryById("enabled"), recoveryRefresh = recoveryById("refresh");
  const recoveryRestore = recoveryById("restore"), recoveryRetry = recoveryById("retry");
  const recoveryStatus = recoveryById("status"), recoveryDetail = recoveryById("detail");
  let store;
  let observed = null;
  let pending = null;
  let state = "idle";
  let notice = "No browser continuation has been read in this tab.";
  let recovery;
  let recoveryOwner = null;
  let recoveryObserved = null;
  let recoveryNotice = "Read the recovery slot to discover a saved owner. Recovery is never restored automatically.";
  let recoveryActionError = null;
  let recoveryCancelled = false;
  let capturedRecovery = null;
  let recoveryTimer = null;
  let recoveryTimerDue = null;
  let nextCaptureAt = 0;
  let lastBusy = false;
  let initialized = false;

  function localOwner(context) {
    return Boolean(context.enabled && !context.native && context.frame?.world?.id !== undefined
      && context.frame?.identity?.sessionId);
  }

  function available(context) {
    return localOwner(context) && context.visible && !context.readOnly;
  }

  function sameOwner(context, attempt) {
    return context.frame?.world?.id === attempt.worldId
      && context.frame?.identity?.sessionId === attempt.sessionId;
  }

  function isBusy() { return Boolean(pending || recovery?.pending); }

  function notifyBusy() {
    const value = isBusy();
    if (!initialized || value === lastBusy) return;
    lastBusy = value;
    onBusyChange(value);
  }

  function recoveryAvailable(context) {
    return localOwner(context) && (context.documentVisible ?? context.visible)
      && !context.readOnly && !context.busy && !pending;
  }

  function needsObservation() {
    return Boolean(recovery?.error && (["conflict", "unobserved"].includes(recovery.error.code)
      || recovery.error.recoveryObservationRequired));
  }

  function describe(record) {
    return "tick " + tickLabel(record.tick) + " · " + record.savedAt + " · " + count.format(record.blob.size)
      + " bytes" + (record.source ? " · owner " + record.source.sessionId
        : " · source identity unavailable; only the saved tick can be checked");
  }

  function renderRecovery(context) {
    const enabling = pending?.operation === "recoveryEnable" && !pending.cancelled;
    const blocked = !available(context) || context.busy || isBusy();
    recoveryEnabled.checked = Boolean(recovery?.enabled || enabling);
    // Turning recovery off remains possible during its own capture/write or
    // initial observation. Other manual actions wait for actual retirement.
    recoveryEnabled.disabled = !available(context) || ((context.busy || pending) && !enabling)
      || (!recoveryEnabled.checked && Boolean(recovery?.pending));
    recoveryRefresh.disabled = blocked;
    recoveryRestore.disabled = blocked || !recoveryObserved;
    recoveryRetry.disabled = blocked || !recovery?.enabled || !recovery?.error;
    recoveryRetry.textContent = needsObservation() ? "Use this world for recovery" : "Retry recovery";

    let phase = "off";
    let text = "Automatic recovery is off for this world.";
    if (pending?.recovery && !pending.cancelled) {
      phase = pending.operation === "recoveryRestore" ? "restoring"
        : pending.operation === "recoveryEnable" ? "enabling" : "loading";
      text = phase === "restoring" ? "Opening the observed recovery, paused…"
        : phase === "enabling" ? "Observing the recovery slot before enabling replacement…" : "Reading the recovery slot…";
    } else if (recovery?.pending) {
      phase = "saving";
      text = recovery.enabled ? "Saving a recovery checkpoint…"
        : "Recovery is off; the previous operation is still settling. A completed transaction may have saved its owner.";
    } else if (recovery?.error) {
      phase = "error";
      text = "Recovery stopped: " + message(recovery.error)
        + (needsObservation()
          ? " Read the saved recovery to inspect it, restore it, or explicitly choose Use this world for recovery."
          : " Use Retry recovery after resolving the error.");
      if (recoveryActionError) text += " The requested recovery action also failed: " + message(recoveryActionError);
    } else if (recoveryActionError) {
      phase = "error";
      text = "The recovery action failed: " + message(recoveryActionError)
        + (recovery?.enabled ? " Automatic recovery remains enabled; retry the requested action explicitly."
          : " Automatic recovery is off; retry the requested action explicitly.");
    } else if (recoveryCancelled) {
      phase = "cancelled";
      text = "The recovery operation was cancelled.";
    } else if (recovery?.enabled) {
      phase = recovery.available ? "enabled" : "suspended";
      text = recovery.available ? "Recovery is on: changed owner state is saved at most once every 30 seconds."
        : "Recovery is on; new captures are suspended while hidden, viewing local history, or another Lab action is active.";
    }
    recoveryStatus.dataset.state = phase;
    recoveryStatus.textContent = text + (recoveryNotice ? " " + recoveryNotice : "");
    recoveryDetail.dataset.tick = recoveryObserved?.tick ?? "";
    recoveryDetail.dataset.sessionId = recoveryObserved?.source?.sessionId ?? "";
    recoveryDetail.textContent = recoveryObserved ? "Last observed recovery: " + describe(recoveryObserved)
      + ". Restore replaces the local world, starts paused, and turns automatic recovery off."
      : "No recovery checkpoint has been observed in this tab. The recovery slot is separate from your manual browser save.";
  }

  function render() {
    const context = getContext();
    const blocked = !available(context) || context.busy || isBusy();
    save.disabled = blocked || !context.frame?.playback?.paused;
    refresh.disabled = blocked;
    restore.disabled = blocked || !observed;
    status.dataset.state = state;
    status.textContent = notice;
    detail.dataset.tick = observed?.tick ?? "";
    detail.dataset.sessionId = observed?.source?.sessionId ?? "";
    detail.textContent = observed
      ? "Last observed save: " + describe(observed)
        + ". Restore opens this observed continuation paused and replaces the local world."
      : "Read the manual browser slot to discover a saved continuation. Save in browser replaces that slot with the paused local owner.";
    renderRecovery(context);
  }

  function cancel(attempt, explanation) {
    if (attempt.cancelled) return;
    attempt.cancelled = true;
    attempt.abort.abort();
    const text = explanation ?? (attempt.admitted
      ? "Restore was already requested when the view or owner changed. It may still complete; inspect the local world before continuing."
      : attempt.operation === "save"
        ? "The view or owner changed during the save. A transaction that already completed may have saved the earlier owner; read the slot again to confirm."
        : "The view or owner changed before this browser continuation operation completed. Read the slot again when the local Lab is visible.");
    if (attempt.recovery) {
      recoveryCancelled = true;
      recoveryActionError = null;
      recoveryNotice = text;
    } else {
      state = "cancelled";
      notice = text;
    }
  }

  function current(attempt) {
    const context = getContext();
    return pending === attempt && !attempt.cancelled && available(context)
      && sameOwner(context, attempt);
  }

  function requireCurrent(attempt) {
    if (current(attempt)) return;
    cancel(attempt);
    throw new Error("The browser continuation operation no longer belongs to the active local owner.");
  }

  async function storage(attempt) {
    requireCurrent(attempt);
    if (!store) {
      const reply = await request("checkpointLimit", { scientific: false }, [], attempt.worldId,
        { signal: attempt.abort.signal, timeoutMs: CAPTURE_TIMEOUT_MS });
      requireCurrent(attempt);
      if (reply.worldId !== attempt.worldId) throw new Error("The continuation limit belongs to a previous world.");
      store = new BrowserContinuationStore(reply.value);
      recovery = new BrowserRecoveryController(store, {
        intervalMs: RECOVERY_INTERVAL_MS,
        onChange: () => { render(); scheduleRecovery(); notifyBusy(); },
        onSaved(saved) {
          if (!capturedRecovery || capturedRecovery.owner !== recoveryOwner
            || !sameSource(saved.source, capturedRecovery.source)) return;
          recoveryObserved = retainedRecord({ schema: RECOVERY_SCHEMA, tick: saved.tick,
            savedAt: saved.savedAt, source: saved.source, blob: capturedRecovery.blob });
          recoveryActionError = null;
          recoveryCancelled = false;
          recoveryNotice = "Recovery transaction completed at tick " + tickLabel(saved.tick) + ".";
        },
      });
      sync();
    }
    return store;
  }

  function remember(record) {
    observed = retainedRecord(record);
  }

  function clearRecoveryTimer() {
    if (recoveryTimer !== null) clearTimeout(recoveryTimer);
    recoveryTimer = null;
    recoveryTimerDue = null;
  }

  function scheduleRecovery() {
    if (!recovery?.enabled || !recovery.available || recovery.pending || recovery.error
      || !recoveryAvailable(getContext())) {
      clearRecoveryTimer();
      return;
    }
    // Frames only keep this deadline current. They never initiate capture, and
    // a running operation owns its one slot until capture and storage settle.
    if (recoveryTimer !== null && recoveryTimerDue === nextCaptureAt) return;
    clearRecoveryTimer();
    recoveryTimerDue = nextCaptureAt;
    recoveryTimer = setTimeout(() => {
      recoveryTimer = null;
      recoveryTimerDue = null;
      void captureRecovery();
    }, Math.max(0, nextCaptureAt - performance.now()));
  }

  async function captureRecovery() {
    if (!recovery?.enabled || !recovery.available || recovery.pending || recovery.error
      || !recoveryAvailable(getContext())) { sync(); return; }
    let started = false;
    try {
      await recovery.pollCaptured(async ({ signal, previousSource }) => {
        started = true;
        nextCaptureAt = performance.now() + RECOVERY_INTERVAL_MS;
        recoveryActionError = null;
        recoveryCancelled = false;
        const context = getContext();
        const boundary = { worldId: context.frame.world.id, sessionId: context.frame.identity.sessionId };
        const owner = recoveryOwner;
        const reply = await request("recoveryCapture", { previousSource }, [], boundary.worldId,
          { signal, timeoutMs: CAPTURE_TIMEOUT_MS });
        const currentContext = getContext();
        if (signal.aborted || !recoveryAvailable(currentContext) || owner !== recoveryOwner
          || !sameOwner(currentContext, boundary)) {
          sync();
          throw new DOMException("The recovery capture no longer belongs to the visible local owner.", "AbortError");
        }
        const value = reply.value;
        if (reply.worldId !== boundary.worldId || value?.identity?.sessionId !== boundary.sessionId) {
          throw new Error("The recovery checkpoint belongs to a different local owner.");
        }
        const source = sourceOf(value.identity);
        if (value.unchanged === true) {
          if (Object.hasOwn(value, "bytes")) throw new Error("An unchanged recovery reply unexpectedly included checkpoint bytes.");
          return { unchanged: true, source };
        }
        if (Object.hasOwn(value, "unchanged") || (!(value.bytes instanceof ArrayBuffer) && !ArrayBuffer.isView(value.bytes))) {
          throw new Error("The local owner did not return a complete recovery checkpoint.");
        }
        const blob = new Blob([value.bytes], { type: "application/octet-stream" });
        capturedRecovery = { owner, source, blob };
        return { blob, source };
      });
    } finally {
      capturedRecovery = null;
      // A refused canonical poll must not create a zero-delay timer loop.
      if (!started) nextCaptureAt = performance.now() + RECOVERY_INTERVAL_MS;
      sync();
    }
  }

  async function performRecoveryRead(attempt) {
    const ownerStore = await storage(attempt);
    requireCurrent(attempt);
    if (attempt.operation !== "recoveryRetry" || attempt.takeover) {
      const record = await ownerStore.readRecovery({ signal: attempt.abort.signal,
        observe: attempt.operation !== "recoveryRefresh" });
      requireCurrent(attempt);
      recoveryObserved = retainedRecord(record);
      recoveryNotice = record ? "Saved recovery observed at tick " + tickLabel(record.tick) + "."
        : "No recovery checkpoint is stored yet.";
    }
    if (attempt.operation === "recoveryEnable") {
      recovery.setEnabled(true, { replaceObserved: true });
      nextCaptureAt = 0;
      recoveryNotice += " This world is authorized to replace that observed recovery on its next save.";
    } else if (attempt.operation === "recoveryRetry") {
      if (attempt.takeover) recovery.retry({ replaceObserved: true });
      else recovery.retry();
      nextCaptureAt = 0;
      recoveryNotice = attempt.takeover
        ? "This world will replace the explicitly observed recovery; another tab changing it will stop the write."
        : "Retry requested with the original recovery comparison; another tab's save will still stop replacement.";
    }
  }

  async function perform(attempt) {
    try {
      requireCurrent(attempt);
      if (attempt.recovery && attempt.operation !== "recoveryRestore") {
        await performRecoveryRead(attempt);
      } else if (attempt.operation === "refresh") {
        const ownerStore = await storage(attempt);
        requireCurrent(attempt);
        const record = await ownerStore.read({ signal: attempt.abort.signal });
        requireCurrent(attempt);
        remember(record);
        state = record ? "saved" : "empty";
        notice = record ? "Saved continuation available at tick " + tickLabel(record.tick) + ". Restore is an explicit action."
          : "No manual continuation is saved in this browser.";
      } else if (attempt.operation === "save") {
        const ownerStore = await storage(attempt);
        requireCurrent(attempt);
        if (!getContext().frame.playback.paused) throw new Error("Pause the local world before saving its continuation.");
        const reply = await request("save", { scientific: false }, [], attempt.worldId);
        requireCurrent(attempt);
        const value = reply.value;
        if (reply.worldId !== attempt.worldId || value?.identity?.sessionId !== attempt.sessionId
          || value.tick !== value.identity.tick) {
          throw new Error("The saved checkpoint does not match the requested local owner.");
        }
        if (!(value.bytes instanceof ArrayBuffer) && !ArrayBuffer.isView(value.bytes)) {
          throw new Error("The local owner did not return checkpoint bytes.");
        }
        const blob = new Blob([value.bytes], { type: "application/octet-stream" });
        const source = sourceOf(value.identity);
        const saved = await ownerStore.save(blob, source, undefined, { signal: attempt.abort.signal });
        requireCurrent(attempt);
        remember({ schema: SCHEMA, tick: saved.tick, savedAt: saved.savedAt, blob, source });
        state = "saved";
        notice = "Saved the paused owner at tick " + tickLabel(saved.tick) + " in this browser.";
      } else {
        // Restore the exact immutable Blob the user observed, even if another
        // tab replaces the shared slot after this tab reads it.
        recovery?.setEnabled(false);
        nextCaptureAt = 0;
        const record = attempt.record;
        const bytes = await record.blob.arrayBuffer();
        requireCurrent(attempt);
        const storedRecord = { schema: record.schema, tick: record.tick,
          ...(record.source ? { source: { ...record.source } } : {}) };
        attempt.admitted = true;
        const reply = await request("restore", { scientific: false, bytes, storedRecord,
          label: attempt.recovery ? "Browser recovery" : "Browser continuation" }, [bytes], attempt.worldId);
        const context = getContext();
        // The public app publishes the replacement frame before resolving this
        // reply. A posted restore cannot be withdrawn by cancelling an IDB read.
        if (pending !== attempt || attempt.cancelled || !available(context)
          || context.frame.world.id !== reply.worldId
          || (record.source && context.frame.identity.sessionId !== record.source.sessionId)) {
          cancel(attempt);
          return;
        }
        if (reply.value?.tick !== record.tick || !context.frame.playback.paused) {
          throw new Error("The restored continuation did not publish its saved tick paused.");
        }
        if (attempt.recovery) {
          recoveryCancelled = false;
          recoveryNotice = "Restored recovery at tick " + tickLabel(record.tick)
            + ", paused. Enable recovery explicitly for the restored world to keep saving.";
        } else {
          state = "saved";
          notice = "Restored the saved continuation at tick " + tickLabel(record.tick) + ", paused.";
        }
      }
    } catch (error) {
      if (!attempt.cancelled && available(getContext()) && sameOwner(getContext(), attempt)) {
        if (attempt.recovery) {
          recoveryActionError = error;
          recoveryNotice = "";
        } else {
          state = "error";
          notice = "Browser continuation failed: " + message(error);
        }
      } else if (!attempt.cancelled) cancel(attempt);
    } finally {
      if (pending === attempt) pending = null;
      sync();
    }
  }

  function start(operation) {
    const context = getContext();
    if (!available(context) || context.busy || isBusy()
      || (operation === "save" && !context.frame.playback.paused)
      || (operation === "restore" && !observed)
      || (operation === "recoveryRestore" && !recoveryObserved)
      || (operation === "recoveryRetry" && (!recovery?.enabled || !recovery.error))) { render(); return; }
    const recoveryAction = operation.startsWith("recovery");
    const attempt = { operation, worldId: context.frame.world.id, sessionId: context.frame.identity.sessionId,
      abort: new AbortController(), record: recoveryAction ? recoveryObserved : observed,
      recovery: recoveryAction, takeover: operation === "recoveryRetry" && needsObservation(),
      cancelled: false, admitted: false };
    void runAction(async () => {
      pending = attempt;
      if (recoveryAction) {
        recoveryActionError = null;
        recoveryCancelled = false;
        recoveryNotice = "";
      } else {
        state = { refresh: "loading", save: "saving", restore: "restoring" }[operation];
        notice = { refresh: "Reading the saved browser continuation…", save: "Saving the paused owner in this browser…",
          restore: "Opening the observed continuation, paused…" }[operation];
      }
      sync();
      await perform(attempt);
    });
  }

  function sync() {
    const context = getContext();
    if (pending && (!available(context) || (!pending.admitted && !sameOwner(context, pending)))) cancel(pending);
    if (recovery) {
      // Frame objects change on every publication; this identity changes only
      // when the local owner is replaced or detached for a native source.
      const owner = localOwner(context) ? context.frame.world.id + "/" + context.frame.identity.sessionId : null;
      if (owner !== recoveryOwner) {
        recoveryOwner = owner;
        nextCaptureAt = 0;
        recoveryActionError = null;
        if (!pending?.recovery) {
          recoveryCancelled = false;
          recoveryNotice = "Recovery is off for this owner; enable it explicitly to keep saving.";
        }
        recovery.attach(owner);
      }
      recovery.setAvailable(recoveryAvailable(context));
    }
    render();
    scheduleRecovery();
    notifyBusy();
  }

  save.addEventListener("click", () => start("save"));
  refresh.addEventListener("click", () => start("refresh"));
  restore.addEventListener("click", () => start("restore"));
  recoveryRefresh.addEventListener("click", () => start("recoveryRefresh"));
  recoveryRestore.addEventListener("click", () => start("recoveryRestore"));
  recoveryRetry.addEventListener("click", () => start("recoveryRetry"));
  recoveryEnabled.addEventListener("change", () => {
    if (recoveryEnabled.checked) { start("recoveryEnable"); return; }
    const enabling = pending?.operation === "recoveryEnable" && !pending.cancelled;
    const context = getContext();
    if (!available(context) || ((context.busy || pending) && !enabling)) { render(); return; }
    if (enabling) cancel(pending, "Automatic recovery was turned off before enabling finished. No recovery capture will be started.");
    recovery?.setEnabled(false);
    nextCaptureAt = 0;
    recoveryActionError = null;
    if (!enabling) {
      recoveryCancelled = false;
      recoveryNotice = "Recovery is off. Its last confirmed checkpoint remains available; an already completed write may still have saved its owner.";
    }
    sync();
  });
  sync();
  initialized = true;
  return { sync, get pending() { return isBusy(); } };
}
