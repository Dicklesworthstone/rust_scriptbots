import { BrowserContinuationStore } from "./continuation-store.js";

const SCHEMA = "scriptbots.browser-continuation.v1";
const SOURCE_FIELDS = ["sessionId", "scientificRevision", "controlRevision", "configRevision", "tick"];
const count = new Intl.NumberFormat();
const message = (error) => error?.message || String(error);
const tickLabel = (tick) => count.format(BigInt(tick));

/** The public Lab's explicit, full-owner browser slot. The canonical store owns
 * transaction acknowledgement, bounds, deadlines and cancellation. */
export function browserContinuation({ request, runAction, getContext }) {
  const byId = (name) => document.getElementById("browser-continuation-" + name);
  const save = byId("save"), refresh = byId("refresh"), restore = byId("restore");
  const status = byId("status"), detail = byId("detail");
  let store;
  let observed = null;
  let pending = null;
  let state = "idle";
  let notice = "No browser continuation has been read in this tab.";

  function available(context) {
    return Boolean(context.enabled && context.visible && !context.native
      && context.frame?.world?.id !== undefined && context.frame?.identity?.sessionId);
  }

  function sameOwner(context, attempt) {
    return context.frame?.world?.id === attempt.worldId
      && context.frame?.identity?.sessionId === attempt.sessionId;
  }

  function render() {
    const context = getContext();
    const blocked = !available(context) || context.busy || Boolean(pending);
    save.disabled = blocked || !context.frame?.playback?.paused;
    refresh.disabled = blocked;
    restore.disabled = blocked || !observed;
    status.dataset.state = state;
    status.textContent = notice;
    detail.dataset.tick = observed?.tick ?? "";
    detail.dataset.sessionId = observed?.source?.sessionId ?? "";
    detail.textContent = observed
      ? "Last observed save: tick " + tickLabel(observed.tick) + " · " + observed.savedAt
        + " · " + count.format(observed.blob.size) + " bytes"
        + (observed.source ? " · owner " + observed.source.sessionId
          : " · source identity unavailable; only the saved tick can be checked")
        + ". Restore opens this observed continuation paused and replaces the local world."
      : "Read the manual browser slot to discover a saved continuation. Save in browser replaces that slot with the paused local owner.";
  }

  function cancel(attempt) {
    if (attempt.cancelled) return;
    attempt.cancelled = true;
    attempt.abort.abort();
    state = "cancelled";
    notice = attempt.admitted
      ? "Restore was already requested when the view or owner changed. It may still complete; inspect the local world before continuing."
      : attempt.operation === "save"
        ? "The view or owner changed during the save. A transaction that already completed may have saved the earlier owner; read the slot again to confirm."
        : "The view or owner changed before this browser continuation operation completed. Read the slot again when the local Lab is visible.";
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
      const reply = await request("checkpointLimit", { scientific: false }, [], attempt.worldId);
      requireCurrent(attempt);
      if (reply.worldId !== attempt.worldId) throw new Error("The continuation limit belongs to a previous world.");
      store = new BrowserContinuationStore(reply.value);
    }
    return store;
  }

  function remember(record) {
    observed = record ? Object.freeze({ ...record,
      ...(record.source ? { source: Object.freeze({ ...record.source }) } : {}) }) : null;
  }

  async function perform(attempt) {
    try {
      requireCurrent(attempt);
      if (attempt.operation === "refresh") {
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
        const source = Object.fromEntries(SOURCE_FIELDS.map((field) => [field, value.identity[field]]));
        const saved = await ownerStore.save(blob, source, undefined, { signal: attempt.abort.signal });
        requireCurrent(attempt);
        remember({ schema: SCHEMA, tick: saved.tick, savedAt: saved.savedAt, blob, source });
        state = "saved";
        notice = "Saved the paused owner at tick " + tickLabel(saved.tick) + " in this browser.";
      } else {
        // Restore the exact immutable Blob the user observed, even if another
        // tab replaces the shared slot after this tab reads it.
        const record = attempt.record;
        const bytes = await record.blob.arrayBuffer();
        requireCurrent(attempt);
        const storedRecord = { schema: record.schema, tick: record.tick,
          ...(record.source ? { source: { ...record.source } } : {}) };
        attempt.admitted = true;
        const reply = await request("restore", { scientific: false, bytes, storedRecord,
          label: "Browser continuation" }, [bytes], attempt.worldId);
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
        state = "saved";
        notice = "Restored the saved continuation at tick " + tickLabel(record.tick) + ", paused.";
      }
    } catch (error) {
      if (!attempt.cancelled && available(getContext()) && sameOwner(getContext(), attempt)) {
        state = "error";
        notice = "Browser continuation failed: " + message(error);
      } else if (!attempt.cancelled) cancel(attempt);
    } finally {
      if (pending === attempt) pending = null;
      render();
    }
  }

  function start(operation) {
    const context = getContext();
    if (!available(context) || context.busy || pending
      || (operation === "save" && !context.frame.playback.paused)
      || (operation === "restore" && !observed)) return;
    const attempt = { operation, worldId: context.frame.world.id, sessionId: context.frame.identity.sessionId,
      abort: new AbortController(), record: observed, cancelled: false, admitted: false };
    void runAction(async () => {
      pending = attempt;
      state = { refresh: "loading", save: "saving", restore: "restoring" }[operation];
      notice = { refresh: "Reading the saved browser continuation…", save: "Saving the paused owner in this browser…",
        restore: "Opening the observed continuation, paused…" }[operation];
      sync();
      await perform(attempt);
    });
  }

  function sync() {
    const context = getContext();
    if (pending && (!available(context) || (!pending.admitted && !sameOwner(context, pending)))) cancel(pending);
    render();
  }

  save.addEventListener("click", () => start("save"));
  refresh.addEventListener("click", () => start("refresh"));
  restore.addEventListener("click", () => start("restore"));
  sync();
  return { sync };
}
