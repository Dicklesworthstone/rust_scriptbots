import { validateCheckpointCanvas, validateCheckpointReplay } from "./checkpoint-lab.js";
import { exactIdentity } from "./inspector.js";

const SAMPLE_INTERVAL = 500;
const MAX_FRAMES = 96;
const MAX_AGENTS = 18_000;

/** Project an already reconstructed native cut for drawing, without owning a simulation. */
export function nativeReviewFrame(preview) {
  const source = { sessionId: preview?.sourceSessionId, checkpoint: preview?.checkpoint };
  if (preview?.schema === "scriptbots.checkpoint-replay.v1") {
    validateCheckpointReplay(preview, { ...source, targetTick: preview.targetTick });
  } else validateCheckpointCanvas(preview, source);
  return projectNativeFrame(preview.frame);
}

/** Drawing projection of a validated live publication; the remote owner keeps scientific time. */
export function nativeLiveFrame(value, { endpoint, sessionId, sourceId }, previous = null) {
  exactIdentity(sessionId, 128);
  if (typeof endpoint !== "string" || !endpoint || endpoint.length > 2048
      || typeof sourceId !== "string" || !sourceId || sourceId.length > 256
      || value?.schema !== "scriptbots.remote-frame.v2" || value.kind !== "canvas"
      || value.identity?.sessionId !== sessionId) {
    throw new Error("The live native frame belongs to a different watch or host.");
  }
  const fields = ["publicationRevision", "scientificRevision", "controlRevision", "configRevision", "tick"];
  for (const key of fields) exactIdentity(value.identity[key]);
  exactIdentity(value.payload?.epoch);
  exactIdentity(value.coalescedPublications);
  exactIdentity(value.environment?.terrainRevision);
  const snapshot = value.payload;
  if (!Number.isSafeInteger(snapshot.tick) || snapshot.tick < 0 || String(snapshot.tick) !== value.identity.tick
      || !Array.isArray(snapshot.agents) || snapshot.summary?.agentCount !== snapshot.agents.length
      || typeof value.playback?.paused !== "boolean" || !Number.isFinite(value.playback.speedMultiplier)
      || value.playback.speedMultiplier < 0) {
    throw new Error("The live native publication has inconsistent world or playback data.");
  }
  const sameWatch = previous?.nativeSource?.sourceId === sourceId;
  if (sameWatch && (previous.nativeSource.endpoint !== endpoint || previous.nativeSource.sessionId !== sessionId
      || BigInt(snapshot.epoch) < BigInt(previous.snapshot.epoch)
      || fields.some((key) => BigInt(value.identity[key]) < BigInt(previous.identity[key])))) {
    throw new Error("The live native watch changed source or regressed behind its displayed publication.");
  }
  const environment = value.environment;
  const sameTerrain = sameWatch && previous.environment.terrainRevision === environment.terrainRevision
    && ["width", "height", "sourceWidth", "sourceHeight", "cellSize"].every((key) => previous.environment[key] === environment[key])
    && previous.snapshot.world.width === snapshot.world?.width && previous.snapshot.world.height === snapshot.world?.height;
  return { ...projectNativeFrame({ schema: "scriptbots.browser-frame.v1", identity: value.identity,
    snapshot, playback: value.playback, environment }, sameTerrain ? previous.terrain : null),
    nativeSource: Object.freeze({ endpoint, sessionId, sourceId }), coalescedPublications: value.coalescedPublications };
}

function projectNativeFrame(frame, cachedTerrain = null) {
  const { environment, snapshot } = frame;
  const positive = (value) => Number.isSafeInteger(value) && value > 0;
  if (![environment.width, environment.height, environment.sourceWidth, environment.sourceHeight,
    environment.cellSize, snapshot.world?.width, snapshot.world?.height].every(positive)
      || environment.width > environment.sourceWidth || environment.height > environment.sourceHeight
      || environment.sourceWidth * environment.cellSize !== snapshot.world.width
      || environment.sourceHeight * environment.cellSize !== snapshot.world.height
      || !Array.isArray(environment.cells) || environment.cells.length !== environment.width * environment.height
      || environment.cells.some((cell) => !Number.isFinite(cell?.elevation))) {
    throw new Error("The native review has incomplete or inconsistent terrain geometry.");
  }
  let terrain = cachedTerrain;
  if (!terrain) {
    const elevations = Float32Array.from(environment.cells, (cell) => cell.elevation);
    if (elevations.some((value) => !Number.isFinite(value))) {
      throw new Error("The native review has terrain outside the drawing range.");
    }
    terrain = { width: environment.width, height: environment.height, elevations };
  }
  return { ...frame,
    terrain,
    // The compact remote protocol omits the configured body radius and visual cues.
    // This is a disclosed glyph scale, never a reconstructed scientific parameter.
    bodyRadius: 10,
  };
}

export function recentReplay(dock, { onChange, seekCheckpoint, closeCheckpoint,
  closeNativeReview, closeNativeLive, openNativeLab }) {
  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.id = "recent-replay";
  trigger.textContent = "Replay";
  trigger.disabled = true;
  trigger.setAttribute("aria-controls", "replay-strip");
  trigger.setAttribute("aria-expanded", "false");
  dock.querySelector(".site-back").before(trigger);

  const strip = document.createElement("section");
  strip.id = "replay-strip";
  strip.className = "replay-strip floating";
  strip.hidden = true;
  strip.setAttribute("aria-label", "Recent field replay");
  strip.innerHTML = '<p class="replay-caption"><span>Replay · </span><strong id="replay-tick"></strong></p>'
    + '<button type="button" aria-label="Previous captured state">←</button>'
    + '<input type="range" min="0" step="1" aria-label="Captured world state">'
    + '<button type="button" aria-label="Next captured state">→</button>'
    + '<button type="button" aria-label="Return to live field">Live</button>';
  dock.prepend(strip);
  const [, previous, slider, next, live] = strip.children;
  const caption = strip.querySelector("#replay-tick");
  const savedStrip = document.createElement("section");
  savedStrip.className = "replay-strip checkpoint-review floating";
  savedStrip.hidden = true;
  savedStrip.tabIndex = -1;
  savedStrip.setAttribute("aria-label", "Checkpoint review");
  savedStrip.innerHTML = '<div class="checkpoint-heading"><span>Checkpoint</span><strong></strong>'
    + '<span class="checkpoint-source"></span></div>'
    + '<form><button type="button" aria-label="Previous checkpoint tick">←</button>'
    + '<input type="text" inputmode="numeric" maxlength="20" aria-label="Checkpoint tick">'
    + '<button type="submit">Seek</button><button type="button" aria-label="Next checkpoint tick">→</button>'
    + '<button type="button" aria-label="Return to live field">Live</button></form>'
    + '<p class="checkpoint-range" role="status"></p>';
  dock.prepend(savedStrip);
  const savedForm = savedStrip.querySelector("form");
  const [backTick, tickEntry, seekButton, nextTick, closeSavedButton] = savedForm.children;
  const reviewStatus = savedStrip.querySelector(".checkpoint-range");
  const savedSource = savedStrip.querySelector(".checkpoint-source");
  const savedCaption = savedStrip.querySelector("strong");
  const nativeStrip = document.createElement("section");
  nativeStrip.className = "replay-strip checkpoint-review native-review floating";
  nativeStrip.hidden = true;
  nativeStrip.tabIndex = -1;
  nativeStrip.setAttribute("aria-label", "Native checkpoint review");
  nativeStrip.innerHTML = '<div class="checkpoint-heading"><span>Native · read only</span><strong></strong></div>'
    + '<p class="checkpoint-range" role="status"></p>'
    + '<div class="native-review-actions"><button type="button">Seek in Lab</button>'
    + '<button type="button" aria-label="Return to local live field">Live</button></div>'
    + '<details><summary>Source and verification</summary><p class="native-review-source"></p>'
    + '<p>The field draws a smoothed elevation overview. Creatures use diet-colored glyphs with a fixed display radius; '
    + 'native body size, contact limits and detailed activity are not included in this snapshot.</p></details>';
  dock.prepend(nativeStrip);
  const nativeCaption = nativeStrip.querySelector("strong");
  const nativeHeading = nativeStrip.querySelector(".checkpoint-heading").firstChild;
  const nativeSummary = nativeStrip.querySelector("summary");
  const nativeStatus = nativeStrip.querySelector(".checkpoint-range");
  const nativeSource = nativeStrip.querySelector(".native-review-source");
  const [nativeLabButton, closeNativeButton] = nativeStrip.querySelector(".native-review-actions").children;
  nativeLabButton.addEventListener("click", () => openNativeLab?.());
  closeNativeButton.addEventListener("click", () => exit());
  const ticks = new Intl.NumberFormat();
  const frames = [];
  let creatureRows = 0;
  let capturedAt = -Infinity;
  let index = -1;
  let saved;
  let native;

  function renderNative() {
    const { preview, frame } = native;
    const live = native.mode === "live";
    nativeStrip.setAttribute("aria-label", live ? "Native live World" : "Native checkpoint review");
    nativeStrip.dataset.mode = native.mode;
    nativeHeading.textContent = live ? "Native live World" : "Native · read only";
    nativeSummary.textContent = live ? "Source and presentation" : "Source and verification";
    nativeLabButton.textContent = live ? "View in Lab" : "Seek in Lab";
    closeNativeButton.textContent = live ? "Local World" : "Live";
    nativeCaption.textContent = "Tick " + ticks.format(BigInt(frame.identity.tick));
    nativeStatus.textContent = live ? "Preparing native publication " + frame.identity.publicationRevision + "…" : "Preparing the native view…";
    nativeStatus.setAttribute("aria-live", live ? "off" : "polite");
    nativeStrip.setAttribute("aria-busy", "true");
    nativeStrip.dataset.session = frame.identity.sessionId;
    nativeStrip.dataset.tick = frame.identity.tick;
    nativeStrip.dataset.publication = frame.identity.publicationRevision;
    const browser = native.reconstruction === "browser";
    const host = native.mode === "package"
      ? "Package SHA-256 " + native.packageSha256 + ". " + (browser ? "Reconstructed in this browser. "
        : "Reconstruction host " + native.endpoint + " (session " + native.helperSessionId + "). ")
        + "Recorded session " + frame.identity.sessionId + ". "
      : (native.endpoint ? "Host " + native.endpoint + ". " : "") + "Host session " + frame.identity.sessionId + ". ";
    if (live) {
      nativeSource.textContent = host + "Live publication " + frame.identity.publicationRevision
        + " at tick " + frame.identity.tick + ". Native owner " + (frame.playback.paused ? "paused" : "unpaused")
        + "; speed " + frame.playback.speedMultiplier + "×. Scientific revision " + frame.identity.scientificRevision
        + "; control revision " + frame.identity.controlRevision + "; configuration revision " + frame.identity.configRevision
        + ". Coalesced publications before this frame: " + frame.coalescedPublications + ".";
    } else {
      const source = preview.checkpoint;
      const verification = preview.verification ?? { kind: "saved_cut" };
      nativeSource.textContent = host + "Checkpoint " + source.checkpoint_id
        + " at tick " + source.tick + "; source world digest " + source.world_digest_v1 + ". Target tick "
        + frame.identity.tick + ". " + (verification.kind === "saved_cut"
        ? (native.mode === "package" ? (browser ? "The browser" : "The helper") + " verified the recording through tick " + native.verifiedThroughTick
          + ", endpoint digest " + native.capturedCurrentDigest + "." : "This is the saved cut itself.")
        : "Recorded inputs were replayed through captured tick " + verification.verifiedThroughTick
          + " and verified against captured world digest " + verification.capturedCurrentDigest
          + (browser ? "." : ". The host does not provide a separate digest for the target tick."));
      if (browser) nativeSource.textContent += native.targetDigestStatus === "computed"
        ? " Target world digest " + native.targetDigest + "."
        : " The selected tick retains queued recorded inputs and has no separate quiescent world digest.";
    }
    nativeSource.textContent += " Terrain overview " + frame.environment.width + " × " + frame.environment.height
      + " from " + frame.environment.sourceWidth + " × " + frame.environment.sourceHeight + " source cells.";
  }

  function renderSaved() {
    const tick = saved.frame.identity.tick;
    savedStrip.setAttribute("aria-busy", "false");
    savedCaption.textContent = "Tick " + ticks.format(BigInt(tick));
    tickEntry.value = tick;
    backTick.disabled = tick === saved.start;
    nextTick.disabled = tick === saved.end;
    seekButton.disabled = tickEntry.disabled = false;
    reviewStatus.textContent = ticks.format(BigInt(saved.start)) + "–" + ticks.format(BigInt(saved.end))
      + " · " + (saved.evidence ?? "Continuation from the saved state");
  }

  async function goTo(tick) {
    const review = saved;
    if (!review || seekButton.disabled) return;
    backTick.disabled = nextTick.disabled = seekButton.disabled = tickEntry.disabled = true;
    savedStrip.setAttribute("aria-busy", "true");
    reviewStatus.textContent = "Seeking… Choose Live to stop the review.";
    try {
      const { frame } = await seekCheckpoint(review.id, String(tick).trim());
      if (saved !== review) return;
      saved.frame = { ...frame, terrain: frame.terrain ?? saved.frame.terrain };
      renderSaved();
      onChange();
    } catch (error) {
      if (saved !== review) return;
      renderSaved();
      reviewStatus.textContent = String(error?.message ?? error);
    }
  }
  savedForm.addEventListener("submit", (event) => {
    event.preventDefault();
    void goTo(tickEntry.value);
  });
  backTick.addEventListener("click", () => void goTo(BigInt(saved.frame.identity.tick) - 1n));
  nextTick.addEventListener("click", () => void goTo(BigInt(saved.frame.identity.tick) + 1n));
  closeSavedButton.addEventListener("click", () => exit());

  function seek(target) {
    if (target === index || !frames[target]) return;
    index = target;
    const text = "Tick " + ticks.format(BigInt(frames[index].identity.tick));
    caption.textContent = text;
    slider.value = String(index);
    slider.setAttribute("aria-valuetext", text);
    previous.disabled = index === 0;
    next.disabled = index === frames.length - 1;
    onChange();
  }

  function hide() {
    index = -1;
    strip.hidden = true;
    trigger.setAttribute("aria-expanded", "false");
  }

  function exit() {
    if (index === -1 && !saved && !native) return false;
    const changedSource = Boolean(saved || native);
    const restoreFocus = (native ? nativeStrip : saved ? savedStrip : strip).contains(document.activeElement);
    hide();
    clearSaved();
    clearNative(true);
    if (restoreFocus) (trigger.disabled ? dock.querySelector("#world-tab") : trigger).focus({ preventScroll: true });
    onChange(changedSource);
    return true;
  }

  function clearSaved() {
    if (!saved) return;
    const review = saved;
    // Invalidate pending seek completions before notifying the worker to release it.
    saved = undefined;
    savedStrip.hidden = true;
    savedStrip.setAttribute("aria-busy", "false");
    trigger.disabled = frames.length < 2;
    closeCheckpoint(review.id);
  }

  function clearNative(notify) {
    if (!native) return false;
    const source = native;
    // Fence callbacks and pending paints before clearing the source in the Lab.
    native = undefined;
    nativeStrip.hidden = true;
    nativeStrip.setAttribute("aria-busy", "false");
    trigger.disabled = Boolean(saved) || frames.length < 2;
    if (notify) {
      if (source.mode === "live") closeNativeLive?.(source.sourceId);
      else if (source.mode === "checkpoint") closeNativeReview?.();
    }
    return true;
  }

  trigger.addEventListener("click", () => {
    if (exit() || frames.length < 2) return;
    slider.max = String(frames.length - 1);
    strip.hidden = false;
    trigger.setAttribute("aria-expanded", "true");
    seek(frames.length - 2);
    slider.focus({ preventScroll: true });
  });
  slider.addEventListener("input", () => seek(slider.valueAsNumber));
  previous.addEventListener("click", () => seek(index - 1));
  next.addEventListener("click", () => seek(index + 1));
  live.addEventListener("click", exit);

  return {
    get current() { return native?.frame ?? saved?.frame ?? frames[index]; },
    get checkpoint() { return native?.frame ?? saved?.frame; },
    get native() { return native; },
    openCheckpoint(review, label) {
      hide();
      clearSaved();
      clearNative(true);
      saved = review;
      trigger.disabled = true;
      savedSource.textContent = label;
      savedStrip.hidden = false;
      renderSaved();
      onChange(true);
      savedStrip.focus({ preventScroll: true });
    },
    openNativeReview(preview, { endpoint = null, helperSessionId, packageSha256, verifiedThroughTick, capturedCurrentDigest,
      reconstruction = "native", targetDigest, targetDigestStatus } = {}) {
      // Refuse malformed data before disturbing the last accepted display source.
      const frame = nativeReviewFrame(preview);
      hide();
      clearSaved();
      if (native?.mode === "live") clearNative(true);
      native = { mode: packageSha256 ? "package" : "checkpoint", preview, frame, endpoint,
        helperSessionId, packageSha256, verifiedThroughTick, capturedCurrentDigest,
        reconstruction, targetDigest, targetDigestStatus };
      trigger.disabled = true;
      nativeStrip.hidden = false;
      renderNative();
      onChange(true);
      nativeStrip.focus({ preventScroll: true });
    },
    closeNativeReview() {
      if (native?.mode === "checkpoint" && clearNative(false)) onChange(true);
    },
    openNativeLive(value, context) {
      const sameWatch = native?.mode === "live" && native.sourceId === context.sourceId;
      // Only explicit activation can replace another mode or reopen a closed view.
      if (!sameWatch && context.activate !== true) return false;
      const frame = nativeLiveFrame(value, context, sameWatch ? native.frame : null);
      if (!sameWatch) {
        hide();
        clearSaved();
        clearNative(true);
      }
      native = { mode: "live", frame, endpoint: context.endpoint, sourceId: context.sourceId };
      trigger.disabled = true;
      nativeStrip.hidden = false;
      renderNative();
      onChange(!sameWatch);
      if (context.activate === true) nativeStrip.focus({ preventScroll: true });
      return true;
    },
    closeNativeLive(sourceId) {
      if (native?.mode === "live" && native.sourceId === sourceId && clearNative(false)) onChange(true);
    },
    presented(frame) {
      if (!native || native.frame !== frame) return;
      nativeStrip.setAttribute("aria-busy", "false");
      nativeStatus.textContent = native.mode === "live"
        ? "Watching native tick " + frame.identity.tick + " · " + (frame.playback.paused ? "owner paused" : "speed " + frame.playback.speedMultiplier + "×")
          + ". Local World returns to your browser simulation."
        : "Viewing native tick " + frame.identity.tick + ". Local playback controls are disabled; Live returns to the local field.";
    },
    exit,
    clear({ keepNative = false } = {}) {
      hide();
      clearSaved();
      if (!keepNative) clearNative(true);
      frames.length = 0;
      creatureRows = 0;
      capturedAt = -Infinity;
      trigger.disabled = true;
    },
    capture({ identity, snapshot, spikeTipLimits, creatureCues }, now) {
      if (index !== -1 || saved || native || now - capturedAt < SAMPLE_INTERVAL || frames.at(-1)?.identity.tick === identity.tick) return;
      const rows = snapshot.agents.length;
      if (rows > MAX_AGENTS) return;
      // Keep the existing immutable payloads without retaining terrain transfers or copying agents.
      frames.push({ identity, snapshot, spikeTipLimits, creatureCues });
      creatureRows += rows;
      capturedAt = now;
      while (frames.length > MAX_FRAMES || creatureRows > MAX_AGENTS) {
        creatureRows -= frames.shift().snapshot.agents.length;
      }
      if (trigger.disabled !== (frames.length < 2)) trigger.disabled = frames.length < 2;
    },
  };
}
