const SAMPLE_INTERVAL = 500;
const MAX_FRAMES = 96;
const MAX_AGENTS = 18_000;

export function recentReplay(dock, { onChange, seekCheckpoint, closeCheckpoint }) {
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
  const ticks = new Intl.NumberFormat();
  const frames = [];
  let creatureRows = 0;
  let capturedAt = -Infinity;
  let index = -1;
  let saved;

  function renderSaved() {
    const tick = saved.frame.identity.tick;
    savedStrip.setAttribute("aria-busy", "false");
    savedCaption.textContent = "Tick " + ticks.format(BigInt(tick));
    tickEntry.value = tick;
    backTick.disabled = tick === saved.start;
    nextTick.disabled = tick === saved.end;
    seekButton.disabled = tickEntry.disabled = false;
    reviewStatus.textContent = ticks.format(BigInt(saved.start)) + "–" + ticks.format(BigInt(saved.end))
      + " · Continuation from the saved state";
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
    if (index === -1 && !saved) return false;
    const wasSaved = Boolean(saved);
    const restoreFocus = (wasSaved ? savedStrip : strip).contains(document.activeElement);
    hide();
    clearSaved();
    if (restoreFocus) (trigger.disabled ? dock.querySelector("#world-tab") : trigger).focus({ preventScroll: true });
    onChange(wasSaved);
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
    get current() { return saved?.frame ?? frames[index]; },
    get checkpoint() { return saved?.frame; },
    openCheckpoint(review, label) {
      hide();
      clearSaved();
      saved = review;
      trigger.disabled = true;
      savedSource.textContent = label;
      savedStrip.hidden = false;
      renderSaved();
      onChange(true);
      savedStrip.focus({ preventScroll: true });
    },
    exit,
    clear() {
      hide();
      clearSaved();
      frames.length = 0;
      creatureRows = 0;
      capturedAt = -Infinity;
      trigger.disabled = true;
    },
    capture({ identity, snapshot, spikeTipLimits, creatureCues }, now) {
      if (index !== -1 || saved || now - capturedAt < SAMPLE_INTERVAL || frames.at(-1)?.identity.tick === identity.tick) return;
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
