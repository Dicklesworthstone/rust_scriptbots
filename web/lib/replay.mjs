const SAMPLE_INTERVAL = 500;
const MAX_FRAMES = 96;
const MAX_AGENTS = 18_000;

export function recentReplay(dock, onChange) {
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
  const ticks = new Intl.NumberFormat();
  const frames = [];
  let creatureRows = 0;
  let capturedAt = -Infinity;
  let index = -1;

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
    if (index === -1) return false;
    const restoreFocus = strip.contains(document.activeElement);
    hide();
    if (restoreFocus) trigger.focus({ preventScroll: true });
    onChange();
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
    get current() { return frames[index]; },
    exit,
    clear() {
      hide();
      frames.length = 0;
      creatureRows = 0;
      capturedAt = -Infinity;
      trigger.disabled = true;
    },
    capture({ identity, snapshot, spikeTipLimits }, now) {
      if (index !== -1 || now - capturedAt < SAMPLE_INTERVAL || frames.at(-1)?.identity.tick === identity.tick) return;
      const rows = snapshot.agents.length;
      if (rows > MAX_AGENTS) return;
      // Keep the existing immutable payloads without retaining terrain transfers or copying agents.
      frames.push({ identity, snapshot, spikeTipLimits });
      creatureRows += rows;
      capturedAt = now;
      while (frames.length > MAX_FRAMES || creatureRows > MAX_AGENTS) {
        creatureRows -= frames.shift().snapshot.agents.length;
      }
      if (trigger.disabled !== (frames.length < 2)) trigger.disabled = frames.length < 2;
    },
  };
}
