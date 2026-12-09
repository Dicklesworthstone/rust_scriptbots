import { validateRemotePauseRules } from "./remote.js";

// Journal retention continues independently after an application result. The dock
// can accept another click as soon as the observed owner reaches that result.
export function remotePauseDockState(status, requests, sessionId) {
  const paused = status ? status.playback.paused || status.playback.speedMultiplier === 0 : null;
  let rulesPending = false, playbackPending = false;
  for (const request of requests) {
    if (request.sessionId !== sessionId) continue;
    const receipt = request.receipt;
    const boundary = receipt?.control_revision;
    const exactBoundary = (Number.isSafeInteger(boundary) && boundary >= 0)
      || (typeof boundary === "string" && /^(0|[1-9][0-9]{0,19})$/.test(boundary));
    const pending = !receipt || receipt.application_state === "admitted"
      || (receipt.application_state === "applied" && (!exactBoundary || !status
        || BigInt(status.identity.controlRevision) < BigInt(boundary)));
    if (!pending) continue;
    if (request.command === "pause_rules") rulesPending = true;
    else if (["step", "pause", "resume", "speed"].includes(request.command)) playbackPending = true;
  }
  return { paused, rulesPending, playbackPending };
}

// A draft belongs to the owner and config revision that supplied its three fields.
// Publication/tick changes alone must never reset a partially edited threshold.
export function bindPauseRules(panel, { read, apply, playback }) {
  const field = (name) => panel.querySelector(`#pause-rule-${name}`);
  const form = field("form"), spike = field("spike"), age = field("age"), population = field("population");
  const submit = field("apply"), reload = field("reload"), reason = field("reason"), feedback = field("feedback");
  const buttons = ["run", "pause", "step"].map((action) => [action, field(action)]);
  let owner, sessionId, revision, dirty = false;

  function put(element, text) {
    if (element.textContent !== text) element.textContent = text;
  }

  function loadDraft(status) {
    const rules = status?.rules;
    spike.checked = rules?.auto_pause_on_spike_hit ?? false;
    age.value = rules?.auto_pause_age_above ?? "";
    population.value = rules?.auto_pause_population_below ?? "";
    revision = rules ? status.configRevision : null;
    dirty = false;
  }

  function render() {
    const status = read();
    const changed = owner !== status.owner || sessionId !== status.sessionId;
    if (changed) {
      owner = status.owner;
      sessionId = status.sessionId;
      loadDraft(status);
      put(feedback, "");
    } else if (!dirty && status.rules && revision !== status.configRevision) {
      loadDraft(status);
    }
    const stale = dirty && status.rules && revision !== status.configRevision;
    const editable = status.writable && !!status.rules && !status.pending;
    for (const input of [spike, age, population]) input.disabled = !editable;
    submit.disabled = !editable || !dirty || !!stale;
    reload.disabled = !status.rules || !dirty;
    if (stale) put(feedback, "The owner configuration changed. Load its current rules before editing again.");
    for (const [action, button] of buttons) {
      button.disabled = !status.writable || !!status.playbackPending || typeof status.paused !== "boolean"
        || (action === "pause" ? status.paused : !status.paused);
    }
    const observed = status.reason ?? (status.rules
      ? status.paused ? "Paused." : "Running."
      : "Waiting for an owner that publishes automatic pause rules.");
    put(reason, observed);
    return status;
  }

  form.addEventListener("input", () => { dirty = true; put(feedback, ""); render(); });
  reload.addEventListener("click", () => { loadDraft(read()); put(feedback, ""); render(); });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    render();
    if (submit.disabled) return;
    try {
      const threshold = (input) => {
        if (input.validity?.badInput) throw new Error("Enter a whole number or leave the threshold empty.");
        return input.value === "" ? null : input.valueAsNumber;
      };
      const rules = validateRemotePauseRules({ auto_pause_on_spike_hit: spike.checked,
        auto_pause_age_above: threshold(age), auto_pause_population_below: threshold(population) });
      // Send the revision the user edited, including when ticks advanced while editing.
      const message = apply({ owner, sessionId, configRevision: revision, rules });
      loadDraft(read());
      put(feedback, message);
    } catch (error) { put(feedback, String(error.message || error)); }
    render();
  });
  for (const [action, button] of buttons) {
    button.addEventListener("click", () => {
      render();
      if (button.disabled) return;
      try { playback(action); }
      catch (error) { put(feedback, String(error.message || error)); }
      render();
    });
  }
  return render;
}
