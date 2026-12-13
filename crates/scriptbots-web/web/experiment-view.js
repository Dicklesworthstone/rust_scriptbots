import { EXPERIMENT_ENDPOINT_METRICS, EXPERIMENT_LIMITS, EXPERIMENT_SWEEP_PARAMETERS,
  createExperimentSweep, experimentRunArtifactPath, prepareExperimentRequest,
  parseExperimentPlan, serializeExperimentPlan } from "./experiment-protocol.js";

const MAX_SEED = 18446744073709551615n;
const EDITOR_VALIDATION_KEY = "browser-experiment-draft-validation";
const armEditors = new WeakMap();
const sweepEditors = new WeakMap();
const planEditors = new WeakMap();
const recoveryControls = new WeakMap();
const ARM_FAMILIES = Object.freeze([
  ["mlp", "MLP baseline"], ["dwraon", "DWRAON baseline"],
  ["neuroflow", "NeuroFlow (requires host support)"], ["assembly", "Assembly (experimental)"],
  ["ft", "Ft (requires host support)"],
]);
const FORM_FAMILIES = Object.freeze({
  "mlp.baseline": "mlp", "dwraon.baseline": "dwraon", "assembly.experimental": "assembly",
  "ml.neuroflow": "neuroflow", ft: "ft",
});

function immutable(value) {
  if (value && typeof value === "object") {
    for (const child of Object.values(value)) immutable(child);
    Object.freeze(value);
  }
  return value;
}

function field(form, name) {
  const input = form.querySelector("#experiment-" + name);
  if (!input) throw new Error("Experiment form is missing " + name + ".");
  return input.value;
}

function integer(value, label, maximum) {
  if (!/^[0-9]+$/.test(value.trim())) throw new Error(label + " must be a positive whole number.");
  const parsed = Number(value.trim());
  if (!Number.isSafeInteger(parsed) || parsed < 1 || parsed > maximum) {
    throw new Error(label + " must be between 1 and " + maximum + ".");
  }
  return parsed;
}

function jsonInput(value, label, array = false) {
  if (value.length > 16384) throw new Error(label + " exceeds the 16 KiB editor limit.");
  const source = value.trim();
  let parsed;
  try { parsed = source ? JSON.parse(source) : (array ? [] : {}); }
  catch { throw new Error(label + " must be valid JSON."); }
  if (array ? !Array.isArray(parsed) : (!parsed || typeof parsed !== "object" || Array.isArray(parsed))) {
    throw new Error(label + (array ? " must be a JSON array." : " must be a JSON object."));
  }
  return parsed;
}

function arm(card) {
  const value = (name) => {
    const input = card.querySelector('[data-experiment-field="' + name + '"]');
    if (!input) throw new Error("Experiment arm is missing " + name + ".");
    return input.value;
  };
  const variantId = value("id").trim();
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(variantId)) {
    throw new Error("Each arm ID must contain 1–64 letters, digits, underscores, or hyphens.");
  }
  const family = value("family");
  if (!ARM_FAMILIES.some(([id]) => id === family)) throw new Error("Choose an available brain family.");
  return {
    variant_id: variantId,
    brain_family: family,
    config_overrides: jsonInput(value("config"), variantId + " overrides"),
    interventions: jsonInput(value("schedule"), variantId + " schedule", true),
  };
}

/** Keep seeds as exact decimal strings until the protocol serializer emits u64 tokens. */
export function readExperimentForm(form) {
  const seedText = field(form, "seeds").trim();
  if (seedText.length > 2048) throw new Error("Seed input is too long.");
  const seeds = seedText.split(/[\s,]+/).filter(Boolean);
  if (seeds.length < 1 || seeds.length > 32) throw new Error("Enter 1–32 distinct decimal seeds.");
  for (const seed of seeds) {
    if (!/^(0|[1-9][0-9]*)$/.test(seed) || seed.length > 20 || BigInt(seed) > MAX_SEED) {
      throw new Error("Seeds must be exact unsigned 64-bit decimal integers, without exponents or leading zeroes.");
    }
  }
  if (new Set(seeds).size !== seeds.length) throw new Error("Each seed must be distinct.");
  const experimentId = field(form, "id").trim();
  if (experimentId && !/^[A-Za-z0-9_-]{1,128}$/.test(experimentId)) {
    throw new Error("Experiment ID must contain 1–128 letters, digits, underscores, or hyphens.");
  }
  const description = field(form, "description");
  if (description.length > 1024) throw new Error("Description must not exceed 1024 characters.");
  const cards = [...form.querySelectorAll("[data-experiment-arm]")];
  if (cards.length < 2 || cards.length > EXPERIMENT_LIMITS.maxVariants) throw new Error("Create between 2 and 8 experiment arms.");
  const variants = cards.map(arm);
  if (new Set(variants.map((entry) => entry.variant_id)).size !== variants.length) throw new Error("All arm IDs must differ.");
  const request = {
    experiment_id: experimentId || null,
    description: description || null,
    seeds,
    ticks_per_run: integer(field(form, "ticks"), "Horizon", 10000000),
    max_concurrency: integer(field(form, "concurrency"), "Concurrency", 8),
    variants,
  };
  // Use the same bounds and semantic duplicate checks as submission, without
  // allocating a mutation identity or retaining any authority for this draft.
  prepareExperimentRequest({ ...request, idempotency_key: EDITOR_VALIDATION_KEY });
  return immutable(request);
}

function armDraft(variant) {
  const editorJson = (value) => {
    const pretty = JSON.stringify(value, null, 2);
    return pretty.length <= 16384 ? pretty : JSON.stringify(value);
  };
  return {
    id: variant.variant_id,
    family: FORM_FAMILIES[variant.brain_family] ?? variant.brain_family,
    config: editorJson(variant.config_overrides),
    schedule: editorJson(variant.interventions),
  };
}

/** Install one bounded editor; subsequent calls reuse its listeners and cards. */
export function initializeExperimentArmEditor(form, { onChange = () => {} } = {}) {
  if (armEditors.has(form)) return armEditors.get(form).api;
  const container = form.querySelector("#experiment-arms");
  const addButton = form.querySelector("#experiment-arm-add");
  const summary = form.querySelector("#experiment-arm-summary");
  if (!container || !addButton || !summary) throw new Error("Experiment arm editor controls are missing.");
  const document = form.ownerDocument;
  let cards = [], serial = 0;
  const draft = (card) => Object.fromEntries(Object.entries(card.fields).map(([key, input]) => [key, input.value]));
  const refresh = (changed = true) => {
    cards.forEach((card, index) => {
      card.legend.textContent = "Arm " + (index + 1);
      card.buttons.up.disabled = index === 0;
      card.buttons.down.disabled = index === cards.length - 1;
      card.buttons.remove.disabled = cards.length <= 2;
      card.buttons.duplicate.disabled = cards.length >= EXPERIMENT_LIMITS.maxVariants;
    });
    addButton.disabled = cards.length >= EXPERIMENT_LIMITS.maxVariants;
    const seeds = field(form, "seeds").trim().split(/[\s,]+/).filter(Boolean);
    const count = new Set(seeds).size;
    summary.textContent = cards.length + " of " + EXPERIMENT_LIMITS.maxVariants + " arms · "
      + (count ? cards.length * count + " planned runs across " + count + " entered seeds." : "Enter the shared seed set.")
      + " Copied arms must differ in family, settings, or schedule before launch.";
    if (changed) {
      sweepEditors.get(form)?.refresh();
      planEditors.get(form)?.refresh();
      onChange();
    }
  };
  const nextId = (base = "arm") => {
    const used = new Set(cards.map((card) => card.fields.id.value.trim()));
    const prefix = /^[A-Za-z0-9_-]+$/.test(base) ? base.slice(0, 55) : "arm";
    for (let suffix = 1; ; suffix += 1) {
      const candidate = prefix + "_" + suffix;
      if (!used.has(candidate)) return candidate;
    }
  };
  const makeCard = (values) => {
    const prefix = serial === 0 ? "baseline" : serial === 1 ? "challenger" : "arm-" + serial;
    serial += 1;
    const element = node(document, "fieldset");
    element.dataset.experimentArm = "";
    const legend = node(document, "legend");
    element.append(legend);
    const fields = {};
    const control = (parent, name, labelText, tag) => {
      const label = node(document, "label", labelText);
      const input = node(document, tag);
      input.id = "experiment-" + prefix + "-" + name;
      input.dataset.experimentField = name;
      label.htmlFor = input.id;
      label.append(input);
      parent.append(label);
      fields[name] = input;
      return input;
    };
    const identifier = control(element, "id", "Arm ID", "input");
    Object.assign(identifier, { type: "text", pattern: "[A-Za-z0-9_-]+", maxLength: 64, required: true });
    const family = control(element, "family", "Brain family", "select");
    family.append(...ARM_FAMILIES.map(([value, label]) => {
      const option = node(document, "option", label);
      option.value = value;
      return option;
    }));
    const details = node(document, "details");
    details.append(node(document, "summary", "Initial configuration and timed changes"));
    for (const [name, label] of [["config", "Initial overrides (JSON object)"], ["schedule", "Scheduled changes (JSON array)"]]) {
      const input = control(details, name, label, "textarea");
      Object.assign(input, { rows: 3, maxLength: 16384, spellcheck: false });
    }
    element.append(details);
    const actions = node(document, "div");
    const buttons = {};
    const card = { element, legend, fields, buttons };
    for (const [action, label] of [["duplicate", "Duplicate arm"], ["remove", "Remove arm"], ["up", "Move up"], ["down", "Move down"]]) {
      const button = node(document, "button", label);
      button.type = "button";
      button.dataset.experimentArmAction = action;
      button.addEventListener("click", () => {
        const index = cards.indexOf(card);
        if (action === "duplicate") api.duplicateArm(index);
        else if (action === "remove") api.removeArm(index);
        else api.moveArm(index, action === "up" ? -1 : 1);
      });
      actions.append(button);
      buttons[action] = button;
    }
    element.append(actions);
    for (const [name, value] of Object.entries(values)) fields[name].value = value;
    return card;
  };
  const validIndex = (index) => Number.isInteger(index) && index >= 0 && index < cards.length;
  const commitCards = (next, changed = true) => {
    cards = next;
    container.replaceChildren(...cards.map((card) => card.element));
    refresh(changed);
  };
  const api = Object.freeze({
    get count() { return cards.length; },
    addArm() {
      if (cards.length >= EXPERIMENT_LIMITS.maxVariants) return false;
      const card = makeCard({ id: nextId(), family: "mlp", config: "{}", schedule: "[]" });
      commitCards([...cards, card]);
      card.fields.id.focus();
      return true;
    },
    duplicateArm(index) {
      if (!validIndex(index) || cards.length >= EXPERIMENT_LIMITS.maxVariants) return false;
      // Copy editor text, including an unfinished JSON edit, without sharing any
      // mutable arm state. Validation happens when the user previews or submits.
      const values = draft(cards[index]);
      values.id = nextId(values.id + "_copy");
      const card = makeCard(values);
      commitCards([...cards.slice(0, index + 1), card, ...cards.slice(index + 1)]);
      card.fields.id.focus();
      return true;
    },
    removeArm(index) {
      if (!validIndex(index) || cards.length <= 2) return false;
      commitCards(cards.filter((_, at) => at !== index));
      return true;
    },
    moveArm(index, offset) {
      if (!validIndex(index) || ![-1, 1].includes(offset) || !validIndex(index + offset)) return false;
      const next = [...cards];
      [next[index], next[index + offset]] = [next[index + offset], next[index]];
      commitCards(next);
      return true;
    },
  });
  armEditors.set(form, { api, makeCard, commitCards });
  addButton.addEventListener("click", () => api.addArm());
  const edited = () => refresh();
  form.addEventListener("input", edited);
  form.addEventListener("change", edited);
  commitCards([
    makeCard({ id: "baseline", family: "mlp", config: '{"population_minimum":20}', schedule: "[]" }),
    makeCard({ id: "challenger", family: "dwraon", config: '{"population_minimum":20}', schedule: "[]" }),
  ], false);
  return api;
}

/** Validate an entire draft before replacing any controls; this never submits it. */
export function replaceExperimentForm(form, plan) {
  const prepared = prepareExperimentRequest({ ...plan, idempotency_key: EDITOR_VALIDATION_KEY });
  const request = prepared.request;
  if ((request.description?.length ?? 0) > 1024) throw new Error("Description must not exceed 1024 characters.");
  if (request.experiment_id && !/^[A-Za-z0-9_-]{1,128}$/.test(request.experiment_id)) {
    throw new Error("Experiment ID must contain 1–128 letters, digits, underscores, or hyphens.");
  }
  const values = {
    id: request.experiment_id ?? "", description: request.description ?? "", seeds: request.seeds.join(", "),
    ticks: String(request.ticks_per_run), concurrency: String(request.max_concurrency),
  };
  const controls = Object.fromEntries(Object.keys(values).map((name) => {
    const control = form.querySelector("#experiment-" + name);
    if (!control) throw new Error("Experiment form is missing " + name + ".");
    return [name, control];
  }));
  const drafts = request.variants.map(armDraft);
  if (drafts.some((entry) => entry.config.length > 16384 || entry.schedule.length > 16384)) {
    throw new Error("An imported arm exceeds the 16 KiB editor limit.");
  }
  initializeExperimentArmEditor(form);
  const editor = armEditors.get(form);
  const cards = drafts.map(editor.makeCard);
  for (const [name, value] of Object.entries(values)) controls[name].value = value;
  editor.commitCards(cards);
  return readExperimentForm(form);
}

/** Expand a reviewed initial-parameter sweep in the draft without contacting a host. */
export function initializeExperimentSweepEditor(form) {
  if (sweepEditors.has(form)) return sweepEditors.get(form);
  const container = form.querySelector("#experiment-plan-tools");
  if (!container) throw new Error("Experiment plan controls are missing.");
  const document = form.ownerDocument;
  const details = node(document, "details");
  details.id = "experiment-sweep";
  details.append(node(document, "summary", "Create a numeric parameter sweep"));
  details.append(node(document, "p", "Copy one arm across 2–8 initial values, using the same seeds, brain family and timed changes. Preview the new matrix, then replace the draft arms."));
  const control = (name, label, tag) => {
    const wrapper = node(document, "label", label);
    const input = node(document, tag);
    input.id = "experiment-sweep-" + name;
    wrapper.htmlFor = input.id;
    wrapper.append(input);
    details.append(wrapper);
    return input;
  };
  const template = control("template", "Copy this arm", "select");
  const parameter = control("parameter", "Initial parameter", "select");
  choices(parameter, EXPERIMENT_SWEEP_PARAMETERS.map((entry) => [entry.path, entry.label]));
  const values = control("values", "Values (comma or space separated)", "input");
  Object.assign(values, { type: "text", maxLength: 512, spellcheck: false, placeholder: "0.001, 0.003, 0.01" });
  const hint = node(document, "p");
  hint.id = "experiment-sweep-hint";
  details.append(hint);
  const previewButton = node(document, "button", "Preview sweep");
  Object.assign(previewButton, { type: "button", id: "experiment-sweep-preview" });
  const replaceButton = node(document, "button", "Replace arms with this sweep");
  Object.assign(replaceButton, { type: "button", id: "experiment-sweep-apply", disabled: true });
  const undoButton = node(document, "button", "Undo sweep replacement");
  Object.assign(undoButton, { type: "button", id: "experiment-sweep-undo", disabled: true });
  const status = node(document, "p");
  Object.assign(status, { id: "experiment-sweep-status" });
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");
  const preview = node(document, "ol");
  preview.id = "experiment-sweep-arms";
  details.append(previewButton, preview, replaceButton, undoButton, status);
  container.append(details);
  let candidate = null, previous = null, installed = null, installing = false;
  const signature = (plan) => JSON.stringify(plan);
  const clearPreview = () => {
    candidate = null;
    replaceButton.disabled = true;
    preview.replaceChildren();
  };
  const inputs = () => {
    const source = values.value.trim();
    if (source.length > 512) throw new Error("Sweep values exceed the 512-character limit.");
    const tokens = source.split(/[\s,]+/).filter(Boolean);
    if (tokens.length < 2 || tokens.length > EXPERIMENT_LIMITS.maxVariants) throw new Error("Enter 2–8 distinct numeric values.");
    const parsed = tokens.map((token) => {
      if (!/^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$/.test(token)) {
        throw new Error("Sweep values must be decimal numbers; exponents are allowed.");
      }
      const value = Number(token);
      if (!Number.isFinite(value)) throw new Error("Sweep values must be finite.");
      return value;
    });
    return { variantId: template.value, parameter: parameter.value, values: parsed };
  };
  const refresh = () => {
    const entries = [...form.querySelectorAll("[data-experiment-arm]")].map((card, index) => {
      const id = card.querySelector('[data-experiment-field="id"]').value.trim();
      return [id, "Arm " + (index + 1) + (id ? " · " + id : " · enter an ID")];
    });
    choices(template, entries);
    const entry = EXPERIMENT_SWEEP_PARAMETERS.find((item) => item.path === parameter.value);
    hint.textContent = entry ? entry.path + " · allowed range " + entry.min + " to " + entry.max
      + ". Values that become identical in the simulator are refused. The host validates the complete configuration before admission." : "Choose an available numeric parameter.";
    if (!installing) {
      const hadPreview = !!candidate;
      clearPreview();
      if (hadPreview) status.textContent = "The draft or sweep settings changed. Preview again before replacing arms.";
    }
  };
  const attempt = (action) => {
    try { action(); }
    catch (error) {
      clearPreview();
      status.textContent = String(error.message || error).slice(0, 512);
    }
  };
  previewButton.addEventListener("click", () => attempt(() => {
    const source = readExperimentForm(form);
    const settings = inputs();
    const plan = createExperimentSweep(source, settings);
    candidate = { plan, original: source, source: signature(source), settings: signature(settings) };
    preview.replaceChildren(...plan.variants.map((variant, index) => node(document, "li",
      variant.variant_id + " · " + settings.parameter + " = " + settings.values[index]
      + " · " + plan.seeds.length + " shared seeds")));
    replaceButton.disabled = false;
    status.textContent = plan.variants.length + " arms × " + plan.seeds.length + " seeds = "
      + plan.variants.length * plan.seeds.length + " planned runs, each for " + plan.ticks_per_run
      + " ticks. This will replace the current draft arms. No runs have been submitted.";
  }));
  values.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      previewButton.click();
    }
  });
  replaceButton.addEventListener("click", () => attempt(() => {
    if (!candidate) throw new Error("Preview the sweep before replacing arms.");
    if (signature(readExperimentForm(form)) !== candidate.source || signature(inputs()) !== candidate.settings) {
      throw new Error("The draft or sweep settings changed. Preview again before replacing arms.");
    }
    const prepared = candidate;
    installing = true;
    try { installed = signature(replaceExperimentForm(form, prepared.plan)); }
    finally { installing = false; }
    previous = prepared.original;
    clearPreview();
    refresh();
    undoButton.disabled = false;
    status.textContent = "Sweep installed in the draft. Review the arms and use Create matched-seed experiment when ready. No runs have been submitted.";
  }));
  undoButton.addEventListener("click", () => attempt(() => {
    if (!previous) throw new Error("There is no sweep replacement to undo.");
    if (signature(readExperimentForm(form)) !== installed) {
      throw new Error("The draft has changed since the sweep. Undo is unavailable so those edits remain intact.");
    }
    installing = true;
    try { replaceExperimentForm(form, previous); }
    finally { installing = false; }
    previous = null;
    installed = null;
    undoButton.disabled = true;
    clearPreview();
    refresh();
    status.textContent = "Restored the previous draft arms. No runs have been submitted.";
  }));
  const api = Object.freeze({ refresh });
  sweepEditors.set(form, api);
  refresh();
  return api;
}

// An import may replace an unfinished draft. Capture raw editor text instead of
// requiring that existing work to validate, and detect even unannounced edits.
function experimentEditorSignature(form) {
  return JSON.stringify([
    ["id", "description", "seeds", "ticks", "concurrency"].map((name) => field(form, name)),
    [...form.querySelectorAll("[data-experiment-arm]")].map((card) =>
      ["id", "family", "config", "schedule"].map((name) =>
        card.querySelector('[data-experiment-field="' + name + '"]').value)),
  ]);
}

/** Review, save and load authored plans without acquiring simulation authority. */
export function initializeExperimentPlanEditor(form, {
  saveDownload, setTimer = setTimeout, clearTimer = clearTimeout,
} = {}) {
  if (planEditors.has(form)) return planEditors.get(form);
  if (typeof saveDownload !== "function") throw new Error("Experiment plan download handler is missing.");
  const container = form.querySelector("#experiment-plan-tools");
  if (!container) throw new Error("Experiment plan controls are missing.");
  const document = form.ownerDocument;
  const details = node(document, "details");
  details.id = "experiment-plan-files";
  details.append(node(document, "summary", "Save or open an experiment plan"));
  details.append(node(document, "p", "Plans retain your arms, exact seeds, settings and timed changes. Fresh runs use the connected host's defaults and founder policy. A plan contains authored inputs, not a saved world or measured results."));
  const saveButton = node(document, "button", "Download current draft as JSON");
  Object.assign(saveButton, { type: "button", id: "experiment-plan-save" });
  details.append(saveButton);
  const fileLabel = node(document, "label", "Open a plan file for review");
  const fileInput = node(document, "input");
  Object.assign(fileInput, { type: "file", accept: ".json,application/json", id: "experiment-plan-file" });
  fileLabel.htmlFor = fileInput.id;
  fileLabel.append(fileInput);
  const sourceLabel = node(document, "label", "Plan JSON (or paste a saved plan)");
  const sourceInput = node(document, "textarea");
  Object.assign(sourceInput, { id: "experiment-plan-json", rows: 5, maxLength: EXPERIMENT_LIMITS.maxPlanBytes, spellcheck: false });
  sourceLabel.htmlFor = sourceInput.id;
  sourceLabel.append(sourceInput);
  const previewButton = node(document, "button", "Review pasted plan");
  Object.assign(previewButton, { type: "button", id: "experiment-plan-preview" });
  const cancelButton = node(document, "button", "Cancel file read");
  Object.assign(cancelButton, { type: "button", id: "experiment-plan-cancel", disabled: true });
  const applyButton = node(document, "button", "Replace draft with reviewed plan");
  Object.assign(applyButton, { type: "button", id: "experiment-plan-apply", disabled: true });
  const preview = node(document, "section");
  preview.id = "experiment-plan-review";
  preview.hidden = true;
  preview.setAttribute("aria-label", "Reviewed experiment plan");
  const status = node(document, "p");
  status.id = "experiment-plan-status";
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");
  details.append(fileLabel, sourceLabel, previewButton, cancelButton, preview, applyButton, status);
  container.append(details);
  let generation = 0, pending = null, candidate = null, installing = false, exporting = false;
  const clearPreview = () => {
    candidate = null;
    applyButton.disabled = true;
    preview.hidden = true;
    preview.replaceChildren();
  };
  const cancelRead = (message) => {
    if (!pending) return;
    const prior = pending;
    generation += 1;
    pending = null;
    clearTimer(prior.timer);
    prior.cancel();
    cancelButton.disabled = true;
    if (message) status.textContent = message;
  };
  const fail = (error) => {
    clearPreview();
    status.textContent = String(error.message || error).slice(0, 512);
    return false;
  };
  const review = (source, original) => {
    const plan = parseExperimentPlan(source);
    const rows = plan.variants.map((variant) => {
      const item = node(document, "details");
      item.append(node(document, "summary", variant.variant_id + " · " + variant.brain_family));
      const draft = armDraft(variant);
      item.append(node(document, "p", "Initial overrides"), node(document, "pre", draft.config),
        node(document, "p", "Timed changes in execution order"), node(document, "pre", draft.schedule));
      return item;
    });
    preview.replaceChildren(
      node(document, "h4", plan.description || "Experiment plan"),
      node(document, "p", plan.variants.length + " arms × " + plan.seeds.length + " seeds = "
        + plan.variants.length * plan.seeds.length + " planned runs · " + plan.ticks_per_run + " ticks per run · concurrency " + plan.max_concurrency + "."),
      node(document, "p", "Exact shared seeds: " + plan.seeds.join(", ")),
      node(document, "p", plan.experiment_id ? "Proposed experiment ID: " + plan.experiment_id
        + ". Choose a new ID in the draft to create a separate experiment." : "The host will assign an experiment ID at launch."),
      ...rows,
    );
    sourceInput.value = source;
    // A textarea normalizes CR/LF whitespace in valid JSON. Bind review to the
    // actual displayed text so a Windows-formatted file remains usable.
    candidate = { plan, source: sourceInput.value, original };
    preview.hidden = false;
    applyButton.disabled = false;
    status.textContent = "Plan reviewed. Inspect its inputs, then explicitly replace the draft. Reviewing a plan does not submit runs.";
    return true;
  };
  const refresh = () => {
    if (installing) return;
    const original = experimentEditorSignature(form);
    if (pending && (original !== pending.original || sourceInput.value !== pending.source)) {
      cancelRead("The editor changed while the file was being read. Open the file again to review it against the current draft.");
    }
    if (candidate && (original !== candidate.original || sourceInput.value !== candidate.source)) {
      clearPreview();
      status.textContent = "The draft or plan text changed. Review the plan again before replacing the draft.";
    }
  };
  const api = Object.freeze({
    refresh,
    cancelRead() { cancelRead("File read cancelled. Your draft remains intact."); },
    previewText() {
      cancelRead();
      clearPreview();
      try { return review(sourceInput.value, experimentEditorSignature(form)); }
      catch (error) { return fail(error); }
    },
    async loadFile(file) {
      cancelRead();
      clearPreview();
      const token = ++generation;
      const original = experimentEditorSignature(form);
      try {
        const size = file?.size;
        if (!Number.isSafeInteger(size) || size < 1 || size > EXPERIMENT_LIMITS.maxPlanBytes
            || typeof file.arrayBuffer !== "function") {
          throw new Error("Choose a nonempty JSON plan file of at most " + EXPERIMENT_LIMITS.maxPlanBytes + " bytes.");
        }
        const stopped = new Promise((resolve, reject) => {
          pending = { token, original, source: sourceInput.value, cancel: () => resolve(null),
            timer: setTimer(() => reject(new Error("Plan file read exceeded ten seconds. Choose the file again to retry.")), 10_000) };
        });
        status.textContent = "Reading the selected plan file for review…";
        cancelButton.disabled = false;
        const result = await Promise.race([
          Promise.resolve().then(() => file.arrayBuffer()).then((buffer) => ({ buffer })), stopped,
        ]);
        if (token !== generation || !result) return false;
        if (experimentEditorSignature(form) !== original || sourceInput.value !== pending.source) {
          throw new Error("The editor changed while the file was being read. Open the file again before replacing the draft.");
        }
        if (!(result.buffer instanceof ArrayBuffer) || result.buffer.byteLength !== size) {
          throw new Error("The plan file size changed during reading.");
        }
        let source;
        try { source = new TextDecoder("utf-8", { fatal: true }).decode(result.buffer); }
        catch { throw new Error("The plan file must contain valid UTF-8 JSON."); }
        return review(source, original);
      } catch (error) {
        return token === generation ? fail(error) : false;
      } finally {
        if (pending?.token === token) {
          clearTimer(pending.timer);
          pending = null;
          cancelButton.disabled = true;
        }
      }
    },
    apply() {
      if (!candidate) return fail(new Error("Review a plan before replacing the draft."));
      if (experimentEditorSignature(form) !== candidate.original || sourceInput.value !== candidate.source) {
        return fail(new Error("The draft or plan text changed. Review the plan again before replacing the draft."));
      }
      const plan = candidate.plan;
      installing = true;
      try {
        replaceExperimentForm(form, plan);
        clearPreview();
        status.textContent = "Plan loaded into the draft. Review the arms and use Create matched-seed experiment to submit it. Existing requests and runs are unchanged.";
        return true;
      } catch (error) { return fail(error); }
      finally { installing = false; }
    },
    async exportDraft() {
      if (exporting) return false;
      exporting = true;
      saveButton.disabled = true;
      try {
        const content = serializeExperimentPlan(readExperimentForm(form));
        await saveDownload({ filename: "scriptbots-experiment-plan.json",
          blob: new Blob([content], { type: "application/json;charset=utf-8" }) });
        status.textContent = "Experiment plan prepared for download. Your browser manages the file save. This action does not submit runs.";
        return true;
      } catch (error) {
        status.textContent = "Plan export unavailable: " + String(error.message || error).slice(0, 512);
        return false;
      } finally {
        exporting = false;
        saveButton.disabled = false;
      }
    },
  });
  planEditors.set(form, api);
  saveButton.addEventListener("click", () => { void api.exportDraft(); });
  previewButton.addEventListener("click", () => api.previewText());
  applyButton.addEventListener("click", () => api.apply());
  cancelButton.addEventListener("click", () => api.cancelRead());
  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (file) void api.loadFile(file);
  });
  return api;
}

function node(document, tag, text) {
  const result = document.createElement(tag);
  if (text !== undefined) result.textContent = String(text);
  return result;
}

function setText(panel, id, value) {
  const target = panel.querySelector("#experiment-" + id);
  if (target) target.textContent = value;
}

function disable(panel, id, disabled) {
  const target = panel.querySelector("#experiment-" + id);
  if (target) target.disabled = disabled;
}

function choices(select, entries, preferred) {
  if (!select) return;
  const previous = preferred === undefined ? select.value : preferred;
  const signature = JSON.stringify(entries);
  if (select.dataset.options !== signature) {
    select.replaceChildren(...entries.map(([value, label]) => {
      const item = node(select.ownerDocument, "option", label);
      item.value = value;
      return item;
    }));
    select.dataset.options = signature;
  }
  select.value = entries.some(([value]) => value === previous) ? previous : (entries[0]?.[0] || "");
}

/** Bind local recovery actions once; selecting a reference never changes the connected owner. */
export function initializeExperimentRecoveryControls(panel, controller) {
  if (!panel) return null;
  if (recoveryControls.has(panel)) return recoveryControls.get(panel);
  const perform = (action) => {
    try {
      setText(panel, "form-error", "");
      return action();
    } catch (error) {
      setText(panel, "form-error", "Request recovery unavailable: " + String(error.message || error).slice(0, 512));
      return false;
    }
  };
  const actions = Object.freeze({
    refresh: () => controller.canRefreshRecovery && perform(() => controller.refreshRecovery()),
    select: (referenceId) => controller.canRefreshRecovery && perform(() => controller.selectRecovery(referenceId)),
    forget: () => controller.canForgetRecovery && perform(() => controller.forgetRecovery()),
  });
  panel.querySelector("#experiment-recovery-refresh")?.addEventListener("click", actions.refresh);
  panel.querySelector("#experiment-recovery-select")?.addEventListener("change", (event) => actions.select(event.target.value));
  panel.querySelector("#experiment-recovery-forget")?.addEventListener("click", actions.forget);
  recoveryControls.set(panel, actions);
  return actions;
}

function renderRecovery(panel, controller) {
  const rows = controller.recoveryReferences ?? [];
  const selected = controller.recoverySelection;
  const entries = [["", rows.length ? "Choose a retained request" : "No unresolved references observed"],
    ...rows.map((row) => [row.referenceId,
      (row.valid ? "Request" : "Invalid reference") + " · session " + row.sessionId + " · " + row.endpoint])];
  choices(panel.querySelector("#experiment-recovery-select"), entries, selected?.referenceId ?? "");
  disable(panel, "recovery-refresh", !controller.canRefreshRecovery);
  disable(panel, "recovery-select", !controller.canRefreshRecovery || rows.length === 0);
  disable(panel, "recovery-forget", !controller.canForgetRecovery);
  let detail = rows.length + " retained reference(s) are visible in this tab. Choose one to inspect its original inputs. Selection does not submit work or change the connected host.";
  let prepared = null;
  if (selected) {
    if (selected.valid && selected.request) {
      // Reuse the actual request bounds before formatting the entire original.
      // No new retry key or scientific state is created by this read.
      try { prepared = prepareExperimentRequest(selected.request); }
      catch { /* An invalid reference is inspectable, never an admitted request. */ }
    }
    detail = "Endpoint: " + selected.endpoint + ". Owner session: " + selected.sessionId + ". ";
    if (prepared) {
      const current = controller.source?.token === selected.endpoint && controller.source?.sessionId === selected.sessionId;
      const retryOriginal = controller.creation?.state === "unconfirmed" && controller.creation.prepared?.body === prepared.body;
      detail += current
        ? retryOriginal
          ? "This reference belongs to the connected owner. Use Retry exact request above to resolve its original admission. "
          : "This reference belongs to the connected owner, but it is not the original currently offered for retry. Review the current admission and any conflicting references before forgetting one. "
        : "This reference belongs to a different endpoint or owner session. Reconnect to that exact owner to retry; a replacement owner cannot receive this original request. ";
      detail += "The retained request does not establish whether the host admitted it. "
        + (selected.possiblySaved ? "A copy may also be retained in tab storage." : "This original is held in page memory.");
    } else {
      detail += "This reference is invalid and cannot be retried. Inspect the host's experiment catalog before explicitly forgetting it.";
    }
  }
  setText(panel, "recovery-detail", detail);
  const target = panel.querySelector("#experiment-recovery-request");
  if (target) {
    const request = prepared?.request;
    // Compact per-arm JSON preserves every override and ordered intervention
    // without multiplying the bounded request size with indentation.
    const text = request ? [
      "Request key: " + request.idempotency_key,
      "Experiment ID: " + (request.experiment_id ?? "Assigned by the host if admitted"),
      "Description: " + JSON.stringify(request.description),
      "Exact seeds: " + request.seeds.join(", "),
      "Horizon: " + request.ticks_per_run + " ticks per run",
      "Maximum simultaneous runs: " + request.max_concurrency,
      ...request.variants.flatMap((arm, index) => [
        "Arm " + (index + 1) + ": " + arm.variant_id + " · " + arm.brain_family,
        "  Initial overrides: " + JSON.stringify(arm.config_overrides),
        "  Ordered changes: " + JSON.stringify(arm.interventions),
      ]),
    ].join("\n") : "";
    if (target.textContent !== text) target.textContent = text;
    target.hidden = !request;
  }
}

function number(value) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "unavailable";
  return String(Number(value.toPrecision(6)));
}

function renderRuns(panel, controller) {
  const target = panel.querySelector("#experiment-runs");
  if (!target) return;
  const rows = controller.visibleRuns || [];
  const signature = JSON.stringify(rows);
  if (target.dataset.rows === signature) return;
  target.dataset.rows = signature;
  target.replaceChildren(...rows.map((run) => {
    const item = node(target.ownerDocument, "li");
    item.append(node(target.ownerDocument, "strong", run.variant_id + " · seed " + run.seed));
    item.append(node(target.ownerDocument, "p", run.brain_family + " · " + run.state + " · target " + run.target_ticks + " ticks"));
    if (run.state === "completed") {
      item.append(node(target.ownerDocument, "p", "Recorded terminal endpoint: " + run.total_ticks + " ticks."));
    }
    const progress = run.checkpoint_progress;
    if (progress?.state === "observed") {
      item.append(node(target.ownerDocument, "p", "Saved checkpoint observed at tick " + progress.tick + " (" + progress.source + ")."));
      item.append(node(target.ownerDocument, "p", "Checkpoint digest: " + progress.checkpoint_digest));
    } else {
      item.append(node(target.ownerDocument, "p", "Saved progress " + (progress?.state || "unavailable") + ": " + (progress?.reason || "No checkpoint observation is available.")));
    }
    if (run.error_reason) item.append(node(target.ownerDocument, "p", "Run failure: " + run.error_reason));
    if (run.final_digest) item.append(node(target.ownerDocument, "p", "Final digest: " + run.final_digest));
    if (run.bundle_path) item.append(node(target.ownerDocument, "p", "Server bundle path: " + run.bundle_path));
    return item;
  }));
}

function renderComparison(panel, comparison) {
  const target = panel.querySelector("#experiment-comparison");
  if (!target) return;
  target.hidden = !comparison;
  if (!comparison) {
    target.replaceChildren();
    delete target.dataset.comparison;
    return;
  }
  const signature = JSON.stringify(comparison);
  if (target.dataset.comparison === signature) return;
  target.dataset.comparison = signature;
  const document = target.ownerDocument;
  const count = comparison.matched_seeds.length;
  const results = [
    node(document, "h4", comparison.challenger_variant + " minus " + comparison.baseline_variant),
    node(document, "p", comparison.metric + " at terminal tick " + comparison.endpoint_tick + " · " + count + " matched seed pair" + (count === 1 ? "" : "s") + "."),
    node(document, "p", "Mean paired difference: " + number(comparison.mean_difference)),
    node(document, "p", "A larger endpoint value is not a fitness verdict. Each distinct seed contributes one terminal pair; ticks are not independent replicates."),
  ];
  if (comparison.descriptive_only) {
    results.push(node(document, "p", "Descriptive only: inferential statistics are unavailable for this comparison."));
  } else {
    results.push(node(document, "p", "95% interval: " + (comparison.ci_95 ? "[" + number(comparison.ci_95[0]) + ", " + number(comparison.ci_95[1]) + "]" : "unavailable")));
    results.push(node(document, "p", "Standardized paired effect: " + number(comparison.standardized_effect)));
    results.push(node(document, "p", "p-value: " + number(comparison.p_value) + " · adjusted p-value (server-reported): " + number(comparison.adjusted_p_value)));
    results.push(node(document, "p", "Server significance flag: " + (comparison.significant === null ? "unavailable" : comparison.significant ? "true" : "false") + ". Separate metric requests do not constitute one jointly corrected analysis."));
  }
  if (comparison.underpowered_reason) results.push(node(document, "p", "Uncertainty: " + comparison.underpowered_reason));
  if (comparison.undefined_effect_reason) results.push(node(document, "p", "Effect limitation: " + comparison.undefined_effect_reason));
  const seeds = node(document, "details");
  seeds.append(node(document, "summary", "Matched decimal seeds"), node(document, "p", comparison.matched_seeds.join(", ")));
  results.push(seeds);
  results.push(node(document, "p", "Observed plan digest: " + comparison.plan_digest + " · status generation " + comparison.status_generation + "."));
  target.replaceChildren(...results);
}

export function experimentFamilyMetrics(panel) {
  return [...(panel.querySelector("#experiment-family-metrics")?.querySelectorAll("[data-experiment-family-metric]") ?? [])]
    .filter((input) => input.checked).map((input) => input.value);
}

function renderFamilyControls(panel, controller, completed) {
  const group = panel.querySelector("#experiment-family-metrics");
  if (group && !group.dataset.initialized) {
    for (const metric of EXPERIMENT_ENDPOINT_METRICS) {
      const label = node(group.ownerDocument, "label");
      const input = node(group.ownerDocument, "input");
      input.type = "checkbox";
      input.value = metric;
      input.dataset.experimentFamilyMetric = metric;
      input.checked = metric === "alive_agents" || metric === "total_food";
      label.append(input, node(group.ownerDocument, "span", metric));
      group.append(label);
    }
    group.dataset.initialized = "true";
  }
  const baseline = panel.querySelector("#experiment-family-baseline");
  choices(baseline, completed);
  disable(panel, "family-baseline", !controller.canCompareFamily);
  for (const input of group?.querySelectorAll("[data-experiment-family-metric]") ?? []) input.disabled = !controller.canCompareFamily;
  const metrics = experimentFamilyMetrics(panel);
  disable(panel, "compare-family", !controller.canCompareFamily || !metrics.length);
  const count = Math.max(0, completed.length - 1) * metrics.length;
  setText(panel, "family-scope", controller.canCompareFamily
    ? "Requested report: " + completed.filter(([id]) => id !== baseline?.value).map(([id]) => id).join(", ")
      + " versus " + baseline?.value + " · " + metrics.length + " endpoint(s) · " + count + " comparisons in one family."
    : controller.busy ? "A host request is pending. The report controls remain fixed until it finishes."
      : "Whole-experiment comparison requires every run to complete in an experiment with two to eight arms.");
}

function renderComparisonFamily(panel, family) {
  const target = panel.querySelector("#experiment-comparison-family");
  if (!target) return;
  target.hidden = !family;
  if (!family) {
    target.replaceChildren();
    delete target.dataset.family;
    return;
  }
  const signature = JSON.stringify(family);
  if (target.dataset.family === signature) return;
  target.dataset.family = signature;
  const document = target.ownerDocument;
  const inferential = family.inference !== null;
  const results = [
    node(document, "h4", "Last observed experiment report · baseline " + family.baseline_variant),
    node(document, "p", family.challenger_variants.length + " challenger(s) × " + family.metrics.length
      + " endpoint(s) · " + family.comparisons.length + " comparisons · tick " + family.endpoint_tick
      + " · " + family.matched_seeds.length + " independent matched seed(s)."),
    node(document, "p", "Differences are challenger minus baseline. Larger endpoint values alone do not establish better fitness. Each seed contributes one terminal observation per arm."),
  ];
  if (inferential) {
    results.push(node(document, "p", "Benjamini–Hochberg correction across all " + family.comparisons.length
      + " comparisons in this report · nominal false-discovery threshold " + number(family.params.alpha)
      + ". Shared controls can make tests dependent. The 95% intervals are individual, not simultaneous. Other report requests form separate correction families."));
    results.push(node(document, "p", "Two-sided " + family.inference.p_value_procedure.replaceAll("_", " ")
      + " · " + family.inference.sign_assignments_evaluated + " sign assignments · percentile bootstrap with "
      + family.params.bootstrap_iterations + " resamples · resampling seed " + family.params.resampling_seed + "."));
    results.push(node(document, "p", "The sign-flip procedure assumes independent seed differences symmetric about zero under the null; matching seeds alone does not establish that assumption."));
  } else results.push(node(document, "p", "Descriptive only: one independent seed cannot support confidence intervals or significance claims."));
  const table = node(document, "table");
  table.setAttribute("aria-label", "Observed matched-seed experiment comparisons");
  const header = node(document, "tr");
  const columns = ["Challenger", "Endpoint", "Mean difference"];
  if (inferential) columns.push("95% interval", "Paired effect", "Raw p", "Adjusted p", "Server decision");
  for (const title of columns) {
    const cell = node(document, "th", title);
    cell.setAttribute("scope", "col");
    header.append(cell);
  }
  const head = node(document, "thead");
  head.append(header);
  const body = node(document, "tbody");
  const limitations = [];
  for (const comparison of family.comparisons) {
    const row = node(document, "tr");
    const values = [comparison.challenger_variant, comparison.metric, number(comparison.mean_difference)];
    if (inferential) values.push(comparison.ci_95 ? "[" + comparison.ci_95.map(number).join(", ") + "]" : "unavailable",
      number(comparison.standardized_effect), number(comparison.p_value), number(comparison.adjusted_p_value),
      comparison.significant ? "Flagged at declared level" : "Not flagged at declared level");
    for (const value of values) row.append(node(document, "td", value));
    body.append(row);
    const reasons = [comparison.underpowered_reason, comparison.undefined_effect_reason].filter(Boolean);
    if (reasons.length) limitations.push(node(document, "li", comparison.challenger_variant + " / " + comparison.metric + ": " + reasons.join("; ")));
  }
  table.append(head, body);
  const viewport = node(document, "div");
  viewport.className = "experiment-family-table";
  viewport.tabIndex = 0;
  viewport.setAttribute("role", "region");
  viewport.setAttribute("aria-label", "Scrollable experiment report table");
  viewport.append(table);
  results.push(viewport);
  if (limitations.length) {
    const notes = node(document, "details");
    const list = node(document, "ul");
    list.append(...limitations);
    notes.append(node(document, "summary", "Uncertainty and unavailable effects"), list);
    results.push(notes);
  }
  const seeds = node(document, "details");
  seeds.append(node(document, "summary", "Exact matched seed cohort"), node(document, "p", family.matched_seeds.join(", ")));
  results.push(seeds, node(document, "p", "Observed plan digest: " + family.plan_digest
    + " · status generation " + family.status_generation + ". Export browser observations to retain this complete report."));
  target.replaceChildren(...results);
}

export function renderExperimentLab(panel, controller) {
  if (!panel) return;
  const selected = controller.selected;
  const page = controller.page;
  setText(panel, "source", controller.enabled && controller.source
    ? "Connected host session " + controller.source.sessionId + "."
    : "Experiment controls are inactive. Connect a remote host, wait for its frame, and open this panel. Retained observations remain visible.");
  setText(panel, "notice", controller.notice || "Create independent worlds with the same seed set, or open a retained experiment.");
  const entries = (page?.items || []).map((item) => [item.experiment_id, item.experiment_id + " · " + item.status + " · " + item.completed_runs + "/" + item.total_runs + " complete"]);
  if (selected && !entries.some(([id]) => id === selected.experiment_id)) {
    entries.unshift([selected.experiment_id, selected.experiment_id + " · selected (outside this catalog page)"]);
  }
  if (!entries.length) entries.push(["", "No retained experiments observed"]);
  else if (!selected) entries.unshift(["", "Choose a retained experiment"]);
  choices(panel.querySelector("#experiment-select"), entries, selected?.experiment_id || "");
  disable(panel, "select", !controller.canSelect);
  setText(panel, "catalog-detail", page
    ? "Catalog page: " + page.items.length + " observed of " + page.total + " retained experiments; offset " + page.offset + "."
    : "Refresh to observe the retained experiment catalog.");
  const capacity = page?.execution_capacity;
  setText(panel, "capacity", capacity
    ? "Host reservations: " + capacity.reserved_run_slots + "/" + capacity.max_run_slots + " run slots; " + capacity.reserved_grid_cells + "/" + capacity.max_grid_cells + " grid cells; " + capacity.reserved_batches + " batches."
    : "Host capacity has not been observed.");
  const creation = controller.creation;
  const admissionText = {
    pending: "Admission is pending. The exact submitted request is retained.",
    unconfirmed: "Admission is unconfirmed. Use Retry exact request to resolve this same request; it does not invent a new request.",
    refused: "The host refused admission. Review the reported reason before creating another request.",
    observed: "The host admission was observed" + (creation?.experimentId ? " for " + creation.experimentId : "") + ".",
  };
  const admission = creation ? (admissionText[creation.state] || "Admission state unavailable.") : "No current request for this owner.";
  setText(panel, "admission", [admission, controller.recoveryWarning].filter(Boolean).join(" "));
  renderRecovery(panel, controller);
  setText(panel, "status", selected
    ? selected.experiment_id + " · " + selected.status + " · " + selected.completed_runs + "/" + selected.total_runs + " complete · " + selected.failed_runs + " failed · generation " + selected.generation + "."
    : "Choose or create an experiment to observe its runs.");
  setText(panel, "batch-error", selected?.error_reason ? "Batch failure: " + selected.error_reason : "");
  setText(panel, "run-page", selected
    ? "Run page " + (controller.runPageIndex + 1) + " of " + controller.totalRunPages + " · at most 16 runs shown."
    : "No run page selected.");
  for (const [id, allowed] of [
    ["catalog-refresh", controller.canOperate], ["catalog-first", controller.canOperate && !!page && page.offset > 0],
    ["catalog-next", controller.canOperate && !!page?.has_more], ["launch", controller.canLaunch],
    ["retry", controller.canRetry], ["forget", controller.canForget], ["refresh", controller.canOperate && !!selected],
    ["cancel", controller.canCancel], ["resume", controller.canResume], ["compare", controller.canCompare],
    ["retry-failed", controller.canRetryFailed],
    ["artifact-run", controller.canOperate && controller.completedRuns.length > 0],
    ["artifacts-load", controller.canReadArtifacts], ["artifact-select", controller.canDownloadBundle],
    ["artifact-download", controller.canDownloadArtifact], ["bundle-download", controller.canDownloadBundle],
    ["run-previous", !!selected && controller.runPageIndex > 0],
    ["run-next", !!selected && controller.runPageIndex + 1 < controller.totalRunPages],
    ["export", !!selected || !!controller.comparison || !!controller.comparisonFamily],
  ]) disable(panel, id, !allowed);
  renderRuns(panel, controller);
  choices(panel.querySelector("#experiment-artifact-run"), controller.completedRuns.length
    ? controller.completedRuns.map((run) => [run.run_id, run.variant_id + " · seed " + run.seed])
    : [["", "No completed runs observed"]], controller.artifactRunId || "");
  const inventory = controller.runArtifacts;
  choices(panel.querySelector("#experiment-artifact-select"), inventory
    ? inventory.artifacts.map((artifact) => [artifact.artifact_id,
      experimentRunArtifactPath(artifact, inventory) + " · " + artifact.byte_size + " bytes"])
    : [["", "Load a completed run's files"]], controller.selectedArtifact?.artifact_id || "");
  setText(panel, "artifact-summary", inventory
    ? inventory.artifacts.length + " verified host files · " + inventory.total_bytes + " bytes · plan "
      + inventory.plan_digest + " · endpoint digest " + inventory.run.final_digest + "."
    : "Choose a completed run and load its files. Other runs may still be running or failed.");
  const artifact = controller.selectedArtifact;
  setText(panel, "artifact-detail", artifact
    ? experimentRunArtifactPath(artifact, inventory) + " · SHA-256 " + artifact.checksum_sha256
      + " · BLAKE3 " + artifact.checksum_blake3 + "." : "");
  const cohorts = new Map();
  for (const run of selected?.runs || []) {
    const prior = cohorts.get(run.variant_id);
    cohorts.set(run.variant_id, (prior === undefined || prior) && run.state === "completed");
  }
  const completed = [...cohorts].filter(([, ready]) => ready).map(([id]) => [id, id]);
  const baseline = panel.querySelector("#experiment-compare-baseline");
  const challenger = panel.querySelector("#experiment-compare-challenger");
  const oldChallenger = challenger?.value;
  choices(baseline, completed);
  choices(challenger, completed);
  if (challenger && !completed.some(([id]) => id === oldChallenger)) {
    challenger.value = completed.find(([id]) => id !== baseline?.value)?.[0] || completed[0]?.[0] || "";
  }
  choices(panel.querySelector("#experiment-metric"), EXPERIMENT_ENDPOINT_METRICS.map((metric) => [metric, metric]));
  for (const id of ["compare-baseline", "compare-challenger", "metric"]) disable(panel, id, !controller.canCompare);
  renderComparison(panel, controller.comparison);
  renderFamilyControls(panel, controller, completed);
  renderComparisonFamily(panel, controller.comparisonFamily);
}

/** Browser observations are useful provenance, but are not the host's audited run bundle. */
export function experimentObservationExport(controller) {
  if (!controller.selected && !controller.comparison && !controller.comparisonFamily) throw new Error("Observe an experiment before exporting.");
  const admitted = controller.creation?.state === "observed"
    && controller.creation.experimentId === controller.selected?.experiment_id;
  const payload = {
    schema: "scriptbots.browser-experiment-observation.v1",
    scope: "Browser-observed request, status, paired comparison, and complete comparison family; this is not a server run bundle.",
    source_session_id: controller.source?.sessionId || null,
    request_json: admitted ? controller.creation.prepared.body : null,
    request_context: admitted
      ? "Exact request admitted for the selected experiment."
      : "No matching admitted request is retained; the selected plan cannot be reconstructed from these observations.",
    admission_state: admitted ? controller.creation.state : null,
    status: controller.selected || null,
    comparison: controller.comparison || null,
    comparison_family: controller.comparisonFamily || null,
    seed_encoding: "Status and comparison seeds are decimal strings; request_json preserves exact numeric JSON seed tokens.",
  };
  const content = JSON.stringify(payload, null, 2) + "\n";
  const blob = new Blob([content], { type: "application/json;charset=utf-8" });
  if (blob.size > 2 * 1024 * 1024) throw new Error("Observed export exceeds the 2 MiB browser export limit.");
  return { filename: "scriptbots-experiment-observation.json", blob };
}
