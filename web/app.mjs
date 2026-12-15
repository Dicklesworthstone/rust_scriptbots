import * as THREE from "./assets/engine.mjs";
import { buildTerrain, noise } from "./lib/terrain.mjs";
import { meadowCamera } from "./lib/camera.mjs";
import { creatureLayer } from "./lib/creatures.mjs";
import { workbench } from "./lib/workbench.mjs";
import { recentReplay } from "./lib/replay.mjs";
import { desktopTerrain, loadDesktopScene } from "./lib/native-scene.mjs";
import { linkFromHash } from "./lib/share.mjs";
import { startupPreset } from "./assets/presets/catalog.mjs";

const byId = (id) => document.getElementById(id);
const canvas = byId("scene");
const viewport = byId("viewport");
const field = byId("field");
const message = byId("scene-message");
const status = byId("status");
const run = byId("run");
const speed = byId("speed");
const fastForwardButton = byId("fast-forward");
const fastForwardMessage = byId("fast-forward-message");
const specimen = byId("specimen");
const viewButtons = ["perspective", "iso", "overhead", "frame"];
const controls = [run, byId("step"), speed, byId("reset"), fastForwardButton, byId("camera-menu"), ...viewButtons.map(byId)];
const scene = new THREE.Scene();
const sun = new THREE.DirectionalLight("#ffffff");
const sky = new THREE.HemisphereLight("#edf1e5", "#a29c83");
const daylightHorizon = new THREE.Color().setRGB(.58, .68, .74, THREE.SRGBColorSpace);
const nightHorizon = new THREE.Color().setRGB(.16, .21, .30, THREE.SRGBColorSpace);
const orthographicSky = new THREE.Color();
const sunOffset = new THREE.Vector3(-50, 75, 37.5);
const sunAxis = sunOffset.clone().normalize();
const shadowRight = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), sunAxis).normalize();
const shadowUp = new THREE.Vector3().crossVectors(sunAxis, shadowRight);
const shadowFocus = new THREE.Vector3();
const FIELD_SHADOW_HALF_WIDTH = 96;
const FIELD_SHADOW_HALF_HEIGHT = 69;
const CLOSE_SHADOW_HALF_SPAN = 14;
const projected = new THREE.Vector3();
const tickFormat = new Intl.NumberFormat();
const requests = new Map();
const reviews = new Map();
const desktopDisplay = matchMedia("(min-width: 960px) and (pointer: fine)");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const replay = recentReplay(document.querySelector(".dock"), {
  onChange: replayChanged,
  onLocate(position, uid) {
    select(uid ?? null);
    if (uid == null) cameraControls.visit(...position, { event: true });
    clearPreset();
    viewRevision++;
  },
  seekCheckpoint: (sourceId, tick) => reviewRequest("seek-checkpoint", { sourceId, tick }),
  closeCheckpoint,
  closeNativeReview: () => desk.closeNativeReview(),
  closeNativeLive: (sourceId) => desk.stopNativeLive(sourceId),
  openNativeLab: () => desk.show("lab", true),
});

let worker;
let renderer;
let skyRadiance;
let visualAssets;
let frameWork;
let paintChecks = 0;
let terrain;
let creatures;
let cameraControls;
let worldGroup;
let liveTerrain;
let mountedTerrain;
let desktopKey;
let creatureRadius;
let latest;
let pending;
let nextRequest = 0;
let nextReview = 0;
let nextCheckpoint = 0;
let selection = null;
let following = false;
let compactSpecimen = false;
let ready = false;
let failed = false;
let dirty = true;
let animate = false;
let layout = false;
let worldVisible = true;
let viewportVisible = true;
let presentation;
let fastForward = false;
let requestedFastForward = null;
let creaturesNeedRefresh = false;
let censusAt = -Infinity;
const populationPulse = [];
let cssWidth = 0;
let cssHeight = 0;
let pixelRatio = 0;
let viewRevision = 0;
let submittedViewRevision = 0;
let sceneTick;
let presentedTick;
let lightDay;
let lightAmbient;
let compactDrawMs = 0;
let compactDraws = 0;
let smoothCompact = false;

function presentationMode() {
  if (fastForward || replay.current || !worldVisible || !viewportVisible || document.hidden) return "quiet";
  if (desktopDisplay.matches) return navigator.hardwareConcurrency >= 8 ? "fast" : "normal";
  return smoothCompact ? "balanced" : "normal";
}

function syncPresentation() {
  if (!ready || failed) return;
  const mode = presentationMode();
  if (mode === presentation) return;
  presentation = mode;
  worker.postMessage({ type: "presentation", mode });
}

function measureCompactDraw(ms) {
  if (desktopDisplay.matches || latest.playback.paused || replay.current) return;
  compactDrawMs = compactDraws ? compactDrawMs * .8 + ms * .2 : ms;
  if (++compactDraws < 8) return;
  // Leave headroom for UI and input in a 33 ms period, with hysteresis under load.
  const smooth = compactDrawMs < (smoothCompact ? 30 : 24);
  if (smooth === smoothCompact) return;
  smoothCompact = smooth;
  compactDraws = 0;
  syncPresentation();
}

function setStatus(text, tone) {
  const label = status.lastChild;
  if (label.textContent !== ` ${text}`) label.textContent = ` ${text}`;
  status.dataset.tone = tone;
}

function fail(error) {
  if (failed) return;
  failed = true;
  replay.clear();
  desk.inspectionSource(null);
  field.removeAttribute("data-replaying");
  field.removeAttribute("data-native-review");
  field.removeAttribute("data-native-live");
  worker?.terminate();
  for (const { reject } of requests.values()) reject(error);
  requests.clear();
  for (const { reject } of reviews.values()) reject(error);
  reviews.clear();
  desk.show("world");
  desk.enable(false);
  controls.forEach((control) => { control.disabled = true; });
  syncPlaybackControls();
  byId("follow-oldest").disabled = true;
  setStatus("Field unavailable", "error");
  byId("scene-title").textContent = "Meadow couldn’t start";
  byId("scene-detail").textContent = error.message || String(error);
  fastForwardMessage.hidden = true;
  message.hidden = false;
  console.error(error);
}

function showNotice(text, retryDownload = false) {
  byId("field-notice-text").textContent = text;
  byId("field-notice-retry").hidden = !retryDownload;
  byId("field-notice").hidden = !text;
}

function command(type, params) {
  if (replay.native) return;
  worker.postMessage({ type, ...params, worldId: latest.world.id });
}

function request(action, params, transfer = [], worldId = latest?.world.id, { signal, timeoutMs } = {}) {
  if (failed || !ready) return Promise.reject(new Error("The simulation is not available."));
  if (signal?.aborted) return Promise.reject(new DOMException("The local owner request was cancelled.", "AbortError"));
  if (timeoutMs !== undefined && (!Number.isSafeInteger(timeoutMs) || timeoutMs <= 0 || timeoutMs > 2_147_483_647)) {
    return Promise.reject(new Error("The local owner request deadline is invalid."));
  }
  const deadline = timeoutMs === undefined ? null : performance.now() + timeoutMs;
  if (deadline !== null && !Number.isFinite(deadline)) return Promise.reject(new Error("The local owner request clock is unavailable."));
  if (replay.native && ["pauseRules", "intervene", "restore", "scenario", "fork", "openLink"].includes(action)) {
    return Promise.reject(new Error("Return to the local live field before changing its simulation."));
  }
  return new Promise((resolve, reject) => {
    const id = ++nextRequest;
    let timer;
    let settled = false;
    const timeoutError = () => new DOMException("The local owner did not reply before the request deadline.", "TimeoutError");
    const finish = (callback, value) => {
      if (settled) return;
      // Message events may run before an overdue timer after an event-loop
      // stall. The deadline also bounds successful reply acknowledgement.
      if (callback === resolve && deadline !== null && performance.now() >= deadline) {
        callback = reject;
        value = timeoutError();
      }
      settled = true;
      requests.delete(id);
      if (timer !== undefined) clearTimeout(timer);
      signal?.removeEventListener("abort", cancel);
      callback(value);
    };
    const cancel = () => finish(reject, new DOMException("The local owner request was cancelled.", "AbortError"));
    requests.set(id, { resolve: (value) => finish(resolve, value), reject: (error) => finish(reject, error), worldId });
    signal?.addEventListener("abort", cancel, { once: true });
    if (timeoutMs !== undefined) timer = setTimeout(() => {
      // This only retires the waiter. Encoding already running in the worker
      // cannot be interrupted; its eventual reply has no live request entry.
      finish(reject, timeoutError());
    }, timeoutMs);
    if (signal?.aborted) { cancel(); return; }
    try { worker.postMessage({ type: "request", id, action, worldId, ...params }, transfer); }
    catch (error) { finish(reject, error); }
  });
}

function reviewRequest(type, params) {
  return new Promise((resolve, reject) => {
    const reviewId = ++nextReview;
    reviews.set(reviewId, { resolve, reject });
    try { studyWorker.postMessage({ type, reviewId, ...params }); }
    catch (error) {
      reviews.delete(reviewId);
      reject(error);
    }
  });
}

function closeCheckpoint(sourceId) {
  studyWorker.postMessage({ type: "close-checkpoint", sourceId });
}

async function reviewCheckpoint(file, scientific, label, worldId, study, signal) {
  const id = ++nextCheckpoint;
  const close = () => closeCheckpoint(id);
  if (signal?.aborted) return;
  signal?.addEventListener("abort", close, { once: true });
  try {
    const result = await reviewRequest("open-checkpoint", { sourceId: id, file, scientific, study });
    if (failed || signal?.aborted || id !== nextCheckpoint || (!study && latest.world.id !== worldId)
        || field.dataset.panel !== "lab" || replay.native) {
      close();
      return;
    }
    // Switching panels retires pending Lab work. This verified frame is now accepted.
    signal?.removeEventListener("abort", close);
    desk.show("world", true);
    replay.openCheckpoint({ ...result, id }, label);
  } finally { signal?.removeEventListener("abort", close); }
}

function configureScene() {
  // Bake one sky for the backdrop and FrankenThreeD's filtered reflections.
  const width = 128;
  const height = 64;
  const pixels = new Uint16Array(width * height * 4);
  const zenith = new THREE.Color().setRGB(.25, .43, .63, THREE.SRGBColorSpace);
  const cloud = new THREE.Color().setRGB(.90, .93, .96, THREE.SRGBColorSpace);
  const sunHaze = new THREE.Color().setRGB(.91, .82, .67, THREE.SRGBColorSpace);
  const ground = daylightHorizon.clone().multiply(new THREE.Color(.22, .19, .13));
  const skyColor = new THREE.Color();
  const band = new THREE.Color();
  const half = THREE.DataUtils.toHalfFloat;
  const smoothstep = THREE.MathUtils.smoothstep;
  for (let row = 0; row < height; row++) {
    const elevation = Math.PI * ((row + .5) / height - .5);
    const up = Math.sin(elevation);
    const horizontal = Math.cos(elevation);
    if (up >= 0) band.copy(daylightHorizon).lerp(zenith, Math.sqrt(up) * .8);
    else band.copy(daylightHorizon).lerp(ground, -up);
    for (let column = 0; column < width; column++) {
      skyColor.copy(band);
      if (up > 0) {
        const azimuth = 2 * Math.PI * ((column + .5) / width - .5);
        const x = Math.cos(azimuth) * horizontal;
        const z = Math.sin(azimuth) * horizontal;
        const sunward = Math.max(0, x * sunAxis.x + up * sunAxis.y + z * sunAxis.z);
        const u = 6 * x / (.52 + up);
        const v = 3 * z / (.52 + up);
        const cover = noise(u + 14, v + 7) * .68 + noise(u * 2.7 - 9, v * 3.1 + 22) * .32;
        skyColor.lerp(cloud, smoothstep(cover, .42, .67) * smoothstep(up, .002, .065) * .83);
        skyColor.lerp(sunHaze, sunward ** 6 * .23);
      }
      const offset = 4 * (row * width + column);
      pixels[offset] = half(skyColor.r);
      pixels[offset + 1] = half(skyColor.g);
      pixels[offset + 2] = half(skyColor.b);
      pixels[offset + 3] = half(1);
    }
  }
  const backdrop = new THREE.DataTexture(pixels, width, height, THREE.RGBAFormat, THREE.HalfFloatType);
  backdrop.mapping = THREE.EquirectangularReflectionMapping;
  backdrop.colorSpace = THREE.LinearSRGBColorSpace;
  backdrop.magFilter = backdrop.minFilter = THREE.LinearFilter;
  backdrop.needsUpdate = true;
  skyRadiance = backdrop;
  scene.fog = new THREE.FogExp2(daylightHorizon, .0018);
  illuminateMeadow();
  sun.position.copy(sunOffset);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1536, 1536);
  const shadowCamera = sun.shadow.camera;
  shadowCamera.left = -FIELD_SHADOW_HALF_WIDTH;
  shadowCamera.right = FIELD_SHADOW_HALF_WIDTH;
  shadowCamera.top = FIELD_SHADOW_HALF_HEIGHT;
  shadowCamera.bottom = -FIELD_SHADOW_HALF_HEIGHT;
  shadowCamera.far = 220;
  sun.shadow.normalBias = .067;
  sun.shadow.bias = -.00016;
  shadowCamera.updateProjectionMatrix();
  scene.add(sky, sun, sun.target);
}

function illuminateMeadow(cues) {
  const day = cues?.daylight ?? 1;
  const ambient = cues?.ambient ?? 1;
  if (day === lightDay && ambient === lightAmbient) return;
  lightDay = day;
  lightAmbient = ambient;
  // Hold terrain detail in shade while the sun still shapes the slopes.
  sun.intensity = 3.38 * (.18 + .82 * day);
  sky.intensity = 3.9 * ambient;
  illuminateReflections(ambient);
  scene.backgroundIntensity = .20 + .80 * day;
  scene.fog.color.copy(nightHorizon).lerp(daylightHorizon, day);
  orthographicSky.copy(scene.fog.color);
}

function illuminateReflections(ambient) {
  // The rough terrain and grass already receive diffuse light. Reserve the
  // filtered sky lookup for the surfaces with a visible reflection.
  const intensity = .65 * ambient;
  creatures?.setReflectionIntensity(intensity);
  if (terrain?.waterMaterial) terrain.waterMaterial.envMapIntensity = intensity;
}

function renderMeadow(camera) {
  // Advance from the presented world tick, including replay seeks. A paused
  // world keeps the same surface when the camera moves.
  if (terrain?.waterPhase) {
    terrain.waterPhase.value = reducedMotion.matches || !sceneTick ? 0
      : Number(BigInt(sceneTick) % 4096n) * (2 * Math.PI / 4096);
  }
  // An orthographic view has parallel rays and needs only a solid sky color.
  const orthographic = camera.isOrthographicCamera;
  scene.background = orthographic ? orthographicSky : skyRadiance;
  scene.fog.density = orthographic ? .0009 : .0018;
  return renderer.renderAsync(scene, camera);
}

function aimShadows() {
  const { camera, focus } = cameraControls;
  const shadowCamera = sun.shadow.camera;
  // Reuse the same map and caster pass. A following creature is only a few
  // texels wide when the map covers the entire field. Leave room between the
  // zoom transitions so small follow corrections cannot switch them back.
  const wasClose = shadowCamera.right === CLOSE_SHADOW_HALF_SPAN;
  const maxRange = wasClose ? 20 : 14;
  const close = camera.isPerspectiveCamera && camera.position.distanceToSquared(focus) < maxRange ** 2;
  if (close !== wasClose) {
    const width = close ? CLOSE_SHADOW_HALF_SPAN : FIELD_SHADOW_HALF_WIDTH;
    const height = close ? CLOSE_SHADOW_HALF_SPAN : FIELD_SHADOW_HALF_HEIGHT;
    shadowCamera.left = -width;
    shadowCamera.right = width;
    shadowCamera.bottom = -height;
    shadowCamera.top = height;
    shadowCamera.updateProjectionMatrix();
    sun.shadow.normalBias = close ? .010 : .067;
    sun.shadow.bias = close ? -.000032 : -.00016;
  }
  if (close) {
    // Keep world points on the same light-space texels as the focus moves.
    const texel = CLOSE_SHADOW_HALF_SPAN * 2 / sun.shadow.mapSize.x;
    const snapped = (axis) => Math.round(focus.dot(axis) / texel) * texel;
    shadowFocus.copy(shadowRight).multiplyScalar(snapped(shadowRight))
      .addScaledVector(shadowUp, snapped(shadowUp)).addScaledVector(sunAxis, snapped(sunAxis));
  } else if (wasClose) {
    shadowFocus.set(0, 0, 0);
  } else {
    return;
  }
  sun.target.position.copy(shadowFocus);
  sun.position.copy(shadowFocus).add(sunOffset);
}

function resized() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if ((fastForward && !replay.checkpoint) || !worldVisible || !width || !height || !cameraControls) return;
  // Keep the attachment budget bounded even on high-DPI external displays.
  const ratio = Math.min(devicePixelRatio, 1.5, Math.sqrt(2100000 / (width * height)));
  if (width === cssWidth && height === cssHeight && ratio === pixelRatio) return;
  compactDraws = 0;
  smoothCompact = false;
  syncPresentation();
  cssWidth = width;
  cssHeight = height;
  pixelRatio = ratio;
  renderer.setDrawingBufferSize(width, height, ratio);
  cameraControls.resize(width / height);
  layout = dirty = true;
}

let pauseRulesRevision;
let pauseRulesSource;
let nativeRuleDraft = null;
let nativeRulesEdited = false;
let pendingPauseRules = null;
let appliedLocalRules;

function syncPlaybackControls() {
  const native = replay.native;
  const available = ready && !failed;
  const disabled = !available || Boolean(native);
  const liveNative = native?.mode === "live";
  const nativeControls = available && liveNative ? desk.livePlayback() : null;
  const stopped = liveNative ? native.frame.playback.paused || native.frame.playback.speedMultiplier === 0
    : latest?.playback.paused ?? true;
  const label = stopped || (replay.current && !liveNative) ? "Run" : "Pause";
  if (run.textContent !== label) run.textContent = label;
  run.title = liveNative ? label + " native world (Space)"
    : native ? "Return to the local live field to use playback controls"
    : replay.current ? "Return to the live field and run" : "Space";
  run.disabled = disabled && !nativeControls?.enabled;
  const step = byId("step");
  step.disabled = disabled && !(nativeControls?.enabled && stopped);
  step.title = liveNative ? "Advance the stopped native world by one tick" : "";
  byId("reset").disabled = disabled;
  speed.disabled = disabled || fastForward;
  fastForwardButton.disabled = disabled || requestedFastForward !== null;
  const notice = native ? [nativeControls?.pauseReason, nativeControls?.message].filter(Boolean).join(" ")
    : latest?.autoPauseReason;
  const pauseReason = byId("pause-reason");
  if (pauseReason.textContent !== (notice ?? "")) pauseReason.textContent = notice ?? "";
  pauseReason.hidden = !notice;
  const source = native ? "native:" + (native.sourceId ?? "review") : "local:" + latest?.world.id;
  const draft = nativeControls?.ruleSource;
  const rules = native ? draft?.rules : latest?.pauseRules;
  const revision = native ? draft?.configRevision : latest?.identity.configRevision;
  const staleDraft = source === pauseRulesSource && nativeRulesEdited && draft && revision !== pauseRulesRevision;
  if (source !== pauseRulesSource || (rules && revision !== pauseRulesRevision && !staleDraft)) {
    // The worker reply and presentation of its new revision are independent.
    // A matching local publication must not erase its own acknowledgement.
    if (native || source !== pauseRulesSource || !rules || !appliedLocalRules
        || !Object.entries(appliedLocalRules).every(([key, value]) => (rules[key] ?? null) === value)) {
      appliedLocalRules = undefined;
      byId("pause-rules-result").textContent = "";
    }
    nativeRulesEdited = false;
    pauseRulesSource = source;
    pauseRulesRevision = revision;
    nativeRuleDraft = draft ?? null;
    byId("pause-spike").checked = rules?.auto_pause_on_spike_hit ?? false;
    byId("pause-age").value = rules?.auto_pause_age_above ?? "";
    byId("pause-population").value = rules?.auto_pause_population_below ?? "";
  }
  byId("reload-native-pause-rules").hidden = !staleDraft;
  if (staleDraft) byId("pause-rules-result").textContent = "The native configuration changed while you were editing. Reload its current rules to continue.";
  const canEdit = available && Boolean(rules) && !staleDraft
    && (native ? nativeControls?.enabled : pendingPauseRules !== latest.world.id);
  for (const id of ["pause-spike", "pause-age", "pause-population", "apply-pause-rules"]) {
    byId(id).disabled = !canEdit;
  }
}

function reportChanges({ identity, snapshot, playback, world }) {
  const native = replay.native;
  const liveNative = native?.mode === "live";
  const shown = native?.frame ?? { identity, snapshot };
  syncPlaybackControls();
  field.dataset.tick = shown.identity.tick;
  field.dataset.publication = shown.identity.publicationRevision;
  const sourceKey = liveNative ? native.sourceId : native?.preview.checkpoint.checkpoint_id;
  field.dataset.world = native ? "native:" + shown.identity.sessionId + ":" + sourceKey : world.id;
  byId("field-title").textContent = liveNative ? "Native live World" : native ? "Native checkpoint · Read only" : world.label;
  byId("seed-label").hidden = Boolean(native) || world.seed == null;
  byId("seed").textContent = world.seed ?? "";
  byId("tick").textContent = tickFormat.format(BigInt(shown.identity.tick));
  byId("population").textContent = tickFormat.format(shown.snapshot.agents.length);
  byId("births").textContent = tickFormat.format(shown.snapshot.summary.births);
  byId("deaths").textContent = tickFormat.format(shown.snapshot.summary.deaths);
  const nativeStatus = liveNative ? (shown.playback.paused ? "Native owner paused" : "Native owner · " + shown.playback.speedMultiplier + "×")
    : "Native review · Read only";
  setStatus(native ? nativeStatus : playback.paused ? "Paused" : fastForward ? "Fast-forward · 32×" : "Running locally",
    native ? (liveNative && !shown.playback.paused && shown.playback.speedMultiplier > 0 ? "live" : "idle") : playback.paused ? "idle" : "live");
  if (fastForward) {
    const generation = snapshot.agents.reduce((highest, agent) => Math.max(highest, agent.generation), 0);
    byId("fast-forward-generation").textContent = snapshot.agents.length
      ? "Highest living generation " + tickFormat.format(generation) : "No living creatures";
  }
  if (populationPulse.at(-1)?.tick !== identity.tick) {
    populationPulse.push({ tick: identity.tick, living: snapshot.agents.length });
    if (populationPulse.length > 32) populationPulse.shift();
  }
}

function showCreature(agent) {
  specimen.hidden = !agent;
  byId("specimen-empty").hidden = Boolean(agent);
  const follow = byId("follow");
  follow.disabled = !agent;
  const state = following ? "Selected" : "Off";
  byId("follow-label").textContent = ": " + state;
  follow.setAttribute("aria-label", "Follow: " + state);
  follow.setAttribute("aria-pressed", String(following));
  if (!agent) return;
  byId("creature-title").textContent = `Creature ${agent.uid}`;
  const diet = agent.herbivoreTendency;
  byId("diet").textContent = diet > .67 ? "Grazer" : diet < .33 ? "Hunter" : "Generalist";
  fillMeter("health", agent.health);
  fillMeter("energy", agent.energy);
  byId("generation").textContent = agent.generation;
  byId("age").textContent = tickFormat.format(agent.age);
  byId("velocity").textContent = Math.hypot(...agent.velocity).toFixed(2);
  byId("position").textContent = agent.position.map((coordinate) => tickFormat.format(Math.round(coordinate))).join(", ");
  const mark = byId("map-marker");
  const world = (replay.current ?? latest).snapshot.world;
  mark.style.left = (100 * agent.position[0] / world.width) + "%";
  mark.style.top = (100 * agent.position[1] / world.height) + "%";
  mark.style.rotate = agent.heading + "rad";
}

function showDietMix(now) {
  if (selection !== null || now - censusAt < 250) return;
  censusAt = now;
  const agents = latest.snapshot.agents;
  const diets = [0, 0, 0];
  for (const { herbivoreTendency: diet } of agents) {
    diets[diet < 1 / 3 ? 0 : diet > 2 / 3 ? 2 : 1]++;
  }
  const track = document.querySelector(".diet-track");
  ["diet-hunters", "diet-generalists", "diet-grazers"].forEach((id, index) => {
    track.children[index].style.flexGrow = diets[index];
    byId(id).textContent = tickFormat.format(diets[index]);
  });
  // brainKey indexes the open world's brain families, which a single-family world narrows to one.
  const families = latest.world.families ?? [];
  const brains = { mlp: 0, dwraon: 0, assembly: 0 };
  for (const { brainKey } of agents) {
    const family = families[brainKey];
    if (Object.hasOwn(brains, family)) brains[family]++;
  }
  const brainTrack = document.querySelector(".brain-census .diet-track");
  Object.entries(brains).forEach(([family, living], index) => {
    brainTrack.children[index].style.flexGrow = living;
    byId("brains-" + family).textContent = tickFormat.format(living);
  });
  const pulse = byId("population-pulse");
  const peak = Math.max(1, ...populationPulse.map(({ living }) => living));
  while (pulse.children.length < populationPulse.length) pulse.append(document.createElement("span"));
  while (pulse.children.length > populationPulse.length) pulse.lastChild.remove();
  populationPulse.forEach(({ tick, living }, index) => {
    const bar = pulse.children[index];
    bar.style.height = Math.max(2, 100 * living / peak) + "%";
    bar.title = "Tick " + tick + " · " + living + " living";
  });
  pulse.setAttribute("aria-label", "Living population over " + populationPulse.length + " recent samples. Peak " + peak);
  byId("follow-oldest").disabled = !ready || !agents.length;
}

function fillMeter(id, value) {
  byId(id).value = value;
  byId(`${id}-value`).textContent = value.toFixed(2);
}

function syncSpecimen() {
  const inspectable = replay.native?.mode === "live" || (!fastForward && !replay.current);
  desk.setSpecimen(selection,
    inspectable && (!compactSpecimen || specimen.dataset.expanded === "true"));
}

function expandSpecimen(expanded) {
  specimen.dataset.expanded = String(expanded);
  const button = byId("specimen-expand");
  button.setAttribute("aria-expanded", String(expanded));
  button.textContent = expanded ? "Less" : "Details";
  syncSpecimen();
}

function findAgent(uid) {
  return (replay.current ?? latest).snapshot.agents.find((agent) => agent.uid === uid);
}

function select(uid) {
  cameraControls.stopFollowing();
  const agent = uid == null ? undefined : findAgent(uid);
  const nextSelection = agent?.uid ?? null;
  const changed = nextSelection !== selection;
  selection = nextSelection;
  following = Boolean(agent);
  showCreature(agent);
  if (changed) expandSpecimen(false);
  if (!agent && latest && !replay.current) {
    censusAt = -Infinity;
    showDietMix(performance.now());
  }
  dirty = layout = true;
}

function clearPreset() {
  for (const id of ["perspective", "iso", "overhead"]) byId(id).setAttribute("aria-pressed", "false");
}

function stopFollowing() {
  if (following) {
    following = false;
    cameraControls.stopFollowing();
    showCreature(findAgent(selection));
    layout = dirty = true;
  }
}

function replayChanged(changedSource = false) {
  desk.inspectionSource(replay.native ?? null);
  field.toggleAttribute("data-replaying", Boolean(replay.current));
  field.toggleAttribute("data-native-review", Boolean(replay.native));
  field.toggleAttribute("data-native-live", replay.native?.mode === "live");
  const hideField = fastForward && !replay.checkpoint;
  field.dataset.fastForward = String(hideField);
  fastForwardMessage.hidden = !hideField;
  if (latest) reportChanges(latest);
  if (changedSource) desk.enable(ready && !failed && !replay.native);
  syncPresentation();
  if (changedSource) {
    creatures?.clearCues();
    select(null);
  } else if (selection !== null) {
    const agent = findAgent(selection);
    if (agent) {
      showCreature(agent);
      syncSpecimen();
    } else select(null);
  }
  if (!replay.current && worldVisible && !fastForward) {
    if (!following) cameraControls?.stopFollowing();
    censusAt = -Infinity;
    showDietMix(performance.now());
  }
  byId("follow-oldest").disabled = !ready || !(replay.current ?? latest)?.snapshot.agents.length;
  creaturesNeedRefresh = true;
  viewRevision++;
}

async function accept(frame, now, initialLink) {
  const previous = latest;
  const wasFastForward = fastForward;
  const sameWorld = previous?.world.id === frame.world.id;
  fastForward = frame.fastForward;
  if (!sameWorld || requestedFastForward === fastForward) {
    requestedFastForward = null;
    fastForwardButton.disabled = false;
  }
  if (fastForward !== wasFastForward) {
    fastForwardButton.textContent = fastForward ? "Show field" : "Fast-forward";
    fastForwardButton.title = fastForward ? "Resume drawing at normal playback speed" : "Run at up to 32× with the 3D view off";
    speed.disabled = fastForward;
    speed.title = fastForward ? "Playback speed after showing the field" : "";
    if (fastForward) {
      if (!replay.native) replay.exit();
      field.dataset.fastForward = String(!replay.checkpoint);
      fastForwardMessage.hidden = Boolean(replay.checkpoint);
      syncSpecimen();
    }
    creaturesNeedRefresh = true;
  }
  if (previous && !sameWorld) {
    creatures?.clearCues();
    if (replay.current && !replay.native) {
      field.removeAttribute("data-replaying");
    }
    replay.clear({ keepNative: true });
    populationPulse.length = 0;
    if (!replay.native) select(null);
    censusAt = -Infinity;
  }
  if (frame.terrain) {
    liveTerrain = { terrain: frame.terrain, bodyRadius: frame.bodyRadius, snapshot: { world: frame.snapshot.world } };
    if (!replay.checkpoint) await showTerrain(frame);
    if (!replay.checkpoint && !sameWorld && frame.world.seed === startupPreset.seed && frame.world.label === startupPreset.name) {
      cameraControls.preset("perspective", startupPreset.openingFocus);
    }
  }
  latest = frame;
  if (fastForward !== wasFastForward || !sameWorld) syncPresentation();
  if (worldVisible && viewportVisible && !fastForward && !document.hidden) replay.capture(frame, now);
  reportChanges(frame);
  const solidBodies = String(Array.isArray((replay.current ?? frame).spikeTipLimits));
  if (field.dataset.solidBodies !== solidBodies) field.dataset.solidBodies = solidBodies;
  if (selection !== null && !fastForward && !replay.current) {
    const selected = findAgent(selection);
    if (selected) {
      showCreature(selected);
      if (wasFastForward) syncSpecimen();
    } else {
      select(null);
    }
  }
  if (worldVisible && !fastForward && !replay.current) {
    // Control-only publications leave a settled scene intact. An in-flight
    // interpolation still takes the usual path so pausing settles it immediately.
    if (viewportVisible && !creaturesNeedRefresh
        && (!sameWorld || frame.terrain || animate
          || previous.playback.paused !== frame.playback.paused
          || previous.identity.scientificRevision !== frame.identity.scientificRevision
          || previous.identity.configRevision !== frame.identity.configRevision)) {
      applyCreatures(now, sameWorld && ready && !frame.playback.paused);
    }
    showDietMix(now);
  }
  desk.frame(frame, initialLink);
  if (!sameWorld) {
    // The worker acknowledges a load before sending the replacement terrain
    // and census. Only then can the interface accept another world action.
    for (const [id, entry] of requests) {
      const reply = entry.replacement;
      if (!reply || reply.worldId > frame.world.id) continue;
      requests.delete(id);
      if (reply.worldId === frame.world.id) entry.resolve(reply);
      else entry.reject(new Error("A newer world opened before this world was displayed."));
    }
  }
}

function applyCreatures(now, interpolate) {
  const frame = replay.current ?? latest;
  const { identity, snapshot, spikeTipLimits, creatureCues } = frame;
  const playing = replay.native?.mode === "live"
    ? !frame.playback.paused && frame.playback.speedMultiplier > 0 : !replay.current && !latest.playback.paused;
  illuminateMeadow(creatureCues);
  // Solid ticks can include a bounce. The straight chord between two safe
  // endpoints may go through another body.
  creatures.setAgents(snapshot.agents, now, interpolate && !spikeTipLimits, spikeTipLimits,
    creatureCues, identity.tick, playing);
  sceneTick = identity.tick;
  creaturesNeedRefresh = false;
  layout = dirty = true;
}

function followCreature(pose) {
  cameraControls.follow(pose.x, pose.y, pose.z);
  return cameraControls.camera;
}

function layoutCreatures(now) {
  const result = creatures.layout(now, selection, cameraControls.camera,
    following ? followCreature : undefined, canvas.width, canvas.height, !reducedMotion.matches);
  aimShadows();
  animate = result.animating;
  layout = false;
  dirty = true;
}

function animateScene(now) {
  if (failed || frameWork || paintChecks) return;
  const shouldDraw = (!fastForward || replay.checkpoint) && worldVisible && viewportVisible
    && (dirty || layout || animate || creaturesNeedRefresh);
  if (!pending && !shouldDraw) return;
  frameWork = updateScene(now).catch(fail).finally(() => { frameWork = undefined; });
}

async function updateScene(now) {
  if (pending) {
    const frame = pending;
    pending = null;
    await accept(frame, now);
    worker.postMessage({ type: "ack" });
  }
  if (fastForward && !replay.checkpoint) return;
  if (!worldVisible || !viewportVisible) {
    field.dataset.fastForward = "false";
    fastForwardMessage.hidden = true;
    return;
  }
  const terrainFrame = replay.checkpoint ?? liveTerrain;
  if (mountedTerrain !== terrainFrame.terrain) {
    await showTerrain(terrainFrame);
    creaturesNeedRefresh = true;
    if (terrainFrame.terrain !== (replay.checkpoint ?? liveTerrain).terrain || !worldVisible || !viewportVisible) return;
  }
  if (field.dataset.fastForward === "true") resized();
  if (creaturesNeedRefresh) {
    const native = replay.native;
    applyCreatures(now, native?.mode === "live" && !native.frame.playback.paused && native.frame.playback.speedMultiplier > 0);
  }
  if (layout || animate) layoutCreatures(now);
  if (dirty) {
    dirty = false;
    const camera = cameraControls.camera;
    const revision = viewRevision;
    const tick = sceneTick;
    const displayed = replay.current ?? latest;
    const drawStarted = performance.now();
    await renderMeadow(camera);
    measureCompactDraw(performance.now() - drawStarted);
    submittedViewRevision = revision;
    presentedTick = tick;
    if (viewRevision === revision && displayed === (replay.current ?? latest)) replay.presented(displayed);
  }
  if (field.dataset.fastForward === "true") {
    field.dataset.fastForward = "false";
    fastForwardMessage.hidden = true;
  }
}

async function showTerrain(frame) {
  await mountWorld(frame);
  mountedTerrain = frame.terrain;
}

function disposeWorld(group) {
  const materials = new Set();
  const geometries = new Set();
  const textures = new Set();
  const shared = new Set(visualAssets.creatures.map(({ geometry }) => geometry));
  group.traverse((object) => {
    if (!object.isMesh) return;
    if (object.isInstancedMesh) object.dispose();
    if (!shared.has(object.geometry)) geometries.add(object.geometry);
    const meshMaterials = Array.isArray(object.material) ? object.material : [object.material];
    for (const material of meshMaterials) {
      materials.add(material);
      if (material.map) textures.add(material.map);
    }
  });
  for (const resource of [...geometries, ...materials, ...textures]) resource.dispose();
}

function drawMinimap() {
  const map = byId("minimap");
  const context = map.getContext("2d");
  const image = context.createImageData(map.width, map.height);
  const vertexColors = terrain.mesh.geometry.getAttribute("color");
  const [columns, rows] = terrain.grid ?? [];
  const tint = new THREE.Color();
  for (let y = 0; y < map.height; y++) {
    for (let x = 0; x < map.width; x++) {
      const u = x / (map.width - 1);
      const v = y / (map.height - 1);
      if (terrain.kind === "desktop") {
        const i = Math.round(v * rows) * (columns + 1) + Math.round(u * columns);
        tint.fromBufferAttribute(vertexColors, i);
      } else {
        const level = terrain.ground((u - .5) * terrain.sizeX, (v - .5) * terrain.sizeZ);
        tint.set(level <= terrain.waterLevel ? "#416e80" : level > 5 ? "#728052" : "#526e3d");
      }
      tint.convertLinearToSRGB();
      image.data.set([tint.r * 255, tint.g * 255, tint.b * 255, 255], (y * map.width + x) * 4);
    }
  }
  context.putImageData(image, 0, 0);
}

async function mountWorld(frame) {
  const bodyRadius = frame.bodyRadius ?? 10;
  if (desktopKey && desktopKey === frame.terrain.desktopKey && creatureRadius === bodyRadius) {
    creatures.reset();
    cameraControls.preset("perspective");
    clearPreset();
    byId("perspective").setAttribute("aria-pressed", "true");
    return;
  }
  const group = new THREE.Group();
  terrain = await desktopTerrain(group, visualAssets, frame.terrain.desktopKey, frame.snapshot.world, skyRadiance)
    ?? buildTerrain(group, frame.terrain, frame.snapshot.world, skyRadiance);
  creatures = creatureLayer(group, terrain, visualAssets.creatures, bodyRadius, sun, skyRadiance);
  illuminateReflections(lightAmbient);
  creatureRadius = bodyRadius;
  desktopKey = terrain.kind === "desktop" ? frame.terrain.desktopKey : undefined;
  field.dataset.terrainSource = terrain.kind ?? "live-grid";
  drawMinimap();
  cameraControls?.dispose();
  if (worldGroup) {
    await renderer.waitForGPU();
    scene.remove(worldGroup);
    disposeWorld(worldGroup);
  }
  worldGroup = group;
  scene.add(worldGroup);
  cameraControls = meadowCamera(canvas, terrain, {
    pick(ray, pointer, width, height, camera) {
      select(creatures.pick(ray, pointer, width, height, camera));
      if (selection) clearPreset();
    },
    clear: () => select(null),
    moved(pan) {
      clearPreset();
      if (pan) stopFollowing();
      layout = dirty = true;
    },
  });
  cssWidth = 0;
  resized();
  cameraControls.preset("perspective");
  clearPreset();
  byId("perspective").setAttribute("aria-pressed", "true");
}

async function start(frame, initialLink) {
  if (!frame.terrain) throw new Error("The simulation did not publish its terrain.");
  await accept(frame, performance.now(), initialLink);
  layoutCreatures(performance.now());
  // Consume the first draw's invalidation before any newer one can arrive.
  dirty = false;
  await renderMeadow(cameraControls.camera);
  await renderer.waitForGPU();
  if (!renderer.info.f3d.presentedRenders) throw new Error("The first 3D frame was not presented.");
  if (!initialLink && frame.world.label === startupPreset.name && terrain.kind !== "desktop") {
    showNotice("The evolved world is open with simplified terrain. Retry to load the detailed field.", true);
  }
  presentedTick = sceneTick;
  new ResizeObserver(resized).observe(viewport);
  // Edge contact alone exposes no canvas pixels. Resume from the current
  // snapshot when the viewport next has visible area.
  new IntersectionObserver((entries) => {
    viewportVisible = entries.at(-1).intersectionRatio > 0;
    if (!viewportVisible) creaturesNeedRefresh = true;
    syncPresentation();
  }, { threshold: Number.EPSILON }).observe(viewport);
  ready = true;
  syncPresentation();
  censusAt = -Infinity;
  showDietMix(performance.now());
  field.dataset.renderer = renderer.info.f3d.route;
  void visualAssets.prewarm();
  void desk.prewarmPresets().then((ready) => { field.dataset.presets = ready ? "ready" : "unavailable"; });
  message.hidden = true;
  controls.forEach((control) => { control.disabled = false; });
  syncPlaybackControls();
  desk.enable(true);
  worker.postMessage({ type: "ack" });
  command("speed", { value: Number(speed.value) });
  if (linkFromHash() !== initialLink) void openAddressLink();
  await renderer.setAnimationLoop(animateScene);
}

const dock = document.querySelector(".dock");
const hudObserver = new ResizeObserver((entries) => {
  if (entries.some(({ target }) => target === dock)) {
    field.style.setProperty("--dock-reserved", dock.getBoundingClientRect().height + "px");
  }
  // Reframe only on layout changes, never measure the HUD in the render loop.
  if (!cameraControls) return;
  let covered = 0;
  if (replay.current && !replay.checkpoint && field.clientWidth <= 620) {
    const edge = specimen.hidden ? dock : specimen;
    covered = Math.max(0, canvas.getBoundingClientRect().bottom - edge.getBoundingClientRect().top);
  }
  if (cameraControls.reserveReplaySpace(covered)) layout = dirty = true;
});
for (const element of [dock, specimen, field]) hudObserver.observe(element);

async function openAddressLink() {
  const link = linkFromHash();
  if (!link || !ready || failed) return;
  showNotice("");
  const error = await desk.openLink(link);
  if (error) {
    showNotice("The world link could not be opened (" + error + "). A link that was cut short, edited or made by "
      + "an incompatible release will not open. The world you had open is unchanged.");
  }
}

function bindControls() {
  byId("field-notice-close").addEventListener("click", () => showNotice(""));
  byId("field-notice-retry").addEventListener("click", () => location.reload());
  // The page's own address updates use replaceState, which does not fire hashchange.
  addEventListener("hashchange", openAddressLink);
  run.addEventListener("click", () => {
    if (replay.native) {
      if (replay.native.mode === "live") desk.controlLivePlayback("toggle");
      return;
    }
    const reviewed = replay.exit();
    command("speed", { value: reviewed || latest.playback.paused ? Number(speed.value) : 0 });
  });
  byId("step").addEventListener("click", () => {
    if (replay.native) {
      if (replay.native.mode === "live") desk.controlLivePlayback("step");
      return;
    }
    replay.exit();
    command("step");
  });
  byId("pause-rules").addEventListener("input", () => {
    if (replay.native?.mode === "live" && nativeRuleDraft) nativeRulesEdited = true;
    if (!replay.native) {
      appliedLocalRules = undefined;
      byId("pause-rules-result").textContent = "";
    }
  });
  byId("reload-native-pause-rules").addEventListener("click", () => {
    if (replay.native?.mode !== "live" || !desk.livePlayback()?.ruleSource) return;
    nativeRulesEdited = false;
    pauseRulesRevision = undefined;
    syncPlaybackControls();
  });
  byId("pause-rules").addEventListener("submit", async (event) => {
    event.preventDefault();
    const worldId = latest?.world.id;
    if (!ready || failed || byId("apply-pause-rules").disabled) return;
    const threshold = (id) => byId(id).value === "" ? null : byId(id).valueAsNumber;
    const rules = {
      auto_pause_on_spike_hit: byId("pause-spike").checked,
      auto_pause_age_above: threshold("pause-age"),
      auto_pause_population_below: threshold("pause-population"),
    };
    if (replay.native) {
      if (replay.native.mode !== "live" || !nativeRuleDraft) return;
      try {
        byId("pause-rules-result").textContent = "";
        if (desk.applyLivePauseRules(nativeRuleDraft, rules)) nativeRulesEdited = false;
      } catch (error) {
        byId("pause-rules-result").textContent = error.message;
      }
      return;
    }
    if (!latest?.pauseRules || pendingPauseRules === worldId) return;
    pendingPauseRules = worldId;
    appliedLocalRules = undefined;
    syncPlaybackControls();
    const result = byId("pause-rules-result");
    result.textContent = "";
    try {
      await request("pauseRules", { rules }, [], worldId);
      if (!replay.native && latest.world.id === worldId) {
        appliedLocalRules = rules;
        result.textContent = "Pause rules applied.";
      }
    } catch (error) {
      if (!replay.native && latest.world.id === worldId) result.textContent = error.message;
    } finally {
      if (pendingPauseRules === worldId) pendingPauseRules = null;
      syncPlaybackControls();
    }
  });
  speed.addEventListener("change", () => {
    if (!fastForward && !latest.playback.paused) command("speed", { value: Number(speed.value), adjustOnly: true });
  });
  fastForwardButton.addEventListener("click", () => {
    if (replay.native || requestedFastForward !== null) return;
    replay.exit();
    if (!fastForward) desk.show("world", true);
    requestedFastForward = !fastForward;
    fastForwardButton.disabled = true;
    command("fast-forward", { enabled: requestedFastForward, speed: Number(speed.value) });
  });
  byId("reset").addEventListener("click", () => {
    if (replay.native) return;
    replay.exit();
    command("reset");
  });
  byId("clear").addEventListener("click", () => select(null));
  byId("specimen-expand").addEventListener("click", () => expandSpecimen(specimen.dataset.expanded !== "true"));
  new ResizeObserver(([entry]) => {
    // The inspector's CSS container query uses the field, including in the hero frame.
    const compact = entry.contentRect.width <= 620;
    if (compact !== compactSpecimen) {
      compactSpecimen = compact;
      syncSpecimen();
    }
  }).observe(field);
  const cameraMenu = byId("camera-menu");
  function setCameraMenu(open) {
    field.dataset.cameraOpen = String(open);
    cameraMenu.setAttribute("aria-expanded", String(open));
  }
  cameraMenu.addEventListener("click", () => setCameraMenu(field.dataset.cameraOpen !== "true"));
  byId("follow-oldest").addEventListener("click", () => {
    const oldest = (replay.current ?? latest).snapshot.agents.reduce((best, agent) =>
      !best || agent.age > best.age ? agent : best, null);
    if (!oldest) return;
    select(oldest.uid);
    clearPreset();
  });
  byId("follow").addEventListener("click", () => {
    if (following) stopFollowing();
    else {
      following = true;
      clearPreset();
      showCreature(findAgent(selection));
      layout = dirty = true;
    }
  });
  for (const view of viewButtons) {
    byId(view).addEventListener("click", () => {
      stopFollowing();
      clearPreset();
      if (view !== "frame") byId(view).setAttribute("aria-pressed", "true");
      cameraControls.preset(view);
      if (getComputedStyle(cameraMenu).display !== "none") {
        setCameraMenu(false);
        cameraMenu.focus({ preventScroll: true });
      }
      viewRevision++;
      layout = dirty = true;
    });
  }
}

// The homepage frames the live field. The full window gives the same field, in the same state, the whole
// browser; Escape, the button, E or the browser's Back returns it to the page.
function bindFullWindow() {
  const button = byId("expand");
  const label = byId("expand-label");
  if (!button || !label) return;
  let expanded = false;
  let hiddenSiblings = [];
  let returnFocus = null;

  function apply(value) {
    field.dataset.expanded = String(value);
    document.documentElement.classList.toggle("field-expanded", value);
    label.textContent = value ? "Exit full window" : "Full window";
    button.title = value ? "Exit full window (Esc)" : "Full window (E)";
    button.setAttribute("aria-keyshortcuts", value ? "Escape E" : "E");
    if (value) {
      for (let node = field; node.parentElement && node !== document.body; node = node.parentElement) {
        for (const sibling of node.parentElement.children) {
          if (sibling === node || sibling.inert || sibling.localName === "script") continue;
          sibling.inert = true;
          hiddenSiblings.push(sibling);
        }
      }
    } else {
      for (const sibling of hiddenSiblings) sibling.inert = false;
      hiddenSiblings = [];
    }
  }
  function open(trigger) {
    if (expanded) return;
    expanded = true;
    returnFocus = trigger;
    // A snapshot transition composites old and new copies of the live
    // canvas. Resize the existing canvas directly while its owner keeps running.
    apply(true);
    if (!field.contains(document.activeElement)) button.focus({ preventScroll: true });
    history.pushState({ ...history.state, scriptbotsFullWindow: true }, "");
  }
  function settle() {
    if (!expanded) return;
    expanded = false;
    const focus = returnFocus?.isConnected ? returnFocus : button;
    returnFocus = null;
    apply(false);
    focus.focus({ preventScroll: true });
  }
  function close() {
    if (!expanded) return;
    if (history.state?.scriptbotsFullWindow) history.back();
    else settle();
  }

  if (history.state?.scriptbotsFullWindow) history.replaceState({ ...history.state, scriptbotsFullWindow: false }, "");
  addEventListener("popstate", () => {
    if (expanded && !history.state?.scriptbotsFullWindow) settle();
    else if (!expanded && history.state?.scriptbotsFullWindow && getComputedStyle(button).display !== "none") {
      expanded = true;
      returnFocus = button;
      apply(true);
    }
  });
  button.addEventListener("click", () => expanded ? close() : open(button));
  for (const trigger of document.querySelectorAll("[data-expand-field]")) {
    trigger.addEventListener("click", () => open(trigger));
  }
  field.addEventListener("keydown", (event) => {
    if (event.key.toLowerCase() !== "e" || event.repeat || event.defaultPrevented || event.metaKey || event.ctrlKey
      || event.altKey || event.target.closest("input, select, textarea") || getComputedStyle(button).display === "none") return;
    event.preventDefault();
    if (expanded) close();
    else open(button);
  });
  // Capture, so a focused control inside the field cannot swallow it. A focused canvas with a selected
  // creature keeps its own Escape, which clears the selection first.
  addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !expanded || (event.target === canvas && selection !== null)
      || event.target.closest?.("select")) return;
    event.preventDefault();
    close();
  }, true);
}

async function compileSharedWasm() {
  if (typeof globalThis.WebAssembly?.compileStreaming !== "function") return;
  try {
    const url = new URL("./assets/wasm/scriptbots_web_bg.wasm", import.meta.url);
    return await WebAssembly.compileStreaming(fetch(url));
  } catch {
    // The workers' wasm-bindgen loader can fall back on a non-Wasm MIME type.
  }
}

function initializeWorker(target, { module, ...options }) {
  try {
    target.postMessage({ type: "init", module, ...options });
  } catch (error) {
    if (!module) throw error;
    // A browser that cannot clone a module can load its default URL.
    target.postMessage({ type: "init", ...options });
  }
}

function launchSimulation(rendererReady, { module, checkpoint, threads = 0 }, fallback) {
  const link = linkFromHash();
  const target = new Worker(new URL("./simulation.worker.mjs", import.meta.url), { type: "module" });
  worker = target;
  presentation = presentationMode();
  let published = false;
  let stopped = false;
  let deadline;
  function onFailure(error) {
    if (stopped || failed) return;
    stopped = true;
    clearTimeout(deadline);
    if (!published && fallback) {
      target.terminate();
      fallback().catch(fail);
    } else {
      fail(error);
    }
  }
  target.addEventListener("error", (event) => {
    event.preventDefault();
    onFailure(new Error(event.message || "The simulation worker could not load."));
  });
  target.addEventListener("message", ({ data }) => {
    if (stopped || failed) return;
    if (data.type === "error") onFailure(new Error(data.message));
    if (data.type === "notice") showNotice(data.message, data.retryDownload);
    if (data.type === "reply") {
      const entry = requests.get(data.id);
      if (!entry) return;
      if (!data.error && data.worldId !== entry.worldId && data.worldId > latest.world.id) {
        entry.replacement = data;
      } else {
        requests.delete(data.id);
        if (data.error) entry.reject(new Error(data.error));
        else entry.resolve(data);
      }
    }
    if (data.type !== "frame") return;
    if (!published) {
      published = true;
      clearTimeout(deadline);
      field.dataset.simulationThreads = String(data.threads ?? 1);
      rendererReady.then(() => failed ? undefined : start(data, link)).catch(fail);
    } else {
      pending = data;
    }
  });
  if (threads) {
    deadline = setTimeout(() => onFailure(new Error("The parallel simulation did not start.")), 4000);
  }
  try {
    initializeWorker(target, { module, mode: presentation, threads, link, checkpoint: link ? undefined : checkpoint });
  } catch (error) {
    onFailure(error);
  }
}

async function boot() {
  // Saved comparisons need the serial owner, even when the live 3D field cannot start.
  const wasmModule = compileSharedWasm();
  void wasmModule.then((module) => initializeWorker(studyWorker, { module })).catch((error) => {
    studyWorker.dispatchEvent(new ErrorEvent("error", { message: error.message }));
  });
  if (!navigator.gpu) throw new Error("The live field requires WebGPU and hardware acceleration. Saved comparisons remain available in Lab once its worker is ready.");
  const startsLinked = Boolean(linkFromHash());
  let startupBytes;
  const received = { checkpoint: 0, terrain: 0 };
  let shown = 0;
  const report = (part) => (bytes) => {
    if (failed || ready) return;
    received[part] = bytes;
    const tenths = Math.floor((received.checkpoint + received.terrain) / 100_000);
    if (tenths === shown) return;
    shown = tenths;
    byId("scene-detail").textContent = "Downloading Evolved Meadow · " + (tenths / 10).toFixed(1) + " MB received";
  };
  const loadStartup = () => startupBytes ??= desk.loadStartupPreset(report("checkpoint")).catch(() => undefined);
  if (!startsLinked) void loadStartup();
  const Renderer = THREE.createWebGPURendererClass(THREE);
  renderer = new Renderer({ canvas, antialias: true, alpha: false });
  // The source ACES operator divides exposure by .6. Bevy applies the
  // same fitted curve to its scene color at unity gain.
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = .6;
  renderer.shadowMap.enabled = true;
  configureScene();
  const desktopScene = loadDesktopScene((state) => { field.dataset.scenarioAssets = state; },
    startsLinked ? undefined : startupPreset.desktopField, report("terrain"));
  const rendererReady = Promise.all([renderer.init(), desktopScene]).then(([, assets]) => {
    visualAssets = assets;
  });
  desktopDisplay.addEventListener("change", syncPresentation);
  reducedMotion.addEventListener("change", () => { layout = true; });
  document.addEventListener("visibilitychange", syncPresentation);
  bindControls();
  const launch = async (module, threads, fallback) => {
    const checkpoint = linkFromHash() ? undefined : await loadStartup();
    if (!failed) launchSimulation(rendererReady, { module, checkpoint, threads }, fallback);
  };
  const launchSerial = () => wasmModule.then((module) => launch(module));
  // Keep the larger shared heap on desktops with explicit memory headroom.
  const parallel = presentationMode() === "fast" && navigator.deviceMemory >= 8
    && globalThis.crossOriginIsolated && typeof SharedArrayBuffer === "function";
  const ownerStart = parallel ? launch(undefined, 4, launchSerial).catch(launchSerial) : launchSerial();
  await Promise.all([rendererReady, ownerStart]);
}

// Preload the optional worker for offline use without joining the World startup.
const studyWorker = new Worker(new URL("./study.worker.mjs", import.meta.url), { type: "module" });
studyWorker.addEventListener("message", ({ data }) => {
  if (!data.reviewId) return;
  const request = reviews.get(data.reviewId);
  if (!request) return;
  reviews.delete(data.reviewId);
  if (data.error) request.reject(new Error(data.error));
  else request.resolve(data.result);
});
studyWorker.addEventListener("error", (event) => {
  for (const { reject } of reviews.values()) reject(new Error(event.message || "The checkpoint worker failed."));
  reviews.clear();
});
const desk = workbench({
  request(action, params, transfer, worldId = latest?.world.id, options) {
    if (action !== "scenario" || !ready || failed) return request(action, params, transfer, worldId, options);
    return visualAssets.loadScenario(params.scenario).then(
      () => request(action, params, transfer, worldId, options),
      (cause) => { throw new Error("The scenario’s 3D field could not load. Check your connection and try again.", { cause }); },
    );
  },
  rendererStatus() {
    const { route, presentedRenders, nativeDrawCalls } = renderer.info.f3d;
    return {
      route, presentedRenders, nativeDrawCalls, presentedTick, presentation,
      simulationThreads: Number(field.dataset.simulationThreads),
      canvas: [canvas.width, canvas.height],
      terrain: terrain.kind ?? "live-grid",
      siteBuild: new URL(".", import.meta.url).pathname.split("/").at(-2),
    };
  },
  studyWorker,
  reviewCheckpoint,
  isReadOnly: () => Boolean(replay.current),
  onNativePlaybackChange: syncPlaybackControls,
  onNativeReview(preview, context) {
    if (!preview) {
      replay.closeNativeReview();
      return;
    }
    if (!ready || failed) throw new Error("The 3D field must be available before displaying a native checkpoint.");
    // An older local worker completion cannot supersede this native source later.
    nextCheckpoint++;
    replay.openNativeReview(preview, context);
    desk.show("world", true);
  },
  onNativeLive(frame, context) {
    if (!frame) {
      replay.closeNativeLive(context?.sourceId);
      return;
    }
    // Background publications may update an active watch, never choose the view.
    const sameWatch = replay.native?.mode === "live" && replay.native.sourceId === context?.sourceId;
    if (!sameWatch && context?.activate !== true) return false;
    if (!ready || failed) throw new Error("The 3D field must be available before displaying the live native world.");
    if (context.activate === true) nextCheckpoint++;
    const accepted = replay.openNativeLive(frame, context);
    if (accepted && context.activate === true) desk.show("world", true);
    return accepted;
  },
  changeView(view) {
    worldVisible = view === "world";
    if (view !== "lab") nextCheckpoint++;
    if (!worldVisible && !replay.native) replay.exit();
    syncPresentation();
    field.dataset.panel = view;
    canvas.tabIndex = worldVisible ? 0 : -1;
    if (worldVisible && ready && !failed && (!fastForward || replay.checkpoint)) {
      resized();
      creaturesNeedRefresh = true;
      if (viewportVisible && mountedTerrain === (replay.checkpoint ?? liveTerrain)?.terrain) applyCreatures(performance.now(), false);
      if (!replay.current) showDietMix(performance.now());
    }
  },
  follow(uid) {
    if (!latest?.snapshot.agents.some((agent) => agent.uid === uid)) {
      byId("observatory-source").textContent = "Creature " + uid + " is no longer in the living population.";
      return;
    }
    desk.show("world", true);
    select(uid);
    clearPreset();
    viewport.scrollIntoView({ block: "nearest" });
  },
  visit(x, y) {
    desk.show("world", true);
    select(null);
    cameraControls.visit(x, y);
    clearPreset();
    viewRevision++;
    viewport.scrollIntoView({ block: "nearest" });
  },
});

// Read-only view of the last actual render, used by the browser smoke test.
export function observeMeadow(probe) {
  if (!ready || failed) return null;
  const camera = cameraControls.camera;
  const { route, presentedRenders, nativeDrawCalls } = renderer.info.f3d;
  const rect = canvas.getBoundingClientRect();
  const visible = [];
  function screenPoint(point) {
    return {
      x: rect.left + (point.x + 1) * rect.width / 2,
      y: rect.top + (1 - point.y) * rect.height / 2,
      depth: point.z,
    };
  }
  camera.updateMatrixWorld();
  for (const pose of creatures.poses()) {
    projected.set(pose.x, pose.y + .2, pose.z).project(camera);
    if (projected.z >= 0 && projected.z <= 1 && Math.abs(projected.x) < .94 && Math.abs(projected.y) < .94) {
      visible.push({ uid: pose.agent.uid, ...screenPoint(projected) });
    }
  }
  return {
    route, presentedRenders, nativeDrawCalls, submittedViewRevision, tick: latest.identity.tick, presentedTick, visible,
    projection: camera.isOrthographicCamera ? "orthographic" : "perspective",
    terrain: [terrain.sizeX, terrain.sizeZ], surface: terrain.kind ?? "live-grid", grid: terrain.grid,
    waterLevel: terrain.waterLevel, selection, following, expressions: creatures.observeCues(),
    position: camera.position.toArray(), rotation: camera.quaternion.toArray(), focus: cameraControls.focus.toArray(),
    range: camera.position.distanceTo(cameraControls.focus),
    groundPoint: probe?.pointer && cameraControls.groundPoint(...probe.pointer)?.toArray(),
    projectedPoint: probe?.world && screenPoint(projected.fromArray(probe.world).project(camera)),
  };
}

// The browser replay samples the composited frame after deferred preparation
// and GPU work complete. Keep the interactive rendering path asynchronous.
export async function waitForMeadowPaint() {
  // Start with the most recent animation frame, then hold submissions while
  // waiting for its exact resource generations and the browser compositor.
  await new Promise((resolve) => requestAnimationFrame(resolve));
  paintChecks++;
  try {
    await frameWork;
    await renderer.waitForGPU();
    await renderer.backend.device.queue.onSubmittedWorkDone();
    await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  } finally {
    paintChecks--;
  }
}

bindFullWindow();
boot().catch(fail);
