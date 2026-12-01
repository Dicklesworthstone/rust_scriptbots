import * as THREE from "./assets/engine.mjs";
import { buildTerrain } from "./lib/terrain.mjs";
import { meadowCamera } from "./lib/camera.mjs";
import { creatureLayer } from "./lib/creatures.mjs";
import { workbench } from "./lib/workbench.mjs";

const byId = (id) => document.getElementById(id);
const canvas = byId("scene");
const viewport = byId("viewport");
const field = byId("field");
const message = byId("scene-message");
const status = byId("status");
const run = byId("run");
const speed = byId("speed");
const specimen = byId("specimen");
const viewButtons = ["perspective", "iso", "overhead", "frame"];
const controls = [run, byId("step"), speed, byId("reset"), ...viewButtons.map(byId)];
const scene = new THREE.Scene();
const projected = new THREE.Vector3();
const tickFormat = new Intl.NumberFormat();
const requests = new Map();

let worker;
let renderer;
let terrain;
let creatures;
let cameraControls;
let worldGroup;
let latest;
let pending;
let nextRequest = 0;
let selection = null;
let following = false;
let ready = false;
let failed = false;
let dirty = true;
let animate = false;
let layout = false;
let compiling = false;
let compileNeeded = false;
let worldVisible = true;
let censusAt = -Infinity;
let cssWidth = 0;
let cssHeight = 0;
let pixelRatio = 0;
let viewRevision = 0;
let submittedViewRevision = 0;

function setStatus(text, tone) {
  const label = status.lastChild;
  if (label.textContent !== ` ${text}`) label.textContent = ` ${text}`;
  status.dataset.tone = tone;
}

function fail(error) {
  if (failed) return;
  failed = true;
  worker?.terminate();
  for (const { reject } of requests.values()) reject(error);
  requests.clear();
  desk.show("world");
  desk.enable(false);
  controls.forEach((control) => { control.disabled = true; });
  byId("follow-oldest").disabled = true;
  setStatus("Field unavailable", "error");
  byId("scene-title").textContent = "Meadow couldn’t start";
  byId("scene-detail").textContent = error.message || String(error);
  message.hidden = false;
  console.error(error);
}

function request(action, params, transfer = [], worldId = latest?.world.id) {
  if (failed || !ready) return Promise.reject(new Error("The simulation is not available."));
  return new Promise((resolve, reject) => {
    const id = ++nextRequest;
    requests.set(id, { resolve, reject });
    try { worker.postMessage({ type: "request", id, action, worldId, ...params }, transfer); }
    catch (error) {
      requests.delete(id);
      reject(error);
    }
  });
}

function configureScene() {
  scene.background = new THREE.Color("#a9c4c5");
  scene.fog = new THREE.FogExp2("#a9c4c5", .0038);
  const sky = new THREE.HemisphereLight("#e5f0f3", "#8b8469", 1.34);
  const sun = new THREE.DirectionalLight("#fff0cf", 2.42);
  sun.position.set(-51, 76, 36);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1536, 1536);
  const shadowCamera = sun.shadow.camera;
  shadowCamera.left = -96;
  shadowCamera.right = 96;
  shadowCamera.top = 69;
  shadowCamera.bottom = -69;
  shadowCamera.far = 220;
  sun.shadow.normalBias = .067;
  sun.shadow.bias = -.00016;
  shadowCamera.updateProjectionMatrix();
  scene.add(sky, sun);
}

function resized() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height || !cameraControls) return;
  // Keep the attachment budget bounded even on high-DPI external displays.
  const ratio = Math.min(devicePixelRatio, 1.5, Math.sqrt(2100000 / (width * height)));
  if (width === cssWidth && height === cssHeight && ratio === pixelRatio) return;
  cssWidth = width;
  cssHeight = height;
  pixelRatio = ratio;
  renderer.setDrawingBufferSize(width, height, ratio);
  cameraControls.resize(width / height);
  dirty = true;
}

function reportChanges({ identity, snapshot, playback, world }) {
  field.dataset.tick = identity.tick;
  field.dataset.world = world.id;
  byId("field-title").textContent = world.label;
  byId("seed-label").hidden = world.seed == null;
  byId("seed").textContent = world.seed ?? "";
  byId("tick").textContent = tickFormat.format(BigInt(identity.tick));
  byId("population").textContent = tickFormat.format(snapshot.agents.length);
  byId("births").textContent = tickFormat.format(snapshot.summary.births);
  byId("deaths").textContent = tickFormat.format(snapshot.summary.deaths);
  run.textContent = playback.paused ? "Run" : "Pause";
  setStatus(playback.paused ? "Paused" : "Running locally", playback.paused ? "idle" : "live");
}

function showCreature(agent) {
  specimen.hidden = !agent;
  byId("specimen-empty").hidden = Boolean(agent);
  if (!agent) return;
  byId("creature-title").textContent = `Creature ${agent.uid}`;
  const diet = agent.herbivoreTendency;
  byId("diet").textContent = diet > .67 ? "Grazer" : diet < .33 ? "Hunter" : "Generalist";
  fillMeter("health", agent.health);
  fillMeter("energy", agent.energy);
  byId("generation").textContent = agent.generation;
  byId("age").textContent = tickFormat.format(agent.age);
  byId("velocity").textContent = Math.hypot(...agent.velocity).toFixed(2);
  byId("follow").textContent = following ? "Following" : "Follow creature";
  byId("follow").setAttribute("aria-pressed", String(following));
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
  byId("follow-oldest").disabled = !ready || !agents.length;
}

function fillMeter(id, value) {
  byId(id).value = value;
  byId(`${id}-value`).textContent = value.toFixed(2);
}

function select(uid) {
  cameraControls.stopFollowing();
  const agent = uid == null ? undefined : latest.snapshot.agents.find((agent) => agent.uid === uid);
  selection = agent?.uid ?? null;
  following = Boolean(agent);
  showCreature(agent);
  desk.select(selection);
  if (!agent && latest) {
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
    showCreature(creatures.pose(selection)?.agent);
  }
}

function accept(frame, now) {
  const sameWorld = latest?.world.id === frame.world.id;
  if (latest && !sameWorld) {
    select(null);
    censusAt = -Infinity;
  }
  if (frame.terrain) mountWorld(frame);
  latest = frame;
  if (selection !== null) {
    const selected = frame.snapshot.agents.find((agent) => agent.uid === selection);
    if (selected) showCreature(selected);
    else select(null);
  }
  if (worldVisible) {
    applyCreatures(now, sameWorld && ready && !frame.playback.paused);
    showDietMix(now);
  }
  reportChanges(frame);
  desk.frame(frame);
}

function applyCreatures(now, interpolate) {
  compileNeeded = creatures.setAgents(latest.snapshot.agents, now, interpolate) || compileNeeded;
  layout = dirty = true;
}

async function animateScene(now = performance.now()) {
  if (failed || compiling) return;
  try {
    if (pending) {
      accept(pending, now);
      pending = null;
      worker.postMessage({ type: "ack" });
    }
    if (!worldVisible) return;
    if (layout || animate) {
      animate = creatures.layout(now, selection);
      layout = false;
      const pose = following && creatures.pose(selection);
      if (pose) cameraControls.follow(pose.x, pose.y, pose.z);
      dirty = true;
    }
    if (compileNeeded) {
      compileNeeded = false;
      compiling = true;
      try { await renderer.compileAsync(scene, cameraControls.camera); }
      finally { compiling = false; }
    }
    if (dirty && worldVisible) {
      dirty = false;
      const camera = cameraControls.camera;
      scene.fog.density = camera.isOrthographicCamera ? .0012 : .0038;
      renderer.render(scene, camera);
      submittedViewRevision = viewRevision;
    }
  } catch (error) {
    fail(error);
  }
}

function disposeWorld(group) {
  const materials = new Set();
  const geometries = new Set();
  const textures = new Set();
  group.traverse((object) => {
    if (!object.isMesh) return;
    if (object.isInstancedMesh) object.dispose();
    geometries.add(object.geometry);
    const meshMaterials = Array.isArray(object.material) ? object.material : [object.material];
    for (const material of meshMaterials) {
      materials.add(material);
      if (material.map) textures.add(material.map);
    }
  });
  for (const resource of [...geometries, ...materials, ...textures]) resource.dispose();
}

function mountWorld(frame) {
  const group = new THREE.Group();
  terrain = buildTerrain(group, frame.terrain, frame.snapshot.world);
  creatures = creatureLayer(group, terrain);
  cameraControls?.dispose();
  if (worldGroup) {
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
      dirty = true;
    },
  });
  cssWidth = 0;
  resized();
  cameraControls.preset("perspective");
  clearPreset();
  byId("perspective").setAttribute("aria-pressed", "true");
  compileNeeded = true;
}

async function start(frame) {
  if (!frame.terrain) throw new Error("The simulation did not publish its terrain.");
  accept(frame, performance.now());
  creatures.layout(performance.now(), null);
  layout = false;
  compileNeeded = false;
  await renderer.compileAsync(scene, cameraControls.camera);
  renderer.render(scene, cameraControls.camera);
  await renderer.waitForGPU();
  if (!renderer.info.f3d.presentedRenders) throw new Error("The first 3D frame was not presented.");
  new ResizeObserver(resized).observe(viewport);
  ready = true;
  censusAt = -Infinity;
  showDietMix(performance.now());
  field.dataset.renderer = renderer.info.f3d.route;
  message.hidden = true;
  controls.forEach((control) => { control.disabled = false; });
  desk.enable(true);
  worker.postMessage({ type: "ack" });
  worker.postMessage({ type: "speed", value: Number(speed.value) });
  await renderer.setAnimationLoop(animateScene);
}

function bindControls() {
  run.addEventListener("click", () => {
    worker.postMessage({ type: "speed", value: latest.playback.paused ? Number(speed.value) : 0 });
  });
  byId("step").addEventListener("click", () => worker.postMessage({ type: "step" }));
  speed.addEventListener("change", () => {
    if (!latest.playback.paused) worker.postMessage({ type: "speed", value: Number(speed.value) });
  });
  byId("reset").addEventListener("click", () => worker.postMessage({ type: "reset" }));
  byId("clear").addEventListener("click", () => select(null));
  byId("follow-oldest").addEventListener("click", () => {
    const oldest = latest.snapshot.agents.reduce((best, agent) =>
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
      showCreature(creatures.pose(selection)?.agent);
      layout = dirty = true;
    }
  });
  for (const view of viewButtons) {
    byId(view).addEventListener("click", () => {
      stopFollowing();
      clearPreset();
      if (view !== "frame") byId(view).setAttribute("aria-pressed", "true");
      cameraControls.preset(view);
      viewRevision++;
      dirty = true;
    });
  }
}

async function boot() {
  if (!navigator.gpu) throw new Error("Use a browser with WebGPU and hardware acceleration enabled.");
  const Renderer = THREE.createWebGPURendererClass(THREE);
  renderer = new Renderer({ canvas, antialias: true, alpha: false });
  renderer.shadowMap.enabled = true;
  configureScene();
  const rendererReady = renderer.init();
  worker = new Worker(new URL("./simulation.worker.mjs", import.meta.url), { type: "module" });
  bindControls();
  worker.addEventListener("error", (event) => fail(new Error(event.message || "The simulation worker could not load.")));
  worker.addEventListener("message", ({ data }) => {
    if (data.type === "error") fail(new Error(data.message));
    if (data.type === "reply") {
      const entry = requests.get(data.id);
      requests.delete(data.id);
      if (data.error) entry?.reject(new Error(data.error));
      else entry?.resolve(data);
    }
    if (data.type !== "frame" || failed) return;
    if (!latest) rendererReady.then(() => failed ? undefined : start(data)).catch(fail);
    else pending = data;
  });
  await rendererReady;
}

const desk = workbench({
  request,
  changeView(view) {
    worldVisible = view === "world";
    if (worldVisible && ready && !failed) {
      resized();
      applyCreatures(performance.now(), false);
      showDietMix(performance.now());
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
    route, presentedRenders, nativeDrawCalls, submittedViewRevision, tick: latest.identity.tick, visible,
    projection: camera.isOrthographicCamera ? "orthographic" : "perspective",
    terrain: [terrain.sizeX, terrain.sizeZ], selection, following,
    position: camera.position.toArray(), rotation: camera.quaternion.toArray(), focus: cameraControls.focus.toArray(),
    range: camera.position.distanceTo(cameraControls.focus),
    groundPoint: probe?.pointer && cameraControls.groundPoint(...probe.pointer)?.toArray(),
    projectedPoint: probe?.world && screenPoint(projected.fromArray(probe.world).project(camera)),
  };
}

// The browser replay samples the composited frame after deferred preparation
// and GPU work complete. Keep the interactive rendering path asynchronous.
export async function waitForMeadowPaint() {
  await renderer.waitForGPU();
  await renderer.backend.device.queue.onSubmittedWorkDone();
  await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
}

boot().catch(fail);
