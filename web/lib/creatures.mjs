import * as THREE from "../assets/engine.mjs";
import { WORLD_SCALE } from "./native-scene.mjs";

const TURN = 2 * Math.PI;
const closestDelta = (from, to, period) => (((to - from + period / 2) % period + period) % period) - period / 2;
const wrap = (value, period) => ((value + period / 2) % period + period) % period - period / 2;
const UP = new THREE.Vector3(0, 1, 0);
const FORWARD = new THREE.Vector3(1, 0, 0);
const AXLE_AXIS = new THREE.Vector3(0, 0, 1);
const BODY_TURN = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI / 2);
const SPIKE_TURN = BODY_TURN.clone().invert();
const AXLE_TURN = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2);
const EAR_TURN = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), .38);
const WHEEL_CENTER = .9856;
const TIRE_RADIUS = .45;
const MAX_ROLL_TICKS = 12;
const SIGNALS_PER_CREATURE = 11;
const PAINT_PER_CREATURE = 6;
const HURT_TICKS = 13;
const CHEW_TICKS = 23;
const MOUTH_PIVOT_Y = -.38;
const MOUTH_PIVOT_X = 1.1437;
const BEARD_ANCHOR_X = 1.125;
const BEARD_ANCHOR_Y = -.355;
const MAX_DROPLETS = 144;
const MAX_FRAME_FRACTION = .9;
const FACE_MOTION_PIXELS = 9;
// Draw fatal combat and carcass feeding first if a crowded view fills the pool.
const BURSTS = {
  kill: { ticks: 26, drops: 10, color: "#842336", accent: "#c74842", spread: 2.7, priority: 0 },
  hit: { ticks: 10, drops: 2, color: "#ae4b42", accent: "#ee9866", spread: 1.25, priority: 2 },
  carcass: { ticks: 11, drops: 4, color: "#873b2d", accent: "#d09355", spread: .48, priority: 1 },
  graze: { ticks: 9, drops: 2, color: "#6c8b47", accent: "#cad18a", spread: .42, priority: 3 },
};

function contactShadows(terrain, radius) {
  // Store top-down contact lighting in one small ground map. Sampling it
  // inside the land shader gives exact slope coverage without a second pass.
  const size = 512;
  const span = 32;
  const scale = size / span;
  const range = span * .48;
  const texels = new Uint8Array(size * size);
  const map = new THREE.DataTexture(texels, size, size, THREE.RedFormat);
  map.minFilter = map.magFilter = THREE.LinearFilter;
  map.needsUpdate = true;
  const { float, materialColor, positionWorld, texture, uniform } = THREE.TSL;
  const origin = uniform(new THREE.Vector2());
  const shade = float(1).sub(texture(map, positionWorld.xz.sub(origin).div(span)).r);
  const land = terrain.mesh.material;
  land.colorNode = (land.colorNode ?? materialColor).mul(shade);
  if (land.emissiveNode) land.emissiveNode = land.emissiveNode.mul(shade);
  land.addEventListener("dispose", () => map.dispose());
  const halfWidth = 1.72 * radius;
  const halfLength = 1.46 * radius;
  const reach = Math.hypot(halfWidth, halfLength);
  const handedness = terrain.kind === "desktop" ? -1 : 1;
  const projectionEye = new THREE.Vector3();
  let projectedPoses;
  let hasShade = false;

  function clear() {
    if (!hasShade) return;
    texels.fill(0);
    map.needsUpdate = true;
    hasShade = false;
    projectedPoses = undefined;
  }

  function update(poses, view) {
    if (poses === projectedPoses && projectionEye.distanceToSquared(view) < .25) return;
    projectedPoses = poses;
    projectionEye.copy(view);
    // Keep a stamp on the same world-space texels during camera moves.
    origin.value.set(Math.floor(view.x * scale) / scale - span / 2,
      Math.floor(view.z * scale) / scale - span / 2);
    if (hasShade) texels.fill(0);
    let painted = false;
    for (const { x, y, z, heading } of poses.values()) {
      const distance = (x - view.x) ** 2 + (y - view.y) ** 2 + (z - view.z) ** 2;
      if (distance >= range ** 2) continue;
      const border = Math.min(terrain.sizeX / 2 - Math.abs(x), terrain.sizeZ / 2 - Math.abs(z));
      const edge = THREE.MathUtils.smoothstep(border, halfWidth, halfWidth + radius);
      const wet = y <= terrain.waterLevel + .93 * radius
        ? THREE.MathUtils.smoothstep(terrain.waterLevel - terrain.ground(x, z), 0, .6 * radius) : 0;
      const fade = 1 - THREE.MathUtils.smoothstep(Math.sqrt(distance), range * .65, range);
      const opacity = edge * (1 - wet) * fade;
      if (opacity <= .01) continue;
      const fx = Math.cos(heading);
      const fz = Math.sin(heading) * handedness;
      const cx = (x - origin.value.x) * scale - .5;
      const cy = (z - origin.value.y) * scale - .5;
      const pixels = reach * scale;
      const left = Math.max(1, Math.ceil(cx - pixels));
      const right = Math.min(size - 2, Math.floor(cx + pixels));
      const top = Math.max(1, Math.ceil(cy - pixels));
      const bottom = Math.min(size - 2, Math.floor(cy + pixels));
      painted = true;
      // Match the desktop body's soft core and the tighter marks under the tires.
      for (let row = top; row <= bottom; row++) {
        const dz = (row - cy) / scale;
        for (let column = left; column <= right; column++) {
          const dx = (column - cx) / scale;
          const forward = (dx * fx + dz * fz) / halfLength;
          const side = (dz * fx - dx * fz) / halfWidth;
          const body = .43 * Math.max(0, 1 - forward ** 2 - side ** 2) ** 2;
          const tire = .36 * Math.max(0, 1 - (forward / .43) ** 2 - ((Math.abs(side) - .57) / .30) ** 2) ** 2;
          const index = row * size + column;
          texels[index] += Math.round((255 - texels[index]) * opacity * (body + tire - body * tire));
        }
      }
    }
    if (painted || hasShade) map.needsUpdate = true;
    hasShade = painted;
  }

  return { update, clear };
}

export function creatureLayer(scene, terrain, assets, radiusInWorld = 10, sun, envMap) {
  const radius = radiusInWorld * WORLD_SCALE;
  const heightBounds = (mesh) => {
    if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
    return mesh.geometry.boundingBox;
  };
  const interiorCeiling = Math.max(terrain.waterLevel, heightBounds(terrain.mesh).max.y);
  let exteriorCeiling = interiorCeiling;
  let receiverFloor = Math.min(terrain.waterLevel, heightBounds(terrain.mesh).min.y);
  for (const layer of scene.children) {
    if (!layer.isMesh || !layer.receiveShadow) continue;
    const bounds = heightBounds(layer);
    receiverFloor = Math.min(receiverFloor, bounds.min.y);
    exteriorCeiling = Math.max(exteriorCeiling, bounds.max.y);
  }
  const frustum = new THREE.Frustum();
  const viewProjection = new THREE.Matrix4();
  const viewBounds = new THREE.Box3();
  const shadowDirection = new THREE.Vector3();
  const meshes = new Map(assets.map(({ type, geometry }) => [type, geometry]));
  const material = (color, roughness, vertexColors = false) =>
    new THREE.MeshStandardMaterial({ color, roughness, vertexColors });
  const spikeGeometry = meshes.get(5);
  if (!spikeGeometry.hasAttribute("color")) {
    const normals = spikeGeometry.getAttribute("normal");
    const tint = new THREE.Color("#ffd1f5");
    const colors = new Float32Array(normals.count * 3);
    for (let index = 0; index < normals.count; index++) {
      const light = .62 + .38 * Math.max(0, -normals.getX(index));
      colors.set([tint.r * light, tint.g * light, tint.b * light], index * 3);
    }
    spikeGeometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  }
  // Keep color in shaded areas the way the Mac's emissive paint does.
  const shellPaint = new THREE.MeshPhysicalNodeMaterial({
    color: "#ffffff", roughness: .44, vertexColors: true,
    clearcoat: .46, clearcoatRoughness: .23, envMap,
  });
  const stripePaint = new THREE.MeshStandardNodeMaterial({
    color: "#ffffff", roughness: .44, vertexColors: true,
  });
  shellPaint.emissiveNode = THREE.TSL.diffuseColor.rgb.mul(.24);
  stripePaint.emissiveNode = THREE.TSL.diffuseColor.rgb.mul(.28);
  const parts = [
    { meshType: 0, material: shellPaint, colored: true },
    { meshType: 1, material: stripePaint, colored: true },
    { meshType: 2, material: material("#ffffff", .88, true), colored: true },
    { meshType: 3, material: material("#273047", .77, true), copies: 2 },
    { meshType: 4, material: material("#ffffff", .47), copies: 2, colored: true },
    { meshType: 5, material: new THREE.MeshBasicMaterial({ vertexColors: true }) },
    { meshType: 6, material: material("#ffffff", .35), copies: 4, detailDiameter: .18, colored: true },
    { meshType: 6, material: material("#ffffff", .44), copies: 4, detailDiameter: .08, colored: true },
    { meshType: 6, material: material("#ffffff", .46), copies: 2, detailDiameter: .69, colored: true },
    { meshType: 6, material: material("#ffffff", .53), detailDiameter: .30, colored: true },
    { meshType: 8, material: material("#ffffff", .92, true), detailDiameter: .95, colored: true },
  ];
  const [shell, stripe, mouth, wheel, joint, spike, eye, pupil, ear, nose, beard] = parts;
  eye.material.emissive.setRGB(.17, .19, .23);
  ear.material.emissive.setRGB(.095, .15, .19);
  beard.material.emissive.set("#211e18");
  const details = [eye, pupil, ear, nose, beard];
  const ringTemplate = meshes.get(7);
  const rim = ringTemplate.getAttribute("position");
  const ringGeometry = ringTemplate.clone();
  const ringPositions = ringGeometry.getAttribute("position");
  const ring = new THREE.Mesh(ringGeometry, new THREE.MeshBasicMaterial({
    color: "#a7d5dc", vertexColors: true, side: THREE.DoubleSide,
  }));
  ring.frustumCulled = false;
  ring.visible = false;
  scene.add(ring);
  const shadows = contactShadows(terrain, radius);
  const droplets = new THREE.InstancedMesh(new THREE.SphereGeometry(.5, 8, 6),
    material("#ffffff", .43), MAX_DROPLETS);
  droplets.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  droplets.frustumCulled = false;
  droplets.visible = false;
  droplets.count = 0;
  scene.add(droplets);
  let ringX;
  let ringZ;

  const object = new THREE.Object3D();
  const flight = new THREE.Vector3();
  const rootRotation = new THREE.Quaternion();
  const tireRotation = new THREE.Quaternion();
  const beardPitch = new THREE.Quaternion();
  const mouthPitch = new THREE.Quaternion();
  const mouthAnchor = new THREE.Vector3();
  const earPitch = new THREE.Quaternion();
  const earTilt = new THREE.Quaternion();
  const center = new THREE.Vector3();
  const contact = new THREE.Vector3();
  const hub = new THREE.Vector3();
  const normal = new THREE.Vector3();
  const slope = new THREE.Quaternion();
  const color = new THREE.Color();
  const warm = new THREE.Color("#ff99eb");
  const cool = new THREE.Color("#2edbff");
  const stripeColor = new THREE.Color();
  const damageTint = new THREE.Color("#e55d4a");
  const mouthQuiet = new THREE.Color("#493238");
  const mouthActive = new THREE.Color("#a6534a");
  const eyeQuiet = new THREE.Color("#f7faff");
  const eyeAlert = new THREE.Color("#b0dccd");
  const lensQuiet = new THREE.Color("#161d28");
  const lensAlert = new THREE.Color("#288591");
  const noseQuiet = new THREE.Color("#60b5a4");
  const noseAlert = new THREE.Color("#a4d673");
  const earQuiet = new THREE.Color("#498fd3");
  const earAlert = new THREE.Color("#6ec1b5");
  const beardGray = new THREE.Color("#80857d");
  const beardSilver = new THREE.Color("#faf5e6");
  const effectColors = Object.fromEntries(Object.entries(BURSTS).map(([kind, recipe]) =>
    [kind, [new THREE.Color(recipe.color), new THREE.Color(recipe.accent)]]));
  const tirePoints = [-1, 1].flatMap((side) => [-Math.PI / 3, 0, Math.PI / 3].map((angle) =>
    new THREE.Vector3(TIRE_RADIUS * Math.sin(angle), -TIRE_RADIUS * Math.cos(angle), side * .084).multiplyScalar(radius)));
  let entries = [];
  let receivedAt = 0;
  let effectsReceivedAt = 0;
  let interpolation = 0;
  let lastPoses = new Map();
  let lastBlend;
  let supports = new Float64Array(0);
  let supportReady = new Uint8Array(0);
  const drawn = [];
  const detailMasks = [];
  let laidOut = false;
  let lastPerspective;
  let signals;
  let paint;
  let sceneTick;
  let visibleEvents = [];
  let burstEvents = [];
  let liveCues = false;
  let sniffPhase = 0;
  let grazePhase = 0;
  let hearingPhase = 0;
  let beardCount = 0;
  let lastMotion;
  let lastFaceFraction = 0;

  function preparePart(part, count, projectionChanged) {
    const copies = part.copies ?? 1;
    const detail = part.detailDiameter !== undefined;
    if (detail && !count && !part.mesh) return false;
    const capacity = part.mesh ? part.mesh.instanceMatrix.count / copies : 0;
    const next = 2 ** Math.ceil(Math.log2(Math.max(detail ? 1 : 128, count)));
    // Reclaim large detail buffers when zooming out. Keep small buffers and
    // leave a capacity tier of slack when sizes fluctuate near a threshold.
    let resized = next > capacity || (detail && capacity > Math.max(8, next * 2));
    if (resized) {
      if (part.mesh) {
        scene.remove(part.mesh);
        part.mesh.dispose();
        part.mesh.geometry.dispose();
      }
      // The renderer retains instance uploads under the source geometry. Give
      // each allocation its own geometry so retiring it releases those uploads.
      const geometry = meshes.get(part.meshType).clone();
      part.mesh = new THREE.InstancedMesh(geometry, part.material, next * copies);
      part.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      part.mesh.frustumCulled = false;
      // The soft marks already shade each tire's contact. Cast the larger
      // shell and spike silhouettes without drawing every tire a second time.
      part.mesh.castShadow = part.meshType === 0 || part.meshType === 5;
      scene.add(part.mesh);
    } else if (projectionChanged) {
      // The renderer creates new instance uploads for the new projection and
      // retains the old ones until the source geometry is disposed.
      const geometry = part.mesh.geometry;
      part.mesh.geometry = geometry.clone();
      geometry.dispose();
    }
    part.mesh.count = detail ? 0 : count * copies;
    if (detail) {
      resized ||= count > 0 && !part.mesh.visible;
      part.mesh.visible = count > 0;
    }
    return resized;
  }

  function setAgents(agents, now, animate, tipLimits, cues, tick, playing) {
    interpolation = animate && laidOut ? THREE.MathUtils.clamp(now - receivedAt, 25, 90) : 0;
    receivedAt = now;
    lastBlend = undefined;
    const nextTick = BigInt(tick);
    const continuousCut = sceneTick !== undefined;
    const elapsed = sceneTick === undefined ? 0 : Number(nextTick - sceneTick);
    if (sceneTick !== nextTick) effectsReceivedAt = now;
    sceneTick = nextTick;
    sniffPhase = Number(nextTick % 36n) * TURN / 36;
    grazePhase = Number(nextTick % 11n) * TURN / 11;
    hearingPhase = Number(nextTick % 18n) * TURN / 18;
    signals = cues?.signals?.length === agents.length * SIGNALS_PER_CREATURE ? cues.signals : undefined;
    paint = cues?.paint?.length === agents.length * PAINT_PER_CREATURE ? cues.paint : undefined;
    const retainLoss = continuousCut && elapsed >= 0 && elapsed < HURT_TICKS;
    const measureLoss = elapsed === 1 || (playing && liveCues && retainLoss && elapsed > 0);
    liveCues = playing;
    const impulses = new Map();
    burstEvents = [];
    for (const event of cues?.events ?? []) {
      if (!Object.hasOwn(BURSTS, event.kind)) continue;
      const recipe = BURSTS[event.kind];
      const age = Number(nextTick - BigInt(event.tick));
      const lifetime = event.kind === "kill" ? recipe.ticks : event.kind === "hit" ? HURT_TICKS : CHEW_TICKS;
      if (age < 0 || age >= lifetime) continue;
      if (age < recipe.ticks) {
        if (event.kind === "carcass" || event.kind === "graze") {
          burstEvents.push({ event, recipe, age });
        } else {
          const [x, z] = terrain.point(event.position);
          burstEvents.push({ event, recipe, age, x, y: terrain.surface(x, z), z });
        }
      }
      if (event.kind === "kill") continue;
      let impulse = impulses.get(event.uid);
      if (!impulse) impulses.set(event.uid, impulse = { hurt: 0, meal: undefined });
      if (event.kind === "hit") {
        const damage = .55 + .45 * Math.min(1, event.amount / .2);
        impulse.hurt = Math.max(impulse.hurt, damage * Math.max(0, 1 - age / HURT_TICKS) ** 2);
      } else {
        const old = impulse.meal;
        if (!old || old.kind === event.kind && age < old.age || event.kind === "carcass" && old.kind === "graze") {
          impulse.meal = { kind: event.kind, age };
        }
      }
    }
    // Preserve combat even when many mouths are grazing. Within each kind,
    // spend the draw budget on the most recent on-screen impulses first.
    burstEvents.sort((a, b) => a.recipe.priority - b.recipe.priority || a.age - b.age);
    entries = agents.map((agent, index) => {
      const [x, z] = terrain.point(agent.position);
      const previous = lastPoses.get(agent.uid);
      const impulse = impulses.get(agent.uid);
      const loss = measureLoss && previous ? (previous.agent.health - agent.health) / elapsed : 0;
      const lossAge = loss > .002 ? 0
        : retainLoss && previous ? Math.min(HURT_TICKS, previous.lossAge + elapsed) : HURT_TICKS;
      const lossStrength = loss > .002 ? Math.min(.75, loss * 6)
        : lossAge < HURT_TICKS ? previous.lossStrength : 0;
      const residualLoss = lossStrength * Math.max(0, 1 - lossAge / HURT_TICKS) ** 2;
      let rollStart = 0;
      let turnStart = 0;
      let roll = 0;
      let turn = 0;
      if (previous && continuousCut && elapsed >= 0 && elapsed <= MAX_ROLL_TICKS) {
        const angle = closestDelta(previous.heading, agent.heading, TURN);
        const heading = previous.heading + angle / 2;
        const handedness = terrain.kind === "desktop" ? -1 : 1;
        const forward = closestDelta(previous.x, x, terrain.sizeX) * Math.cos(heading)
          + closestDelta(previous.z, z, terrain.sizeZ) * Math.sin(heading) * handedness;
        rollStart = previous.roll % TURN;
        turnStart = previous.turn % TURN;
        roll = -forward / (TIRE_RADIUS * radius);
        turn = angle * handedness * WHEEL_CENTER / TIRE_RADIUS;
      }
      return {
        agent, x, z, heading: agent.heading, tipLimit: tipLimits?.[index],
        startX: previous?.x ?? x, startZ: previous?.z ?? z, startHeading: previous?.heading ?? agent.heading,
        rollStart, turnStart, roll, turn,
        hurt: Math.max(impulse?.hurt ?? 0, residualLoss), lossAge, lossStrength, meal: impulse?.meal,
      };
    });
  }

  function drawBursts(elapsed, camera, focalRadius, poses, motion) {
    const moving = liveCues && motion;
    let animating = false;
    droplets.count = 0;
    visibleEvents = [];
    for (const burst of burstEvents) {
      if (droplets.count === MAX_DROPLETS) break;
      const { event, recipe, age } = burst;
      const progress = (age + elapsed) / recipe.ticks;
      if (progress >= 1) continue;
      const meal = event.kind === "carcass" || event.kind === "graze";
      const eater = meal ? poses.get(event.uid) : undefined;
      if (meal && !eater) continue;
      const x = eater?.x ?? burst.x;
      const y = eater ? eater.y - .93 * radius : burst.y;
      const z = eater?.z ?? burst.z;
      if (camera) {
        // A burst's entire ballistic arc stays within this box.
        viewBounds.min.set(x - 4 * radius, y - radius, z - 4 * radius);
        viewBounds.max.set(x + 4 * radius, y + 3 * radius, z + 4 * radius);
        const atSeam = Math.abs(x) + 4 * radius >= terrain.sizeX / 2
          || Math.abs(z) + 4 * radius >= terrain.sizeZ / 2;
        if (!atSeam && !frustum.intersectsBox(viewBounds)) continue;
        if (event.kind === "graze" && (camera.isPerspectiveCamera
          ? perspectiveRadius({ x, y, z }, camera, focalRadius) : focalRadius) < 6) continue;
      }
      const dx = eater ? Math.cos(eater.heading) : 0;
      const dy = eater ? Math.sin(eater.heading) : 0;
      const dz = terrain.kind === "desktop" ? -dy : dy;
      const step = motion ? progress : 0;
      const advance = meal ? 1.52 - .44 * step : 0;
      const count = Math.min(recipe.drops, MAX_DROPLETS - droplets.count);
      const [baseTint, highlight] = effectColors[event.kind];
      for (let i = 0; i < count; i++) {
        const seed = event.ordinal * .61 + i * 2.399963;
        const scatter = .5 + .5 * Math.sin(seed * 4.37);
        const angle = seed + (.5 - scatter) * 1.6;
        const vx = Math.cos(angle);
        const vz = Math.sin(angle);
        const drift = (.22 + scatter * .72) * recipe.spread;
        const travel = meal ? (.14 + .24 * scatter) * (1 - .86 * step) : .08 + scatter * .32 + drift * step;
        const px = wrap(x + radius * (dx * advance + vx * travel), terrain.sizeX);
        const pz = wrap(z + radius * (dz * advance + vz * travel), terrain.sizeZ);
        const rise = 2.2 + 1.1 * scatter;
        const lift = meal ? .58 + vz * .13 - .055 * step : .61 + .27 * scatter + step * (rise - 4.5 * step);
        const py = Math.max(terrain.surface(px, pz) + radius * .08, y + radius * lift);
        const size = radius * (meal ? .17 : event.kind === "kill" ? .28 : .19)
          * (1 - progress ** 2) * (.60 + .62 * scatter) * (i % 3 === 2 ? .61 : 1);
        object.position.set(px, py, pz);
        if (meal) flight.set(-dx * .44 - vx * .22, -.14, -dz * .44 - vz * .22);
        else flight.set(vx * drift, rise - 9 * step, vz * drift);
        object.quaternion.setFromUnitVectors(UP, flight.normalize());
        object.scale.set(size, size * (meal ? 1.24 : 1.44 + .3 * scatter), size);
        object.updateMatrix();
        droplets.setMatrixAt(droplets.count, object.matrix);
        droplets.setColorAt(droplets.count++, color.copy(baseTint).lerp(highlight, .12 + .52 * scatter));
      }
      visibleEvents.push({ kind: event.kind, uid: event.uid, tick: event.tick });
      // Grazing follows the regular scene frames. Rare, short combat and
      // carcass bursts can request extra frames when visible.
      animating ||= moving && elapsed < MAX_FRAME_FRACTION && event.kind !== "graze";
    }
    droplets.visible = droplets.count > 0;
    if (droplets.visible) {
      droplets.instanceMatrix.needsUpdate = true;
      droplets.instanceColor.needsUpdate = true;
    }
    return animating;
  }

  function place(part, index, forward, altitude, side, sx, sy, sz, rotation, lift = 0) {
    object.position.set(forward, altitude, side).multiplyScalar(radius).applyQuaternion(rootRotation).add(center);
    object.position.y += lift;
    object.quaternion.copy(rootRotation);
    if (rotation) object.quaternion.multiply(rotation);
    object.scale.set(sx, sy, sz).multiplyScalar(radius);
    object.updateMatrix();
    part.mesh.setMatrixAt(index, object.matrix);
  }

  function wheelLift(side) {
    hub.set(0, -.46, side).multiplyScalar(radius).applyQuaternion(rootRotation).add(center);
    let lift = -Infinity;
    for (const point of tirePoints) {
      contact.copy(point).applyQuaternion(rootRotation).add(hub);
      lift = Math.max(lift, terrain.surface(contact.x, contact.z) - contact.y);
    }
    return Math.max(-radius * .24, lift) + radius * .018;
  }

  function alignWithTerrain(pose) {
    const { x, y, z, heading, index } = pose;
    const offset = index * 6;
    center.set(x, y, z);
    if (supportReady[index]) {
      rootRotation.fromArray(supports, offset);
    } else {
      normal.set(
        terrain.surface(x - radius, z) - terrain.surface(x + radius, z), radius * 2,
        terrain.surface(x, z - radius) - terrain.surface(x, z + radius),
      ).normalize();
      slope.setFromUnitVectors(UP, normal);
      rootRotation.setFromAxisAngle(UP, terrain.kind === "desktop" ? heading : -heading).premultiply(slope);
      rootRotation.toArray(supports, offset);
      supports[offset + 4] = wheelLift(-WHEEL_CENTER);
      supports[offset + 5] = wheelLift(WHEEL_CENTER);
      supportReady[index] = 1;
    }
    return offset + 4;
  }

  function placeWheels(index, offset, pose, motion) {
    for (const [tire, sign] of [-1, 1].entries()) {
      const side = sign * WHEEL_CENTER;
      // Travel on each hub follows local undulations while the chassis keeps
      // its contour-aligned orientation across the four contacts.
      const lift = supports[offset + tire];
      const rotation = motion && pose.detailPixels >= 4
        ? tireRotation.setFromAxisAngle(AXLE_AXIS, pose.roll + sign * pose.turn).multiply(AXLE_TURN) : AXLE_TURN;
      place(wheel, index * 2 + tire, 0, -.46, side, .75, .4, .75, rotation, lift);
      place(joint, index * 2 + tire, 0, -.46, sign * 1.055, .35, .35, .35, null, lift);
      joint.mesh.setColorAt(index * 2 + tire, color);
    }
  }

  function markSelection(pose) {
    ring.visible = !!pose;
    if (!pose) return;
    // The mounted terrain and selected X/Z determine every ring vertex.
    if (Object.is(pose.x, ringX) && Object.is(pose.z, ringZ)) return;
    for (let i = 0; i < rim.count; i++) {
      const x = pose.x + rim.getX(i) * radius * 1.65;
      const z = pose.z + rim.getZ(i) * radius * 1.65;
      ringPositions.setXYZ(i, x, terrain.surface(x, z) + .014, z);
    }
    // The default static usage lets the renderer reuse this version's upload.
    ringPositions.needsUpdate = true;
    ringX = pose.x;
    ringZ = pose.z;
  }

  function inView(pose) {
    const { x, y, z, agent } = pose;
    // Three radii enclose every rigid part at any orientation, before adding
    // the spike extension. Wheel contact samples stay within 1.55 radii.
    const reach = 3 * radius + Math.max(0, agent.spikeLength) * WORLD_SCALE;
    const interior = Math.abs(x) + 1.55 * radius <= terrain.sizeX / 2
      && Math.abs(z) + 1.55 * radius <= terrain.sizeZ / 2;
    const ceiling = interior ? interiorCeiling : exteriorCeiling;
    // A raised wheel can reach at most one radius above the highest contact.
    viewBounds.min.set(x - reach, y - reach, z - reach);
    viewBounds.max.set(x + reach, Math.max(y + reach, ceiling + radius), z + reach);
    if (shadowDirection.y < 0 && viewBounds.max.y > receiverFloor) {
      // Keep casters whose shadows can reach the camera, even when the body
      // itself is outside. Include a radius of slack for the shadow bias.
      const distance = (viewBounds.max.y - receiverFloor + radius) / -shadowDirection.y;
      const dx = shadowDirection.x * distance;
      const dz = shadowDirection.z * distance;
      viewBounds.min.x += Math.min(0, dx);
      viewBounds.max.x += Math.max(0, dx);
      viewBounds.min.z += Math.min(0, dz);
      viewBounds.max.z += Math.max(0, dz);
      viewBounds.min.y = Math.min(viewBounds.min.y, receiverFloor - radius);
    }
    return frustum.intersectsBox(viewBounds);
  }

  function perspectiveRadius({ x, y, z }, camera, focalRadius) {
    const matrix = camera.matrixWorldInverse.elements;
    // Include the beard's forward sweep when estimating the nearest depth of
    // facial details, as well as off-axis magnification.
    const reach = 1.70 * radius;
    const depth = -(matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14]) - reach;
    if (depth <= camera.near) return Infinity;
    const viewX = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12];
    const viewY = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13];
    const offset = (Math.hypot(viewX, viewY) + reach) / depth;
    return focalRadius * Math.hypot(1, offset) / depth;
  }

  // The source spheres have unit diameter. Keep any part whose largest axis
  // could cover a pixel in the drawing buffer, and keep every selected part.
  const showDetail = (part, pose) => pose.detailPixels * part.detailDiameter >= 1
    && (part !== beard || signals?.[pose.index * SIGNALS_PER_CREATURE + 5] > 0);

  function samplePoses(t) {
    const poses = new Map();
    if (supportReady.length < entries.length) {
      const capacity = 2 ** Math.ceil(Math.log2(entries.length));
      supports = new Float64Array(capacity * 6);
      supportReady = new Uint8Array(capacity);
    } else {
      supportReady.fill(0, 0, entries.length);
    }
    for (let index = 0; index < entries.length; index++) {
      const entry = entries[index];
      const { agent, startX, startZ, startHeading } = entry;
      const x = wrap(startX + closestDelta(startX, entry.x, terrain.sizeX) * t, terrain.sizeX);
      const z = wrap(startZ + closestDelta(startZ, entry.z, terrain.sizeZ) * t, terrain.sizeZ);
      const heading = startHeading + closestDelta(startHeading, entry.heading, TURN) * t;
      poses.set(agent.uid, {
        x, y: terrain.surface(x, z) + radius * .93, z, heading, agent, tipLimit: entry.tipLimit, index,
        roll: entry.rollStart + t * entry.roll, turn: entry.turnStart + t * entry.turn,
        hurt: entry.hurt, lossAge: entry.lossAge, lossStrength: entry.lossStrength, meal: entry.meal,
      });
    }
    return poses;
  }

  function layout(now, selectedUid, camera, follow, width, height, motion) {
    const t = interpolation ? THREE.MathUtils.clamp((now - receivedAt) / interpolation, 0, 1) : 1;
    // The last pose stays visible during a publication stall. Take at most
    // one tick of sub-frame motion, even when the simulation is accelerated.
    const effectFraction = liveCues && motion
      ? THREE.MathUtils.clamp((now - effectsReceivedAt) * .06, 0, MAX_FRAME_FRACTION) : 0;
    // Camera motion changes visibility, while settled terrain contacts and
    // world transforms belong to the last simulation cut.
    if (lastBlend !== t) {
      lastPoses = samplePoses(t);
      lastBlend = t;
    }
    const poses = lastPoses;
    const selected = poses.get(selectedUid);
    if (selected && follow) camera = follow(selected);
    const isPerspective = camera?.isPerspectiveCamera === true;
    const projectionChanged = !!camera && lastPerspective !== undefined && lastPerspective !== isPerspective;
    if (camera) {
      lastPerspective = isPerspective;
      camera.updateMatrixWorld();
      viewProjection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      frustum.setFromProjectionMatrix(viewProjection, camera.coordinateSystem, camera.reversedDepth);
    }
    if (sun?.castShadow) shadowDirection.subVectors(sun.target.position, sun.position);
    else shadowDirection.set(0, 0, 0);
    const projection = camera?.projectionMatrix.elements;
    const focalRadius = projection && width > 0 && height > 0
      ? radius / 2 * Math.max(width * Math.abs(projection[0]), height * Math.abs(projection[5]))
      : Infinity;
    const perspective = isPerspective && Number.isFinite(focalRadius);
    const previousCount = drawn.length;
    let drawCount = 0;
    let movingFace = false;
    let instancesChanged = !laidOut || projectionChanged || motion !== lastMotion;
    lastMotion = motion;
    for (const part of details) part.visibleCount = 0;
    for (const pose of poses.values()) {
      if (camera && !inView(pose)) continue;
      pose.detailPixels = pose === selected ? Infinity
        : perspective ? perspectiveRadius(pose, camera, focalRadius) : focalRadius;
      if (liveCues && motion && pose.detailPixels >= FACE_MOTION_PIXELS) {
        const offset = pose.index * SIGNALS_PER_CREATURE;
        movingFace ||= pose.meal !== undefined
          || (signals?.[offset + 4] ?? 0) > 0 || (signals?.[offset + 10] ?? 0) > 0;
      }
      let mask = 0;
      for (let index = 0; index < details.length; index++) {
        const part = details[index];
        if (showDetail(part, pose)) {
          part.visibleCount++;
          mask |= 1 << index;
        }
      }
      instancesChanged ||= drawn[drawCount] !== pose || detailMasks[drawCount] !== mask;
      drawn[drawCount] = pose;
      detailMasks[drawCount++] = mask;
    }
    drawn.length = detailMasks.length = drawCount;
    const faceFraction = movingFace ? effectFraction : 0;
    instancesChanged ||= faceFraction !== lastFaceFraction;
    lastFaceFraction = faceFraction;
    const burstsAnimate = drawBursts(effectFraction, camera, focalRadius, poses, motion);
    const animating = burstsAnimate || t < 1 || (movingFace && effectFraction < MAX_FRAME_FRACTION);
    markSelection(selected);
    if (camera) shadows.update(poses, camera.position);
    if (!instancesChanged && drawCount === previousCount) {
      return { animating, resized: false };
    }
    let resized = false;
    for (const part of parts) {
      resized = preparePart(part, part.visibleCount ?? drawn.length, projectionChanged) || resized;
    }
    for (let index = 0; index < drawn.length; index++) {
      const pose = drawn[index];
      const { agent, tipLimit } = pose;
      const offset = pose.index * SIGNALS_PER_CREATURE;
      const hurt = pose.hurt;
      const recoil = motion ? -.10 * hurt : 0;
      const bob = motion ? .038 * hurt : 0;
      const meal = pose.meal;
      const noseVisible = showDetail(nose, pose);
      const earsVisible = showDetail(ear, pose);
      const beardVisible = showDetail(beard, pose);
      const smell = noseVisible ? Math.sqrt((signals?.[offset + 4] ?? 0) / 255) : 0;
      const hearing = earsVisible ? Math.sqrt((signals?.[offset + 10] ?? 0) / 255) : 0;
      const fraction = pose.detailPixels >= FACE_MOTION_PIXELS ? faceFraction : 0;
      // Bevy uses the low ten bits of a wrapping product. The final ten
      // decimal digits retain those bits and fit exactly in a JS number.
      const phase = motion && (smell || hearing || meal?.kind === "graze")
        ? (Math.imul(Number(agent.uid.slice(-10)), 2654435761) & 1023) * TURN / 1024 : 0;
      let bite = 0;
      let delayedBite = 0;
      if (meal && motion) {
        const carcass = meal.kind === "carcass";
        const age = Math.max(0, meal.age + fraction);
        const cycle = carcass ? age * TURN / 8 : grazePhase + phase + fraction * TURN / 11;
        const strength = carcass ? 1 : .48;
        bite = strength * Math.max(0, 1 - age / CHEW_TICKS) ** 2
          * (.5 + .5 * Math.cos(cycle)) ** 2;
        if (beardVisible) {
          const delayedAge = Math.max(0, meal.age + fraction - .65);
          const delayedCycle = carcass ? delayedAge * TURN / 8 : cycle - .65 * TURN / 11;
          delayedBite = strength * Math.max(0, 1 - delayedAge / CHEW_TICKS) ** 2
            * (.5 + .5 * Math.cos(delayedCycle)) ** 2;
        }
      }
      const wheelOffset = alignWithTerrain(pose);
      if (paint) {
        const at = pose.index * PAINT_PER_CREATURE;
        color.setRGB(paint[at] / 255, paint[at + 1] / 255, paint[at + 2] / 255, THREE.SRGBColorSpace);
        stripeColor.setRGB(paint[at + 3] * .90 / 255, paint[at + 4] * .90 / 255,
          paint[at + 5] * .90 / 255, THREE.SRGBColorSpace);
      } else {
        stripeColor.copy(warm).lerp(cool, agent.herbivoreTendency);
        color.copy(stripeColor);
      }
      color.lerp(damageTint, .43 * hurt);
      placeWheels(index, wheelOffset, pose, motion);
      place(shell, index, recoil, bob, 0, 1.76, 2.35 / 2.6, 1.76, BODY_TURN);
      shell.mesh.setColorAt(index, color);
      place(stripe, index, recoil, bob, 0, 1, 1, 1);
      stripe.mesh.setColorAt(index, stripeColor);
      const stretch = 1 + 1.55 * bite;
      mouthPitch.setFromAxisAngle(AXLE_AXIS, -.245 * (1 - 1 / stretch));
      mouthAnchor.set(MOUTH_PIVOT_X, MOUTH_PIVOT_Y * stretch, 0).applyQuaternion(mouthPitch);
      place(mouth, index, MOUTH_PIVOT_X - mouthAnchor.x + recoil - .008 * bite,
        MOUTH_PIVOT_Y - mouthAnchor.y + bob - .033 * bite, 0, 1, stretch, 1, mouthPitch);
      mouth.mesh.setColorAt(index, color.copy(mouthQuiet).lerp(mouthActive, .64 * bite));
      if (beardVisible) {
        const growth = Math.sqrt(signals[offset + 5] / 255);
        const length = .67 + .33 * growth;
        const width = .55 + .45 * growth;
        const beardIndex = beard.mesh.count++;
        beardPitch.setFromAxisAngle(AXLE_AXIS, .16 * delayedBite - .05 * bite);
        place(beard, beardIndex, BEARD_ANCHOR_X + recoil - .009 * bite,
          BEARD_ANCHOR_Y - .06 * (1 - length) + bob - .034 * bite, 0,
          1, Math.min(length, 1 - .064 * bite), width, beardPitch);
        beard.mesh.setColorAt(beardIndex, color.copy(beardGray).lerp(beardSilver, growth));
      }
      if (noseVisible) {
        const sniff = motion && smell
          ? Math.max(0, Math.sin(sniffPhase + phase + fraction * TURN / 36)) ** 3 * smell : 0;
        const size = nose.detailDiameter;
        const noseIndex = nose.mesh.count++;
        place(nose, noseIndex, 1.15 + recoil + .11 * sniff, .24 + bob + .058 * sniff, 0,
          size * (1 + .12 * sniff), size * (1 + .33 * sniff), size * (1 + .20 * sniff));
        nose.mesh.setColorAt(noseIndex, color.copy(noseQuiet).lerp(noseAlert, .55 * smell));
      }
      const requestedLength = 1.165 + Math.max(0, agent.spikeLength) * WORLD_SCALE / radius;
      // Use the same clearance as Bevy, including room for the cone's
      // vertical offset when the chassis tilts on a slope.
      const length = Number.isFinite(tipLimit)
        ? Math.min(requestedLength, Math.max(.06 / radiusInWorld, tipLimit / radiusInWorld - 1.19))
        : requestedLength;
      place(spike, index, 1.13 + length / 2, .06, 0, .48, length, .48, SPIKE_TURN);
      if (earsVisible) {
        color.copy(earQuiet).lerp(earAlert, .42 * hearing);
        for (const side of [-1, 1]) {
          const flick = motion && hearing ? hearing * (.25 + .75 * Math.max(0,
            Math.sin(hearingPhase + phase + fraction * TURN / 18 + side * .52)) ** 2) : 0;
          earPitch.copy(EAR_TURN)
            .multiply(earTilt.setFromAxisAngle(FORWARD, side * .26 * flick))
            .multiply(earTilt.setFromAxisAngle(AXLE_AXIS, .19 * flick));
          const earIndex = ear.mesh.count++;
          place(ear, earIndex, -.12 + recoil, .58 + bob + .035 * flick, side * .686,
            .35, ear.detailDiameter, .27, earPitch);
          ear.mesh.setColorAt(earIndex, color);
        }
      }
      if (showDetail(eye, pose)) {
        const showPupils = showDetail(pupil, pose);
        for (let socket = 0; socket < 4; socket++) {
          const forward = (socket < 2 ? .95 : .55) + recoil;
          const up = (socket < 2 ? .73 : .85) + bob;
          const side = socket % 2 ? -.23 : .23;
          const sight = Math.sqrt((signals?.[offset + socket] ?? 0) / 255);
          const opening = motion ? sight : 0;
          const size = eye.detailDiameter * (1 + .32 * opening);
          const eyeIndex = eye.mesh.count++;
          place(eye, eyeIndex, forward, up, side, size, size, size);
          eye.mesh.setColorAt(eyeIndex, color.copy(eyeQuiet).lerp(eyeAlert, sight * .36));
          if (showPupils) {
            const bearing = (signals?.[offset + 6 + socket] ?? 0) * TURN / 255;
            const pupilSize = pupil.detailDiameter * (1 + .42 * opening);
            const reach = size * .45;
            const pupilIndex = pupil.mesh.count++;
            place(pupil, pupilIndex, forward + reach * .55 * Math.cos(bearing),
              up + reach * .835, side - reach * .55 * Math.sin(bearing), pupilSize, pupilSize, pupilSize);
            pupil.mesh.setColorAt(pupilIndex, color.copy(lensQuiet).lerp(lensAlert, .68 * sight));
          }
        }
      }
    }

    for (const { mesh, colored } of parts) {
      if (!mesh) continue;
      if (mesh.count) mesh.instanceMatrix.needsUpdate = true;
      if (colored && mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
    beardCount = beard.mesh?.count ?? 0;
    laidOut = true;
    return { animating, resized };
  }

  function pick(ray, ndc, width, height, camera) {
    if (!lastPoses.size) return null;
    const nearestSurface = ray.intersectObjects(terrain.occluders, false)[0]?.distance ?? Infinity;
    const bodyMesh = shell.mesh;
    if (bodyMesh?.count) {
      bodyMesh.computeBoundingSphere();
      const body = ray.intersectObject(bodyMesh, false)[0];
      if (body && body.distance < nearestSurface) return drawn[body.instanceId].agent.uid;
    }
    // A small screen-space target makes distant creatures selectable. Reject
    // centers hidden by terrain so clicks cannot follow underground silhouettes.
    let best = 13;
    let uid = null;
    for (const pose of lastPoses.values()) {
      center.set(pose.x, pose.y, pose.z).project(camera);
      if (center.z < 0 || center.z > 1) continue;
      const distance = Math.hypot((ndc.x - center.x) * width / 2, (ndc.y - center.y) * height / 2);
      if (distance >= best) continue;
      if (ray.ray.origin.distanceTo(object.position.set(pose.x, pose.y, pose.z)) > nearestSurface + .9) continue;
      best = distance;
      uid = pose.agent.uid;
    }
    return uid;
  }

  function clearCues() {
    signals = undefined;
    paint = undefined;
    sceneTick = undefined;
    burstEvents = visibleEvents = [];
    liveCues = false;
    lastFaceFraction = 0;
    beardCount = 0;
    droplets.visible = false;
    droplets.count = 0;
  }

  function reset() {
    clearCues();
    entries = [];
    drawn.length = 0;
    detailMasks.length = 0;
    for (const { mesh } of parts) if (mesh) mesh.count = 0;
    lastPoses.clear();
    lastBlend = undefined;
    laidOut = false;
    ring.visible = false;
    shadows.clear();
    ringX = undefined;
    ringZ = undefined;
  }

  function observeCues() {
    return { events: visibleEvents, droplets: droplets.count, beards: beardCount };
  }

  return { setAgents, layout, pick, reset, clearCues, observeCues,
    setReflectionIntensity: (intensity) => { shellPaint.envMapIntensity = intensity; },
    pose: (uid) => lastPoses.get(uid), poses: () => lastPoses.values() };
}
