import * as THREE from "../assets/engine.mjs";
import { WORLD_SCALE } from "./native-scene.mjs";

const TURN = 2 * Math.PI;
const closestDelta = (from, to, period) => (((to - from + period / 2) % period + period) % period) - period / 2;
const wrap = (value, period) => ((value + period / 2) % period + period) % period - period / 2;
const UP = new THREE.Vector3(0, 1, 0);
const BODY_TURN = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI / 2);
const SPIKE_TURN = BODY_TURN.clone().invert();
const AXLE_TURN = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2);
const EAR_TURN = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), .38);
const SIGNALS_PER_CREATURE = 6;
const HURT_TICKS = 13;
const CHEW_TICKS = 23;
const MAX_DROPLETS = 144;
// Draw fatal combat and carcass feeding first if a crowded view fills the pool.
const BURSTS = {
  kill: { ticks: 26, drops: 9, color: "#a42a35", spread: 2.7, priority: 0 },
  hit: { ticks: 10, drops: 2, color: "#cb5048", spread: 1.25, priority: 2 },
  carcass: { ticks: 12, drops: 4, color: "#bc7848", spread: .66, priority: 1 },
  graze: { ticks: 9, drops: 2, color: "#a4ad60", spread: .55, priority: 3 },
};

export function creatureLayer(scene, terrain, assets, radiusInWorld = 10, sun) {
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
  const parts = [
    { meshType: 0, material: material("#ffffff", .31, true), colored: true },
    { meshType: 1, material: material("#ffffff", .38), colored: true },
    { meshType: 2, material: material("#243629", .73) },
    { meshType: 3, material: material("#182334", .81, true), copies: 2 },
    { meshType: 4, material: material("#ffffff", .47), copies: 2, colored: true },
    { meshType: 5, material: new THREE.MeshBasicMaterial({ vertexColors: true }) },
    { meshType: 6, material: material("#ffffff", .35), copies: 4, detailDiameter: .18, colored: true },
    { meshType: 6, material: material("#18202a", .47), copies: 4, detailDiameter: .08 },
    { meshType: 6, material: material("#3e7485", .46), copies: 2, detailDiameter: .69 },
    { meshType: 6, material: material("#ffffff", .53), detailDiameter: .30, colored: true },
    { meshType: 8, material: material("#f7f2df", .92), detailDiameter: .60 },
  ];
  const [shell, stripe, mouth, wheel, joint, spike, eye, pupil, ear, nose, beard] = parts;
  beard.material.emissive.set("#24211c");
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
  const droplets = new THREE.InstancedMesh(new THREE.SphereGeometry(.5, 7, 5),
    material("#ffffff", .74), MAX_DROPLETS);
  droplets.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  droplets.frustumCulled = false;
  droplets.visible = false;
  droplets.count = 0;
  scene.add(droplets);
  const reducedMotion = globalThis.matchMedia?.("(prefers-reduced-motion: reduce)");
  let ringX;
  let ringZ;

  const object = new THREE.Object3D();
  const rootRotation = new THREE.Quaternion();
  const center = new THREE.Vector3();
  const contact = new THREE.Vector3();
  const hub = new THREE.Vector3();
  const normal = new THREE.Vector3();
  const slope = new THREE.Quaternion();
  const color = new THREE.Color();
  const warm = new THREE.Color("#a8666a");
  const cool = new THREE.Color("#468ea5");
  const stripeLight = new THREE.Color("#dfedee");
  const damageTint = new THREE.Color("#e55d4a");
  const eyeQuiet = new THREE.Color("#d8edf5");
  const eyeAlert = new THREE.Color("#8debd8");
  const noseQuiet = new THREE.Color("#60b5a4");
  const noseAlert = new THREE.Color("#a4d673");
  const effectColors = Object.fromEntries(Object.entries(BURSTS).map(([kind, { color }]) => [kind, new THREE.Color(color)]));
  const tirePoints = [-1, 1].flatMap((side) => [-Math.PI / 3, 0, Math.PI / 3].map((angle) =>
    new THREE.Vector3(.45 * Math.sin(angle), -.45 * Math.cos(angle), side * .084).multiplyScalar(radius)));
  let entries = [];
  let receivedAt = 0;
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
  let sceneTick;
  let visibleEvents = [];
  let burstEvents = [];
  let liveCues = false;
  let sniffPhase = 0;
  let chewPhase = 0;
  let beardCount = 0;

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
      part.mesh.castShadow = part.meshType === 0 || part.meshType === 3 || part.meshType === 5;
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
    const elapsed = sceneTick === undefined ? 0 : Number(nextTick - sceneTick);
    sceneTick = nextTick;
    sniffPhase = Number(nextTick % 144n) * TURN / 36;
    chewPhase = Number(nextTick % 8n) * Math.PI / 8;
    signals = cues?.signals?.length === agents.length * SIGNALS_PER_CREATURE ? cues.signals : undefined;
    const measureLoss = playing && liveCues && elapsed > 0 && elapsed <= HURT_TICKS;
    liveCues = playing;
    const impulses = new Map();
    burstEvents = [];
    for (const event of cues?.events ?? []) {
      const recipe = BURSTS[event.kind];
      if (!recipe) continue;
      const age = Number(nextTick - BigInt(event.tick));
      const lifetime = event.kind === "kill" ? recipe.ticks : event.kind === "hit" ? HURT_TICKS : CHEW_TICKS;
      if (age < 0 || age >= lifetime) continue;
      if (age < recipe.ticks) {
        const [x, z] = terrain.point(event.position);
        burstEvents.push({ event, recipe, age, x, y: terrain.surface(x, z), z });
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
      return {
        agent, x, z, heading: agent.heading, tipLimit: tipLimits?.[index],
        startX: previous?.x ?? x, startZ: previous?.z ?? z, startHeading: previous?.heading ?? agent.heading,
        hurt: Math.max(impulse?.hurt ?? 0, loss > .002 ? Math.min(.75, loss * 6) : 0), meal: impulse?.meal,
      };
    });
  }

  function drawBursts(now, camera, focalRadius) {
    const moving = liveCues && !reducedMotion?.matches;
    const elapsed = moving ? Math.max(0, (now - receivedAt) * .06) : 0;
    let animating = false;
    droplets.count = 0;
    visibleEvents = [];
    for (const { event, recipe, age, x, y, z } of burstEvents) {
      if (droplets.count + recipe.drops > MAX_DROPLETS) break;
      const progress = (age + elapsed) / recipe.ticks;
      if (progress >= 1) continue;
      if (camera) {
        // A burst's entire ballistic arc stays within this box.
        viewBounds.min.set(x - 4 * radius, y - radius, z - 4 * radius);
        viewBounds.max.set(x + 4 * radius, y + 3 * radius, z + 4 * radius);
        if (!frustum.intersectsBox(viewBounds)) continue;
        if (event.kind === "graze" && (camera.isPerspectiveCamera
          ? perspectiveRadius({ x, y, z }, camera, focalRadius) : focalRadius) < 6) continue;
      }
      const meal = event.kind === "carcass" || event.kind === "graze";
      const [dx, dy] = event.direction;
      const dz = terrain.kind === "desktop" ? -dy : dy;
      const advance = meal ? 1.7 - .7 * progress : 0;
      for (let i = 0; i < recipe.drops; i++) {
        const seed = event.ordinal * .61 + i * 2.399963;
        const scatter = .5 + .5 * Math.sin(seed * 4.37);
        const angle = seed + (.5 - scatter) * 1.6;
        const travel = .08 + scatter * .32 + (.22 + scatter * .72) * recipe.spread * progress;
        const px = x + radius * (dx * advance + Math.cos(angle) * travel);
        const pz = z + radius * (dz * advance + Math.sin(angle) * travel);
        const lift = meal ? .93 + Math.sin(angle) * .26 : .54 + scatter * .34 + progress * (2.56 - 4 * progress);
        const py = Math.max(terrain.surface(px, pz) + radius * .08, y + radius * lift);
        const size = radius * (meal ? .17 : event.kind === "kill" ? .25 : .19)
          * (1 - progress * .8) * (.68 + (i % 3) * .23);
        object.position.set(px, py, pz);
        object.quaternion.identity();
        object.scale.set(size, size * (meal ? 1 : 1.35), size);
        object.updateMatrix();
        droplets.setMatrixAt(droplets.count, object.matrix);
        droplets.setColorAt(droplets.count++, effectColors[event.kind]);
      }
      visibleEvents.push({ kind: event.kind, uid: event.uid, tick: event.tick });
      // Grazing follows the regular scene frames. Rare, short combat and
      // carcass bursts can request extra frames when visible.
      animating ||= moving && event.kind !== "graze";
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
      supports[offset + 4] = wheelLift(-.9856);
      supports[offset + 5] = wheelLift(.9856);
      supportReady[index] = 1;
    }
    return offset + 4;
  }

  function placeWheels(index, offset) {
    for (const [tire, sign] of [-1, 1].entries()) {
      const side = sign * .9856;
      // Travel on each hub follows local undulations while the chassis keeps
      // its contour-aligned orientation across the four contacts.
      const lift = supports[offset + tire];
      place(wheel, index * 2 + tire, 0, -.46, side, .75, .4, .75, AXLE_TURN, lift);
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
    // All four types of detail spheres fit within 1.5 radii of the pose.
    // Use their nearest possible depth and include off-axis magnification.
    const reach = 1.5 * radius;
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
        hurt: entry.hurt, meal: entry.meal,
      });
    }
    return poses;
  }

  function layout(now, selectedUid, camera, follow, width, height) {
    const t = interpolation ? THREE.MathUtils.clamp((now - receivedAt) / interpolation, 0, 1) : 1;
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
    let instancesChanged = !laidOut || projectionChanged;
    for (const part of details) part.visibleCount = 0;
    for (const pose of poses.values()) {
      if (camera && !inView(pose)) continue;
      pose.detailPixels = pose === selected ? Infinity
        : perspective ? perspectiveRadius(pose, camera, focalRadius) : focalRadius;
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
    const animating = drawBursts(now, camera, focalRadius) || t < 1;
    markSelection(selected);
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
      const motion = !reducedMotion?.matches;
      const recoil = motion ? -.14 * hurt : 0;
      const bob = motion ? .06 * hurt : 0;
      const meal = pose.meal;
      const bite = meal && motion
        ? Math.abs(Math.cos(chewPhase + pose.index)) * (1 - meal.age / CHEW_TICKS)
          * (meal.kind === "carcass" ? 1 : .52) : 0;
      const wheelOffset = alignWithTerrain(pose);
      color.setRGB(...agent.color, THREE.SRGBColorSpace)
        .lerp(agent.herbivoreTendency >= .5 ? cool : warm, .60).lerp(damageTint, .43 * hurt);
      placeWheels(index, wheelOffset);
      place(shell, index, recoil, bob, 0, 1.76, 2.35 / 2.6, 1.76, BODY_TURN);
      shell.mesh.setColorAt(index, color);
      place(stripe, index, recoil, bob, 0, 1, 1, 1);
      stripe.mesh.setColorAt(index, color.lerp(stripeLight, .64));
      place(mouth, index, recoil + .075 * bite, bob + .44 * bite, 0, 1, 1 + 1.4 * bite, 1);
      if (showDetail(beard, pose)) {
        const growth = Math.sqrt(signals[offset + 5] / 255);
        const length = .1 + .46 * growth;
        place(beard, beard.mesh.count++, 1.08 + recoil, -.31 - length / 2 + bob,
          0, .35, length, .38 + .64 * growth);
      }
      if (showDetail(nose, pose)) {
        const smell = Math.sqrt((signals?.[offset + 4] ?? 0) / 255);
        const sniff = motion && smell
          ? Math.max(0, Math.sin(sniffPhase + Number(agent.uid.slice(-4)) * 2.399963)) ** 4 * smell : 0;
        const size = nose.detailDiameter * (1 + .26 * sniff);
        const noseIndex = nose.mesh.count++;
        place(nose, noseIndex, 1.15 + recoil + .12 * sniff, .24 + bob + .055 * sniff, 0, size, size, size);
        nose.mesh.setColorAt(noseIndex, color.copy(noseQuiet).lerp(noseAlert, .55 * smell));
      }
      const requestedLength = 1.165 + Math.max(0, agent.spikeLength) * WORLD_SCALE / radius;
      // Use the same clearance as Bevy, including room for the cone's
      // vertical offset when the chassis tilts on a slope.
      const length = Number.isFinite(tipLimit)
        ? Math.min(requestedLength, Math.max(.06 / radiusInWorld, tipLimit / radiusInWorld - 1.19))
        : requestedLength;
      place(spike, index, 1.13 + length / 2, .06, 0, .48, length, .48, SPIKE_TURN);
      if (showDetail(ear, pose)) {
        for (const side of [-1, 1]) {
          place(ear, ear.mesh.count++, -.12 + recoil, .58 + bob, side * .686, .35, ear.detailDiameter, .27, EAR_TURN);
        }
      }
      if (showDetail(eye, pose)) {
        const showPupils = showDetail(pupil, pose);
        for (let socket = 0; socket < 4; socket++) {
          const forward = (socket < 2 ? .95 : .55) + recoil;
          const up = (socket < 2 ? .73 : .85) + bob;
          const side = socket % 2 ? -.23 : .23;
          const sight = (signals?.[offset + socket] ?? 0) / 255;
          const opening = motion ? sight : 0;
          const size = eye.detailDiameter * (1 + .32 * opening);
          const eyeIndex = eye.mesh.count++;
          place(eye, eyeIndex, forward, up, side, size, size, size);
          eye.mesh.setColorAt(eyeIndex, color.copy(eyeQuiet).lerp(eyeAlert, sight * .8));
          if (showPupils) {
            const size = pupil.detailDiameter * (1 + .28 * opening);
            place(pupil, pupil.mesh.count++, forward + .041, up + .065 + .028 * opening, side, size, size, size);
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
    sceneTick = undefined;
    burstEvents = visibleEvents = [];
    liveCues = false;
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
    ringX = undefined;
    ringZ = undefined;
  }

  function observeCues() {
    return { events: visibleEvents, droplets: droplets.count, beards: beardCount };
  }

  return { setAgents, layout, pick, reset, clearCues, observeCues,
    pose: (uid) => lastPoses.get(uid), poses: () => lastPoses.values() };
}
