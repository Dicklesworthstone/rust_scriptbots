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
    { meshType: 6, material: material("#d8edf5", .35), copies: 4 },
    { meshType: 6, material: material("#18202a", .47), copies: 4 },
    { meshType: 6, material: material("#3e7485", .46), copies: 2 },
    { meshType: 6, material: material("#60b5a4", .53) },
  ];
  const ringTemplate = meshes.get(7);
  const rim = ringTemplate.getAttribute("position");
  const ringGeometry = ringTemplate.clone();
  const ringPositions = ringGeometry.getAttribute("position");
  ringPositions.setUsage(THREE.DynamicDrawUsage);
  const ring = new THREE.Mesh(ringGeometry, new THREE.MeshBasicMaterial({
    color: "#a7d5dc", vertexColors: true, side: THREE.DoubleSide,
  }));
  ring.frustumCulled = false;
  ring.visible = false;
  scene.add(ring);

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
  const tirePoints = [-1, 1].flatMap((side) => [-Math.PI / 3, 0, Math.PI / 3].map((angle) =>
    new THREE.Vector3(.45 * Math.sin(angle), -.45 * Math.cos(angle), side * .084).multiplyScalar(radius)));
  let capacity = 0;
  let entries = [];
  let receivedAt = 0;
  let interpolation = 0;
  let lastPoses = new Map();
  const drawn = [];
  let laidOut = false;

  function reserve(count) {
    if (capacity >= count) return false;
    capacity = 2 ** Math.ceil(Math.log2(Math.max(128, count)));
    for (const part of parts) {
      if (part.mesh) {
        scene.remove(part.mesh);
        part.mesh.dispose();
      }
      part.mesh = new THREE.InstancedMesh(meshes.get(part.meshType), part.material, capacity * (part.copies ?? 1));
      part.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      part.mesh.frustumCulled = false;
      part.mesh.count = 0;
      part.mesh.castShadow = part.meshType === 0 || part.meshType === 3 || part.meshType === 5;
      scene.add(part.mesh);
    }
    return true;
  }

  function setAgents(agents, now, animate) {
    interpolation = animate && laidOut ? THREE.MathUtils.clamp(now - receivedAt, 25, 90) : 0;
    receivedAt = now;
    entries = agents.map((agent) => {
      const [x, z] = terrain.point(agent.position);
      const previous = lastPoses.get(agent.uid);
      return {
        agent, x, z, heading: agent.heading,
        startX: previous?.x ?? x, startZ: previous?.z ?? z, startHeading: previous?.heading ?? agent.heading,
      };
    });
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

  function placeWheels(wheel, joint, index) {
    for (const [tire, sign] of [-1, 1].entries()) {
      const side = sign * .9856;
      hub.set(0, -.46, side).multiplyScalar(radius).applyQuaternion(rootRotation).add(center);
      let lift = -Infinity;
      for (const point of tirePoints) {
        contact.copy(point).applyQuaternion(rootRotation).add(hub);
        lift = Math.max(lift, terrain.surface(contact.x, contact.z) - contact.y);
      }
      // Travel on each hub follows local undulations while the chassis keeps
      // its contour-aligned orientation across the four contacts.
      lift = Math.max(-radius * .24, lift) + radius * .018;
      place(wheel, index * 2 + tire, 0, -.46, side, .75, .4, .75, AXLE_TURN, lift);
      place(joint, index * 2 + tire, 0, -.46, sign * 1.055, .35, .35, .35, null, lift);
      joint.mesh.setColorAt(index * 2 + tire, color);
    }
  }

  function markSelection(pose) {
    ring.visible = !!pose;
    if (!pose) return;
    for (let i = 0; i < rim.count; i++) {
      const x = pose.x + rim.getX(i) * radius * 1.65;
      const z = pose.z + rim.getZ(i) * radius * 1.65;
      ringPositions.setXYZ(i, x, terrain.surface(x, z) + .014, z);
    }
    ringPositions.needsUpdate = true;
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

  function layout(now, selectedUid, camera, follow) {
    const t = interpolation ? Math.min(1, (now - receivedAt) / interpolation) : 1;
    const poses = new Map();
    for (const entry of entries) {
      const { agent, startX, startZ, startHeading } = entry;
      const x = wrap(startX + closestDelta(startX, entry.x, terrain.sizeX) * t, terrain.sizeX);
      const z = wrap(startZ + closestDelta(startZ, entry.z, terrain.sizeZ) * t, terrain.sizeZ);
      const heading = startHeading + closestDelta(startHeading, entry.heading, TURN) * t;
      poses.set(agent.uid, { x, y: terrain.surface(x, z) + radius * .93, z, heading, agent });
    }
    const selected = poses.get(selectedUid);
    if (selected && follow) camera = follow(selected);
    if (camera) {
      camera.updateMatrixWorld();
      viewProjection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      frustum.setFromProjectionMatrix(viewProjection, camera.coordinateSystem, camera.reversedDepth);
    }
    if (sun?.castShadow) shadowDirection.subVectors(sun.target.position, sun.position);
    else shadowDirection.set(0, 0, 0);
    drawn.length = 0;
    for (const pose of poses.values()) {
      if (!camera || inView(pose)) drawn.push(pose);
    }
    const resized = reserve(Math.max(1, drawn.length));
    const [shell, stripe, mouth, wheel, joint, spike, eye, pupil, ear, nose] = parts;
    for (let index = 0; index < drawn.length; index++) {
      const { x, y, z, heading, agent } = drawn[index];
      normal.set(
        terrain.surface(x - radius, z) - terrain.surface(x + radius, z), radius * 2,
        terrain.surface(x, z - radius) - terrain.surface(x, z + radius),
      ).normalize();
      slope.setFromUnitVectors(UP, normal);
      rootRotation.setFromAxisAngle(UP, terrain.kind === "desktop" ? heading : -heading).premultiply(slope);
      center.set(x, y, z);
      color.setRGB(...agent.color, THREE.SRGBColorSpace)
        .lerp(agent.herbivoreTendency >= .5 ? cool : warm, .60);
      placeWheels(wheel, joint, index);
      place(shell, index, 0, 0, 0, 1.76, 2.35 / 2.6, 1.76, BODY_TURN);
      shell.mesh.setColorAt(index, color);
      place(stripe, index, 0, 0, 0, 1, 1, 1);
      stripe.mesh.setColorAt(index, color.lerp(stripeLight, .64));
      place(mouth, index, 0, 0, 0, 1, 1, 1);
      place(nose, index, 1.15, .24, 0, .30, .30, .30);
      const length = 1.165 + Math.max(0, agent.spikeLength) * WORLD_SCALE / radius;
      place(spike, index, 1.13 + length / 2, .06, 0, .48, length, .48, SPIKE_TURN);
      for (const [sideIndex, side] of [-1, 1].entries()) {
        place(ear, index * 2 + sideIndex, -.12, .58, side * .686, .35, .69, .27, EAR_TURN);
      }
      for (let socket = 0; socket < 4; socket++) {
        const [forward, up] = socket < 2 ? [.95, .73] : [.55, .85];
        const side = socket % 2 ? -.23 : .23;
        place(eye, index * 4 + socket, forward, up, side, .18, .18, .18);
        place(pupil, index * 4 + socket, forward + .041, up + .065, side, .08, .08, .08);
      }
    }

    for (const { mesh, copies, colored } of parts) {
      mesh.count = drawn.length * (copies ?? 1);
      if (mesh.count) mesh.instanceMatrix.needsUpdate = true;
      if (colored && mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
    lastPoses = poses;
    laidOut = true;
    markSelection(selected);
    return { animating: t < 1, resized };
  }

  function pick(ray, ndc, width, height, camera) {
    if (!lastPoses.size) return null;
    const nearestSurface = ray.intersectObjects(terrain.occluders, false)[0]?.distance ?? Infinity;
    const shell = parts[0].mesh;
    if (shell?.count) {
      shell.computeBoundingSphere();
      const body = ray.intersectObject(shell, false)[0];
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

  function reset() {
    entries = [];
    drawn.length = 0;
    for (const { mesh } of parts) if (mesh) mesh.count = 0;
    lastPoses.clear();
    laidOut = false;
    ring.visible = false;
  }

  return { setAgents, layout, pick, reset, pose: (uid) => lastPoses.get(uid), poses: () => lastPoses.values() };
}
