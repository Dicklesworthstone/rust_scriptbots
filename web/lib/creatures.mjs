import * as THREE from "../assets/engine.mjs";

const TURN = 2 * Math.PI;
const closestDelta = (from, to, period) => (((to - from + period / 2) % period + period) % period) - period / 2;
const wrap = (value, period) => ((value + period / 2) % period + period) % period - period / 2;
const UP = new THREE.Vector3(0, 1, 0);
const WHEEL_RADIUS = .235;
const WHEEL_DEPTH = .18;
const WHEEL_HUBS = [[-.48, -.41], [-.48, .42], [.48, -.41], [.48, .42]];
const TIRE_CONTACTS = [-1, 1].flatMap((edge) =>
  [-Math.PI / 3, 0, Math.PI / 3].map((angle) =>
    new THREE.Vector3(edge * WHEEL_DEPTH / 2, -WHEEL_RADIUS * Math.cos(angle), WHEEL_RADIUS * Math.sin(angle))));

export function creatureLayer(scene, terrain) {
  const parts = [
    { geometry: new THREE.SphereGeometry(1, 13, 8), material: new THREE.MeshStandardMaterial({ roughness: .56 }), colored: true },
    { geometry: new THREE.SphereGeometry(1, 11, 7), material: new THREE.MeshStandardMaterial({ color: "#263331", roughness: .84 }) },
    { geometry: new THREE.CylinderGeometry(1, 1, 1, 11).rotateZ(Math.PI / 2), material: new THREE.MeshStandardMaterial({ color: "#303831", roughness: .91 }), copies: 4 },
    { geometry: new THREE.SphereGeometry(1, 8, 5), material: new THREE.MeshBasicMaterial({ color: "#fff2b1" }), copies: 2 },
    { geometry: new THREE.ConeGeometry(1, 1, 7).rotateX(Math.PI / 2), material: new THREE.MeshStandardMaterial({ color: "#d2bd91", roughness: .65 }) },
  ];
  const ringSegments = 64;
  const ringGeometry = new THREE.BufferGeometry();
  const ringPositions = new THREE.BufferAttribute(new Float32Array((ringSegments + 1) * 6), 3);
  ringPositions.setUsage(THREE.DynamicDrawUsage);
  const indices = [];
  for (let i = 0; i < ringSegments * 2; i += 2) indices.push(i, i + 1, i + 2, i + 1, i + 3, i + 2);
  ringGeometry.setIndex(indices);
  ringGeometry.setAttribute("position", ringPositions);
  const ring = new THREE.Mesh(ringGeometry, new THREE.MeshBasicMaterial({ color: "#ffdd72", side: THREE.DoubleSide }));
  ring.frustumCulled = false;
  ring.visible = false;
  scene.add(ring);

  const object = new THREE.Object3D();
  const center = new THREE.Vector3();
  const contact = new THREE.Vector3();
  const hub = new THREE.Vector3();
  const normal = new THREE.Vector3();
  const slope = new THREE.Quaternion();
  const color = new THREE.Color();
  const warm = new THREE.Color("#e3ac66");
  const cool = new THREE.Color("#6bbad2");
  let capacity = 0;
  let entries = [];
  let receivedAt = 0;
  let interpolation = 0;
  let lastPoses = new Map();
  let laidOut = false;

  function reserve(count) {
    if (capacity >= count) return false;
    capacity = 2 ** Math.ceil(Math.log2(Math.max(128, count)));
    for (const part of parts) {
      if (part.mesh) {
        scene.remove(part.mesh);
        part.mesh.dispose();
      }
      part.mesh = new THREE.InstancedMesh(part.geometry, part.material, capacity * (part.copies ?? 1));
      part.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      part.mesh.frustumCulled = false;
      part.mesh.count = 0;
      part.mesh.castShadow = part.colored === true;
      scene.add(part.mesh);
    }
    return true;
  }

  function setAgents(agents, now, animate) {
    const resized = reserve(Math.max(1, agents.length));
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
    return resized;
  }

  function place(part, index, side, altitude, forward, sx, sy, sz, lift = 0) {
    object.position.set(side, altitude, forward).applyQuaternion(object.quaternion).add(center);
    object.position.y += lift;
    object.scale.set(sx, sy, sz);
    object.updateMatrix();
    part.mesh.setMatrixAt(index, object.matrix);
  }

  function placeWheels(wheel, index) {
    let chassisLift = 0;
    for (const [tire, [side, forward]] of WHEEL_HUBS.entries()) {
      hub.set(side, WHEEL_RADIUS, forward).applyQuaternion(object.quaternion).add(center);
      let lift = -Infinity;
      for (const point of TIRE_CONTACTS) {
        contact.copy(point).applyQuaternion(object.quaternion).add(hub);
        lift = Math.max(lift, terrain.surface(contact.x, contact.z) - contact.y);
      }
      // Travel on each hub follows local undulations while the chassis keeps
      // its contour-aligned orientation across the four contacts.
      lift = Math.max(-.12, lift) + .007;
      place(wheel, index * 4 + tire, side, WHEEL_RADIUS, forward, WHEEL_DEPTH, WHEEL_RADIUS, WHEEL_RADIUS, lift);
      chassisLift = Math.max(chassisLift, lift - .045);
    }
    return chassisLift;
  }

  function markSelection(pose) {
    ring.visible = !!pose;
    if (!pose) return;
    for (let i = 0; i <= ringSegments; i++) {
      const angle = TURN * i / ringSegments;
      for (let edge = 0; edge < 2; edge++) {
        const radius = edge ? 1.19 : 1.105;
        const x = pose.x + Math.cos(angle) * radius;
        const z = pose.z + Math.sin(angle) * radius;
        ringPositions.setXYZ(i * 2 + edge, x, terrain.surface(x, z) + .052, z);
      }
    }
    ringPositions.needsUpdate = true;
  }

  function layout(now, selectedUid) {
    const t = interpolation ? Math.min(1, (now - receivedAt) / interpolation) : 1;
    const poses = new Map();
    const [shell, chassis, wheel, eye, spike] = parts;
    let spikes = 0;
    for (let index = 0; index < entries.length; index++) {
      const entry = entries[index];
      const { agent, startX, startZ, startHeading } = entry;
      const x = wrap(startX + closestDelta(startX, entry.x, terrain.sizeX) * t, terrain.sizeX);
      const z = wrap(startZ + closestDelta(startZ, entry.z, terrain.sizeZ) * t, terrain.sizeZ);
      const heading = startHeading + closestDelta(startHeading, entry.heading, TURN) * t;
      const ground = terrain.surface(x, z);
      normal.set(
        terrain.surface(x - .42, z) - terrain.surface(x + .42, z), .84,
        terrain.surface(x, z - .42) - terrain.surface(x, z + .42),
      ).normalize();
      slope.setFromUnitVectors(UP, normal);
      object.quaternion.setFromAxisAngle(UP, Math.PI / 2 - heading).premultiply(slope);
      center.set(x, ground, z);
      const lift = placeWheels(wheel, index);
      center.y += lift;
      place(shell, index, 0, .58, -.09, .53, .33, .71);
      const intensity = agent.boost ? .35 : .15;
      color.setRGB(...agent.color).multiplyScalar(.66).lerp(agent.herbivoreTendency >= .5 ? cool : warm, intensity);
      shell.mesh.setColorAt(index, color);
      place(chassis, index, 0, .35, .08, .46, .19, .78);
      place(eye, index * 2, -.19, .57, .59, .094, .094, .118);
      place(eye, index * 2 + 1, .19, .57, .59, .094, .094, .118);
      const length = Math.min(1, Math.max(0, agent.spikeLength)) * .75;
      if (length > .1) place(spike, spikes++, 0, .385, .60 + length / 2, .09, .09, length);
      poses.set(agent.uid, { x, y: center.y + .54, z, heading, agent });
    }

    shell.mesh.count = chassis.mesh.count = entries.length;
    wheel.mesh.count = entries.length * 4;
    eye.mesh.count = entries.length * 2;
    spike.mesh.count = spikes;
    for (const { mesh } of parts) if (mesh.count) mesh.instanceMatrix.needsUpdate = true;
    if (shell.mesh.instanceColor) shell.mesh.instanceColor.needsUpdate = true;
    lastPoses = poses;
    laidOut = true;
    markSelection(lastPoses.get(selectedUid));
    return t < 1;
  }

  function pick(ray, ndc, width, height, camera) {
    if (!parts[0].mesh?.count) return null;
    const nearestSurface = ray.intersectObjects(terrain.occluders, false)[0]?.distance ?? Infinity;
    parts[0].mesh.computeBoundingSphere();
    const body = ray.intersectObject(parts[0].mesh, false)[0];
    if (body && body.distance < nearestSurface) return entries[body.instanceId].agent.uid;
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

  return { setAgents, layout, pick, pose: (uid) => lastPoses.get(uid), poses: () => lastPoses.values() };
}
