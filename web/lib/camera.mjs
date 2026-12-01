import * as THREE from "../assets/engine.mjs";

const UP = new THREE.Vector3(0, 1, 0);
const DOWN = new THREE.Vector3(0, 0, -1);
const RIGHT = new THREE.Vector3(1, 0, 0);
const MIN_TILT = 6 * Math.PI / 180;
const MAX_TILT = 87 * Math.PI / 180;

export function meadowCamera(canvas, camera, terrain, { pick, clear, moved }) {
  const focus = new THREE.Vector3();
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const forward = new THREE.Vector3();
  const right = new THREE.Vector3();
  const offset = new THREE.Vector3();
  const yaw = new THREE.Quaternion();
  const pitch = new THREE.Quaternion();
  const touches = new Map();
  let drag = null;
  let followPosition = null;

  function ray(x, y) {
    const rect = canvas.getBoundingClientRect();
    pointer.set(2 * (x - rect.left) / rect.width - 1, 1 - 2 * (y - rect.top) / rect.height);
    camera.updateMatrixWorld();
    raycaster.setFromCamera(pointer, camera);
    return raycaster;
  }

  function hit(x, y) {
    return ray(x, y).intersectObject(terrain.mesh, false)[0];
  }

  function pivotAt(x, y) {
    return hit(x, y)?.point ?? focus.clone();
  }

  function aboveGround(position) {
    return position.y >= terrain.surface(position.x, position.z) + 1.15;
  }

  function orbit(dx, dy, pivot, scale = 1) {
    forward.copy(DOWN).applyQuaternion(camera.quaternion);
    const tilt = Math.asin(THREE.MathUtils.clamp(-forward.y, -1, 1));
    const change = THREE.MathUtils.clamp(tilt + dy * .006 * scale, MIN_TILT, MAX_TILT) - tilt;
    yaw.setFromAxisAngle(UP, -dx * .006 * scale);
    right.copy(RIGHT).applyQuaternion(camera.quaternion).applyQuaternion(yaw);
    pitch.setFromAxisAngle(right, -change).multiply(yaw);
    offset.copy(camera.position).sub(pivot).applyQuaternion(pitch).add(pivot);
    if (aboveGround(offset)) {
      camera.position.copy(offset);
      camera.quaternion.premultiply(pitch);
      // The picked surface stays under the original drag point. Move the
      // camera's center in the same rotation so later pans and fits are stable.
      focus.sub(pivot).applyQuaternion(pitch).add(pivot);
    }
    moved(false);
  }

  function pan(dx, dy, scale = 1) {
    right.copy(RIGHT).applyQuaternion(camera.quaternion);
    right.y = 0;
    right.normalize();
    forward.crossVectors(UP, right).normalize();
    const units = 2 * camera.position.distanceTo(focus) * Math.tan(camera.fov * Math.PI / 360)
      / Math.max(1, canvas.clientHeight);
    offset.copy(right).multiplyScalar(-dx).addScaledVector(forward, dy).multiplyScalar(units * scale);
    const limitX = terrain.sizeX * .57;
    const limitZ = terrain.sizeZ * .57;
    offset.x = THREE.MathUtils.clamp(focus.x + offset.x, -limitX, limitX) - focus.x;
    offset.z = THREE.MathUtils.clamp(focus.z + offset.z, -limitZ, limitZ) - focus.z;
    focus.add(offset);
    camera.position.add(offset);
    camera.position.y = Math.max(camera.position.y, terrain.surface(camera.position.x, camera.position.z) + 1.15);
    moved(true);
  }

  function zoom(delta, pivot) {
    const range = camera.position.distanceTo(focus);
    const target = THREE.MathUtils.clamp(range * Math.exp(delta), 3.3, terrain.sizeX * 1.65);
    const factor = target / range;
    offset.copy(camera.position).sub(pivot).multiplyScalar(factor).add(pivot);
    if (aboveGround(offset)) {
      camera.position.copy(offset);
      focus.sub(pivot).multiplyScalar(factor).add(pivot);
    }
    moved(false);
  }

  function preset(view) {
    const fitted = terrain.sizeX * Math.max(.84, .8 / camera.aspect);
    if (view === "overhead") {
      focus.set(0, 0, 0);
      camera.position.set(0, fitted, fitted * .03);
    } else if (view === "frame") {
      focus.set(0, 1, 0);
      camera.position.set(fitted * -.22, fitted * .67, fitted * .55);
    } else {
      focus.set(-6, 1.7, -1.8);
      const portrait = camera.aspect < .9 ? .89 : 1;
      camera.position.copy(focus).addScaledVector(offset.set(-33, 38, 49), portrait);
    }
    camera.up.copy(UP);
    camera.lookAt(focus);
    followPosition = null;
  }

  function follow(x, y, z) {
    if (!followPosition) {
      followPosition = new THREE.Vector3(x, y, z);
      focus.copy(followPosition);
      offset.copy(DOWN).applyQuaternion(camera.quaternion).multiplyScalar(19);
      camera.position.copy(focus).sub(offset);
    } else {
      offset.set(x, y, z).sub(followPosition);
      focus.add(offset);
      camera.position.add(offset);
      followPosition.set(x, y, z);
    }
    if (!aboveGround(camera.position)) {
      camera.position.y = terrain.surface(camera.position.x, camera.position.z) + 1.15;
      camera.lookAt(focus);
    }
  }

  function stopFollowing() { followPosition = null; }

  function fingers() {
    const [a, b] = touches.values();
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, span: Math.hypot(a.x - b.x, a.y - b.y) };
  }

  canvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 && event.button !== 2 && event.button !== 1) return;
    canvas.focus({ preventScroll: true });
    canvas.setPointerCapture(event.pointerId);
    if (event.pointerType === "touch") {
      touches.set(event.pointerId, { x: event.clientX, y: event.clientY });
      if (touches.size > 1) { drag = null; return; }
    } else if (drag) return;
    drag = {
      id: event.pointerId, x: event.clientX, y: event.clientY,
      startX: event.clientX, startY: event.clientY, button: event.button,
      pivot: pivotAt(event.clientX, event.clientY), moved: false,
    };
  });

  canvas.addEventListener("pointermove", (event) => {
    const { clientX: x, clientY: y } = event;
    if (touches.has(event.pointerId)) {
      const before = touches.size === 2 ? fingers() : null;
      touches.set(event.pointerId, { x, y });
      if (before) {
        const after = fingers();
        pan(after.x - before.x, after.y - before.y);
        if (before.span > 6 && after.span > 6) zoom(Math.log(before.span / after.span), pivotAt(after.x, after.y));
        return;
      }
    }
    if (drag?.id !== event.pointerId) return;
    if (!drag.moved && Math.hypot(x - drag.startX, y - drag.startY) < 4) return;
    drag.moved = true;
    const dx = x - drag.x;
    const dy = y - drag.y;
    const scale = event.ctrlKey ? .25 : 1;
    drag.x = x;
    drag.y = y;
    if (drag.button !== 0) pan(dx, dy, scale);
    else if (event.altKey) zoom(dy * .013 * scale, drag.pivot);
    else orbit(dx, dy, drag.pivot, scale);
  });

  function release(event) {
    touches.delete(event.pointerId);
    if (drag?.id !== event.pointerId) return;
    if (event.type === "pointerup" && drag.button === 0 && !drag.moved) {
      pick(ray(event.clientX, event.clientY), pointer, canvas.clientWidth, canvas.clientHeight);
    }
    drag = null;
  }
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) canvas.addEventListener(type, release);
  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    const multiplier = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1;
    const delta = THREE.MathUtils.clamp(event.deltaY * multiplier, -280, 280);
    zoom(delta * (event.ctrlKey ? .0005 : .0018), pivotAt(event.clientX, event.clientY));
  }, { passive: false });

  canvas.addEventListener("keydown", (event) => {
    const step = event.ctrlKey ? 8 : 32;
    if (event.key === "ArrowLeft") pan(step, 0);
    else if (event.key === "ArrowRight") pan(-step, 0);
    else if (event.key === "ArrowUp") pan(0, step);
    else if (event.key === "ArrowDown") pan(0, -step);
    else if (["+", "="].includes(event.key)) zoom(-.12, focus.clone());
    else if (event.key === "-") zoom(.12, focus.clone());
    else if (event.key === "Escape") clear();
    else return;
    event.preventDefault();
  });

  return { preset, follow, stopFollowing, focus, groundPoint: (x, y) => hit(x, y)?.point };
}
