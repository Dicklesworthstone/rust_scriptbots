import * as THREE from "../assets/engine.mjs";

const UP = new THREE.Vector3(0, 1, 0);
const DOWN = new THREE.Vector3(0, 0, -1);
const RIGHT = new THREE.Vector3(1, 0, 0);
const MIN_TILT = 6 * Math.PI / 180;
const MAX_TILT = 87 * Math.PI / 180;

export function meadowCamera(canvas, terrain, { pick, clear, moved }) {
  const perspective = new THREE.PerspectiveCamera(43, 1, .08, 520);
  const orthographic = new THREE.OrthographicCamera(-1, 1, 1, -1, .12, 520);
  let camera = perspective;
  const tangent = Math.tan(perspective.fov * Math.PI / 360);
  const focus = new THREE.Vector3();
  const raycaster = new THREE.Raycaster();
  const dragRaycaster = new THREE.Raycaster();
  const dragFocus = new THREE.Vector3();
  const waterPlane = new THREE.Plane(UP, -terrain.waterLevel);
  const pointer = new THREE.Vector2();
  const forward = new THREE.Vector3();
  const right = new THREE.Vector3();
  const offset = new THREE.Vector3();
  const yaw = new THREE.Quaternion();
  const pitch = new THREE.Quaternion();
  const touches = new Map();
  const movedTouches = new Set();
  const listeners = new AbortController();
  let drag = null;
  let followPosition = null;
  let eventSite = false;
  let replaySpace = 0;
  let framingDirection = null;
  let gesture = null;
  let touchUpdate = 0;

  terrain.mesh.geometry.computeBoundingBox();
  const peak = terrain.mesh.geometry.boundingBox.max.y;
  const vertices = terrain.mesh.geometry.getAttribute("position");

  function viewHeight() {
    return 2 * camera.position.distanceTo(focus) * tangent;
  }

  function updateProjection() {
    if (camera.isOrthographicCamera) {
      const half = viewHeight() / 2;
      camera.top = half;
      camera.bottom = -half;
      camera.left = -half * perspective.aspect;
      camera.right = half * perspective.aspect;
    } else {
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if ((followPosition || eventSite) && width && height) {
        const portrait = perspective.aspect < .82 || replaySpace > 0;
        const shift = replaySpace ? Math.min(replaySpace / 2, height * .36) : height * .25;
        perspective.setViewOffset(width, height, portrait ? 0 : -Math.round(width * .12),
          portrait ? Math.round(shift) : 0, width, height);
      } else if (perspective.view?.enabled) {
        perspective.clearViewOffset();
      }
    }
    camera.updateProjectionMatrix();
  }

  function ray(x, y, cursor = raycaster) {
    const rect = canvas.getBoundingClientRect();
    pointer.set(2 * (x - rect.left) / rect.width - 1, 1 - 2 * (y - rect.top) / rect.height);
    camera.updateMatrixWorld();
    cursor.setFromCamera(pointer, camera);
    return cursor;
  }

  function hit(cursor) {
    const ground = cursor.intersectObjects(terrain.occluders, false)[0];
    if (terrain.waterMesh) {
      const wet = cursor.intersectObject(terrain.waterMesh, false)[0];
      return wet && (!ground || wet.distance < ground.distance) ? wet : ground;
    }
    const water = cursor.ray.intersectPlane(waterPlane, new THREE.Vector3());
    if (water && terrain.ground(water.x, water.z) < terrain.waterLevel) {
      const distance = cursor.ray.origin.distanceTo(water);
      if (!ground || distance < ground.distance) return { point: water };
    }
    return ground;
  }

  function pivotAt(x, y) {
    return hit(ray(x, y))?.point ?? focus.clone();
  }

  function aboveGround(position) {
    return position.y >= terrain.surface(position.x, position.z) + .62;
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
      framingDirection = null;
      camera.position.copy(offset);
      camera.quaternion.premultiply(pitch);
      // The picked surface stays under the original drag point. Move the
      // camera's center in the same rotation so later pans and fits are stable.
      focus.sub(pivot).applyQuaternion(pitch).add(pivot);
    }
    moved(false);
  }

  function pan(dx, dy, scale = 1) {
    framingDirection = null;
    right.copy(RIGHT).applyQuaternion(camera.quaternion);
    right.y = 0;
    right.normalize();
    forward.crossVectors(UP, right).normalize();
    const units = viewHeight() / Math.max(1, canvas.clientHeight);
    offset.copy(right).multiplyScalar(-dx).addScaledVector(forward, dy).multiplyScalar(units * scale);
    const limitX = terrain.sizeX * .57;
    const limitZ = terrain.sizeZ * .57;
    offset.x = THREE.MathUtils.clamp(focus.x + offset.x, -limitX, limitX) - focus.x;
    offset.z = THREE.MathUtils.clamp(focus.z + offset.z, -limitZ, limitZ) - focus.z;
    focus.add(offset);
    camera.position.add(offset);
    camera.position.y = Math.max(camera.position.y, terrain.surface(camera.position.x, camera.position.z) + .62);
    updateProjection();
    moved(true);
  }

  function zoom(delta, pivot) {
    const range = camera.position.distanceTo(focus);
    const target = THREE.MathUtils.clamp(range * Math.exp(delta), 3.3, terrain.sizeX * 2.2);
    const factor = target / range;
    offset.copy(camera.position).sub(pivot).multiplyScalar(factor).add(pivot);
    if (aboveGround(offset)) {
      framingDirection = null;
      camera.position.copy(offset);
      focus.sub(pivot).multiplyScalar(factor).add(pivot);
      updateProjection();
    }
    moved(false);
  }

  function frameBounds(direction) {
    focus.set(0, (peak + terrain.waterLevel) / 2, 0);
    camera.position.copy(focus).add(direction);
    camera.lookAt(focus);
    const vertical = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
    right.copy(RIGHT).applyQuaternion(camera.quaternion);
    let distance = 0;
    function include(x, y, z) {
      offset.set(x, y, z).sub(focus);
      const fit = Math.max(Math.abs(offset.dot(vertical)), Math.abs(offset.dot(right)) / perspective.aspect) / tangent;
      const depth = camera.isPerspectiveCamera ? offset.dot(direction) : 0;
      distance = Math.max(distance, fit * 1.14 + depth);
    }
    // Keep the entire simulation domain visible, including creatures on
    // water. Extend the fit to actual land beyond its boundaries.
    for (const x of [-terrain.sizeX / 2, terrain.sizeX / 2]) {
      for (const z of [-terrain.sizeZ / 2, terrain.sizeZ / 2]) {
        include(x, terrain.surface(x, z), z);
      }
    }
    for (let i = 0; i < vertices.count; i++) {
      const y = vertices.getY(i);
      if (y >= terrain.waterLevel) include(vertices.getX(i), y, vertices.getZ(i));
    }
    camera.position.copy(focus).addScaledVector(direction, distance);
  }

  function preset(view, openingFocus) {
    camera = view === "iso" || view === "overhead" ? orthographic : perspective;
    camera.up.copy(view === "overhead" ? DOWN : UP);
    framingDirection = null;
    if (view === "perspective") {
      // Keep the established low view on full-size fields and frame compact worlds closer.
      const fieldScale = Math.min(1, Math.hypot(terrain.sizeX, terrain.sizeZ) / 50);
      const [x, z] = openingFocus ? terrain.point(openingFocus) : [-5 * fieldScale, -2 * fieldScale];
      focus.set(x, terrain.surface(x, z), z);
      const closeup = openingFocus ? .32 : 1;
      const portrait = perspective.aspect < .9 ? (openingFocus ? .72 : .55) : 1;
      camera.position.copy(focus).addScaledVector(offset.set(-34, 19, 49), portrait * fieldScale * closeup);
      camera.position.y = Math.max(camera.position.y, terrain.surface(camera.position.x, camera.position.z) + .62);
      camera.lookAt(focus);
    } else {
      framingDirection = view === "overhead" ? UP : view === "iso"
        ? new THREE.Vector3(-1, 1, 1).normalize()
        : new THREE.Vector3(-.22, .67, .55).normalize();
      frameBounds(framingDirection);
    }
    followPosition = null;
    eventSite = false;
    updateProjection();
  }

  function follow(x, y, z) {
    eventSite = false;
    if (!followPosition) {
      framingDirection = null;
      followPosition = new THREE.Vector3(x, y, z);
      focus.copy(followPosition);
      offset.copy(DOWN).applyQuaternion(camera.quaternion);
      // Following leaves the overview and puts the specimen against the field.
      if (Math.abs(offset.y) > .91) offset.set(.48, -.36, -.8);
      offset.y = THREE.MathUtils.clamp(offset.y, -.52, -.25);
      camera = perspective;
      camera.up.copy(UP);
      camera.position.copy(focus).addScaledVector(offset.normalize(), -5.65);
      camera.lookAt(focus);
    } else {
      offset.set(x, y, z).sub(followPosition);
      focus.add(offset);
      camera.position.add(offset);
      followPosition.set(x, y, z);
    }
    if (!aboveGround(camera.position)) {
      camera.position.y = terrain.surface(camera.position.x, camera.position.z) + .62;
      camera.lookAt(focus);
    }
    updateProjection();
  }

  function stopFollowing() {
    followPosition = null;
    eventSite = false;
    updateProjection();
  }

  function fingers() {
    const [a, b] = touches.values();
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, span: Math.hypot(a.x - b.x, a.y - b.y) };
  }

  function moveFingers() {
    touchUpdate = 0;
    if (!gesture || touches.size !== 2) return;
    const next = fingers();
    const dx = next.x - gesture.panX;
    const dy = next.y - gesture.panY;
    // A browser can deliver the two pointer moves on different animation
    // frames. Only paired movement can break follow through a pan.
    const paired = movedTouches.size === 2;
    if (paired) movedTouches.clear();
    const panned = paired && Math.hypot(dx, dy) >= 2;
    if (panned) pan(dx, dy);
    if (gesture.span > 6 && next.span > 6) zoom(Math.log(gesture.span / next.span), pivotAt(next.x, next.y));
    gesture = { ...next, panX: panned ? next.x : gesture.panX, panY: panned ? next.y : gesture.panY };
  }

  function startGesture() {
    movedTouches.clear();
    if (touches.size !== 2) return null;
    const point = fingers();
    return { ...point, panX: point.x, panY: point.y };
  }

  function listen(type, handle, options) {
    canvas.addEventListener(type, handle, { ...options, signal: listeners.signal });
  }

  listen("pointerdown", (event) => {
    if (event.button !== 0 && event.button !== 2 && event.button !== 1) return;
    canvas.focus({ preventScroll: true });
    canvas.setPointerCapture(event.pointerId);
    if (event.pointerType === "touch") {
      touches.set(event.pointerId, { x: event.clientX, y: event.clientY });
      if (touches.size > 1) {
        gesture = startGesture();
        drag = null;
        return;
      }
    } else if (drag) return;
    if (event.button === 0) {
      // The camera can move between the press and the first drag update.
      ray(event.clientX, event.clientY, dragRaycaster);
      dragFocus.copy(focus);
    }
    drag = {
      id: event.pointerId, x: event.clientX, y: event.clientY,
      startX: event.clientX, startY: event.clientY, button: event.button,
      pivot: null, moved: false,
    };
  });

  listen("pointermove", (event) => {
    const { clientX: x, clientY: y } = event;
    const previous = touches.get(event.pointerId);
    if (previous) {
      touches.set(event.pointerId, { x, y });
      if (gesture) {
        if (x === previous.x && y === previous.y) return;
        movedTouches.add(event.pointerId);
        if (!touchUpdate) touchUpdate = requestAnimationFrame(moveFingers);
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
    if (drag.button !== 0) {
      pan(dx, dy, scale);
      return;
    }
    drag.pivot ??= hit(dragRaycaster)?.point ?? dragFocus;
    if (event.altKey) zoom(dy * .013 * scale, drag.pivot);
    else orbit(dx, dy, drag.pivot, scale);
  });

  function release(event) {
    if (gesture && touchUpdate) {
      cancelAnimationFrame(touchUpdate);
      moveFingers();
    }
    touches.delete(event.pointerId);
    gesture = startGesture();
    if (drag?.id !== event.pointerId) return;
    if (event.type === "pointerup" && drag.button === 0 && !drag.moved) {
      pick(ray(event.clientX, event.clientY), pointer, canvas.clientWidth, canvas.clientHeight, camera);
    }
    drag = null;
  }
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) listen(type, release);
  listen("contextmenu", (event) => event.preventDefault());
  listen("wheel", (event) => {
    event.preventDefault();
    const multiplier = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1;
    const delta = THREE.MathUtils.clamp(event.deltaY * multiplier, -280, 280);
    zoom(delta * (event.ctrlKey ? .0005 : .0018), pivotAt(event.clientX, event.clientY));
  }, { passive: false });

  listen("keydown", (event) => {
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

  return {
    preset, follow, stopFollowing, focus,
    reserveReplaySpace(pixels) {
      if (pixels === replaySpace) return false;
      replaySpace = pixels;
      updateProjection();
      return true;
    },
    get camera() { return camera; },
    visit(x, y, { event = false } = {}) {
      const [groundX, groundZ] = terrain.point([x, y]);
      camera = perspective;
      camera.up.copy(UP);
      focus.set(groundX, terrain.surface(groundX, groundZ), groundZ);
      eventSite = event;
      offset.set(-.34, .83, .44).normalize().multiplyScalar(Math.min(event ? 9 : 35, terrain.sizeX * .54));
      camera.position.copy(focus).add(offset);
      camera.position.y = Math.max(camera.position.y, terrain.surface(camera.position.x, camera.position.z) + 1.15);
      camera.lookAt(focus);
      framingDirection = followPosition = null;
      updateProjection();
    },
    resize(aspect) {
      perspective.aspect = aspect;
      if (framingDirection) frameBounds(framingDirection);
      updateProjection();
    },
    groundPoint: (x, y) => hit(ray(x, y))?.point,
    dispose() {
      listeners.abort();
      if (touchUpdate) cancelAnimationFrame(touchUpdate);
      for (const id of touches.keys()) if (canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
      if (drag && canvas.hasPointerCapture(drag.id)) canvas.releasePointerCapture(drag.id);
    },
  };
}
