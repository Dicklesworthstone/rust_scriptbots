import * as THREE from "../assets/engine.mjs";
import { scenarios } from "../assets/meadow.mjs";
import { fields } from "../assets/native-fields.mjs";

export const WORLD_SCALE = 1 / 44;
const FIELD_LOAD_TIMEOUT_MS = 15_000;
const asset = (file) => new URL("../assets/native/" + file, import.meta.url);

async function meshBuffer(name, signal) {
  const response = await fetch(asset(name + ".bin.gz"), { signal });
  if (!response.ok) throw new Error("Could not load the desktop " + name + " geometry.");
  return response.blob();
}

async function unpack(blob, compact = false) {
  const buffer = await new Response(blob.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  const header = new DataView(buffer);
  const magic = compact ? 0x53424d33 : 0x53424d31; // SBM3 fields, SBM1 creatures
  if (header.getUint32(0, false) !== magic) throw new Error("Unrecognized desktop geometry.");
  const meshes = [];
  let offset = 4;
  let scratch = new Uint8Array(0);
  function readArray(ArrayType, count, components) {
    const values = new ArrayType(buffer, offset, count * components);
    if (compact) {
      // Restore the GPU layout inside the decoded buffer, using one scratch
      // attribute at a time instead of allocating a second field.
      const bytes = new Uint8Array(buffer, offset, values.byteLength);
      if (scratch.length < bytes.length) scratch = new Uint8Array(bytes.length);
      scratch.set(bytes);
      const stride = components * ArrayType.BYTES_PER_ELEMENT;
      for (let lane = 0; lane < stride; lane++) {
        const plane = lane * count;
        for (let row = 0; row < count; row++) {
          bytes[row * stride + lane] = scratch[plane + row];
        }
      }
    }
    offset += values.byteLength;
    return values;
  }
  while (offset < buffer.byteLength) {
    const type = header.getUint32(offset, true);
    const vertices = header.getUint32(offset + 4, true);
    const indices = header.getUint32(offset + 8, true);
    const flags = header.getUint32(offset + 12, true);
    offset += 16;
    const geometry = new THREE.BufferGeometry();
    const attribute = (name, size, ArrayType = Float32Array, normalized = false) => {
      const values = readArray(ArrayType, vertices, size);
      geometry.setAttribute(name, new THREE.BufferAttribute(values, size, normalized));
    };
    attribute("position", 3);
    if (compact) attribute("normal", 4, Int16Array, true);
    else attribute("normal", 3);
    if (flags & 1) attribute("color", 4, compact ? Uint8Array : Float32Array, compact);
    if (flags & 2) attribute("uv", 2);
    if (flags & 4) attribute("uv1", 2);
    if (indices) geometry.setIndex(new THREE.BufferAttribute(readArray(Uint32Array, indices, 1), 1));
    meshes.push({ type, geometry });
  }
  return meshes;
}

export async function loadDesktopScene(reportFieldStatus, startupField) {
  const maps = new Map(Object.entries(fields).map(([key, field]) => [key, { ...field }]));
  const byFile = new Map([...maps.values()].map((field) => [field.file, field]));
  const scenarioFields = [...maps.values()].filter(({ prewarm }) => prewarm !== false);
  function scenarioField(id) {
    return byFile.get("field-" + scenarios[id]?.seed);
  }
  function reportFields() {
    const state = scenarioFields.some(({ state }) => state === "unavailable") ? "unavailable"
      : scenarioFields.every(({ state }) => state === "ready") ? "ready" : "loading";
    reportFieldStatus?.(state);
  }
  function invalidateField(field) {
    field.state = "unavailable";
    field.request = undefined;
    reportFields();
  }
  function loadField(field) {
    if (!field) return Promise.resolve();
    if (!field.request) {
      field.state = "loading";
      field.request = meshBuffer(field.file, AbortSignal.timeout(FIELD_LOAD_TIMEOUT_MS)).then((blob) => {
        field.state = "ready";
        reportFields();
        return blob;
      }, (error) => {
        invalidateField(field);
        throw error;
      });
      reportFields();
    }
    return field.request;
  }

  // Start fetching the likely first map alongside the checkpoint. The owner
  // still selects the mesh by its terrain fingerprint, including after fallback.
  if (startupField) void loadField(byFile.get(startupField)).catch(() => {});
  const loader = new THREE.TextureLoader();
  const loadPhoto = async (name) => {
    const photo = await loader.loadAsync(asset(name + ".png").href);
    photo.colorSpace = THREE.SRGBColorSpace;
    photo.wrapS = photo.wrapT = THREE.MirroredRepeatWrapping;
    photo.anisotropy = 8;
    return photo;
  };
  const [creatures, photos] = await Promise.all([
    meshBuffer("creatures").then(unpack),
    Promise.all(["water", "grass", "rock"].map(loadPhoto)),
  ]);
  return {
    creatures, photos, fields: maps, loadField, invalidateField,
    loadScenario(id) { return loadField(scenarioField(id)); },
    prewarm() { return Promise.allSettled(scenarioFields.map(loadField)); },
  };
}

function landMaterial(photos, cell) {
  const { texture, uv, vertexColor, vec3, dot, max, mix, sqrt, float,
    Fn, normalView, positionView, smoothstep } = THREE.TSL;
  const weights = uv(1).clamp(0, 1);
  const rock = max(float(0), float(1).sub(weights.x).sub(weights.y));
  const total = max(float(.00001), weights.x.add(weights.y).add(rock));
  const shares = vec3(weights.x, weights.y, rock).div(total);
  const [water, grass, stone] = photos.map((photo) => texture(photo, uv()));
  const luma = vec3(.2126, .7152, .0722);
  // The desktop PBR shader blends three mirrored photo layers over the
  // authoritative vertex tint. Recreate its surface inputs in the node API.
  const waterDetail = vec3(dot(water.rgb, luma).sub(.19).mul(5).add(1).clamp(.7, 1.3));
  const photo = waterDetail.mul(shares.x).add(grass.rgb.mul(shares.y)).add(stone.rgb.mul(shares.z));
  const detail = mix(photo, sqrt(max(photo, vec3(0))), .6);
  const tint = vertexColor().rgb;
  const land = float(1).sub(shares.x);
  const base = mix(tint, vec3(dot(tint, luma)), land.mul(.17));
  const heightHint = dot(grass.rgb.mul(shares.y).add(stone.rgb.mul(shares.z)), luma);
  const material = new THREE.MeshPhysicalNodeMaterial({ roughness: .75, metalness: 0 });
  material.colorNode = base.mul(shares.z.mul(1.2).add(1)).mul(detail);
  material.roughnessNode = dot(shares, vec3(.62, .78, .64)).mul(mix(.92, 1.08, heightHint));
  // Bevy uses .16 × reflectance² for these dielectrics. The browser's IOR
  // of 1.5 gives .04, so scale that lobe to the same biome reflectances.
  material.specularIntensityNode = dot(shares, vec3(.055, .07, .10)).pow(2).mul(4);
  material.emissiveNode = base.mul(dot(shares, vec3(.19, .25, .19)))
    .add(sqrt(max(base, vec3(0))).mul(vec3(.067, .050, .030)).mul(land));
  // Same surface-gradient relief as the desktop material. Use view-space
  // derivatives since the Three node material expects a view-space normal.
  material.normalNode = Fn(() => {
    const dx = positionView.dFdx();
    const dy = positionView.dFdy();
    const rx = dy.cross(normalView);
    const ry = normalView.cross(dx);
    const determinant = dx.dot(rx);
    const gradient = rx.mul(heightHint.dFdx()).add(ry.mul(heightHint.dFdy()))
      .mul(determinant.sign().div(max(determinant.abs(), .000001)));
    const range = smoothstep(4, 12, positionView.length().div(cell));
    const relief = gradient.mul(.025 * cell).mul(float(1).sub(range));
    return normalView.sub(relief.div(max(1, relief.length().div(.4)))).normalize();
  })();
  return material;
}

function exteriorHeightLookup(geometry) {
  const positions = geometry.getAttribute("position");
  const indices = geometry.getIndex().array;
  const { min, max } = new THREE.Box3().setFromBufferAttribute(positions);
  const side = 128;
  const scaleX = side / (max.x - min.x);
  const scaleZ = side / (max.z - min.z);
  const bucket = (coordinate, origin, scale) =>
    Math.min(side - 1, Math.max(0, Math.floor((coordinate - origin) * scale)));
  const cells = new Array(side * side);
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  const c = new THREE.Vector3();
  const read = (offset) => {
    a.fromBufferAttribute(positions, indices[offset]);
    b.fromBufferAttribute(positions, indices[offset + 1]);
    c.fromBufferAttribute(positions, indices[offset + 2]);
  };
  // Pad projected bounds for roundoff on shared triangle and bucket edges.
  // The buckets only eliminate candidates. The hit test still uses the mesh.
  const padding = 1e-7;
  for (let offset = 0; offset < indices.length; offset += 3) {
    read(offset);
    const left = bucket(Math.min(a.x, b.x, c.x) - padding, min.x, scaleX);
    const right = bucket(Math.max(a.x, b.x, c.x) + padding, min.x, scaleX);
    const top = bucket(Math.min(a.z, b.z, c.z) - padding, min.z, scaleZ);
    const bottom = bucket(Math.max(a.z, b.z, c.z) + padding, min.z, scaleZ);
    for (let row = top; row <= bottom; row++) {
      for (let column = left; column <= right; column++) {
        (cells[row * side + column] ??= []).push(offset);
      }
    }
  }
  const ray = new THREE.Ray(new THREE.Vector3(), new THREE.Vector3(0, -1, 0));
  const hit = new THREE.Vector3();
  return (x, z) => {
    if (x < min.x - padding || x > max.x + padding || z < min.z - padding || z > max.z + padding) {
      return undefined;
    }
    const cell = bucket(z, min.z, scaleZ) * side + bucket(x, min.x, scaleX);
    const candidates = cells[cell];
    if (!candidates) return undefined;
    ray.origin.set(x, 400, z);
    let nearest = Infinity;
    let height;
    // Retain the Raycaster's front-face rule, distance metric, and mesh order.
    for (const offset of candidates) {
      read(offset);
      if (!ray.intersectTriangle(a, b, c, true, hit)) continue;
      const distance = ray.origin.distanceTo(hit);
      if (distance < nearest) {
        nearest = distance;
        height = hit.y;
      }
    }
    return height;
  };
}

export async function desktopTerrain(scene, visual, key, world, envMap) {
  const field = visual.fields.get(key);
  if (!field) return null;
  // An imported world can identify its matching field only after the owner opens it.
  const blob = await visual.loadField(field).catch(() => undefined);
  if (!blob) return null;
  const { columns, rows } = field;
  let meshes;
  try {
    meshes = await unpack(blob, true);
    const main = meshes.filter(({ type }) => type === 0);
    if (main.length !== 1 || main[0].geometry.getAttribute("position").count !== (columns + 1) * (rows + 1)
      || meshes.some(({ type }) => type > 3)) {
      throw new Error("Invalid desktop field geometry.");
    }
  } catch {
    visual.invalidateField(field);
    return null;
  }
  const land = landMaterial(visual.photos, world.width * WORLD_SCALE * 4 / field.columns);
  const grass = new THREE.MeshStandardNodeMaterial({
    vertexColors: true, side: THREE.DoubleSide, roughness: .97,
  });
  // Approximate light through a thin leaf using its existing vertex tint.
  grass.emissiveNode = THREE.TSL.vertexColor().rgb.mul(.9);
  const water = new THREE.MeshPhysicalMaterial({
    vertexColors: true, roughness: .46, ior: 1.333, specularIntensity: .36,
    transparent: true, depthWrite: false, envMap,
  });
  const materials = [land, land, grass, water];
  const surfaces = [];
  let mesh;
  let waterMesh;
  for (const { type, geometry } of meshes) {
    const position = geometry.getAttribute("position");
    for (let index = 0; index < position.array.length; index++) position.array[index] *= WORLD_SCALE;
    const layer = new THREE.Mesh(geometry, materials[type]);
    layer.receiveShadow = true;
    if (type < 2) surfaces.push(layer);
    if (type === 0) mesh = layer;
    if (type === 3) {
      waterMesh = layer;
      layer.renderOrder = 2;
    }
    scene.add(layer);
  }
  const points = mesh.geometry.getAttribute("position");
  const sizeX = world.width * WORLD_SCALE;
  const sizeZ = world.height * WORLD_SCALE;
  const waterLevel = field.waterline * WORLD_SCALE;
  const outerGeometry = surfaces[1]?.geometry;
  let outsideHeight;
  function ground(x, z) {
    if (outerGeometry && (Math.abs(x) > sizeX / 2 || Math.abs(z) > sizeZ / 2)) {
      outsideHeight ??= exteriorHeightLookup(outerGeometry);
      const height = outsideHeight(x, z);
      if (height !== undefined) return height;
    }
    const u = THREE.MathUtils.clamp((x / sizeX + .5) * columns, 0, columns);
    const v = THREE.MathUtils.clamp((.5 - z / sizeZ) * rows, 0, rows);
    const i = Math.min(columns - 1, Math.floor(u));
    const j = Math.min(rows - 1, Math.floor(v));
    const dx = u - i;
    const dz = v - j;
    const index = j * (columns + 1) + i;
    const a = points.getY(index);
    const b = points.getY(index + 1);
    const c = points.getY(index + columns + 1);
    const d = points.getY(index + columns + 2);
    return dx + dz <= 1 ? a * (1 - dx - dz) + b * dx + c * dz
      : d * (dx + dz - 1) + b * (1 - dz) + c * (1 - dx);
  }
  return {
    kind: "desktop", mesh, waterMesh, occluders: surfaces, sizeX, sizeZ, ground, waterLevel,
    grid: [columns, rows],
    surface(x, z) { return Math.max(ground(x, z), waterLevel); },
    point([x, y]) { return [x * WORLD_SCALE - sizeX / 2, sizeZ / 2 - y * WORLD_SCALE]; },
  };
}
