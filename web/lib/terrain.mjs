import * as THREE from "../assets/engine.mjs";

const SCALE = 1 / 44;
const WATER_LEVEL = 0.025;
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

function randomSource(seed) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

export function noise(x, z, period = 0) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fracX = x - ix;
  const fracZ = z - iz;
  const u = fracX * fracX * (3 - 2 * fracX);
  const v = fracZ * fracZ * (3 - 2 * fracZ);
  function corner(a, b) {
    if (period) {
      a &= period - 1;
      b &= period - 1;
    }
    const h = Math.imul(a, 374761393) + Math.imul(b, 668265263);
    const mixed = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((mixed ^ (mixed >>> 16)) >>> 0) / 4294967295;
  }
  return THREE.MathUtils.lerp(
    THREE.MathUtils.lerp(corner(ix, iz), corner(ix + 1, iz), u),
    THREE.MathUtils.lerp(corner(ix, iz + 1), corner(ix + 1, iz + 1), u), v,
  );
}

function samplePlane(values, width, height, u, v) {
  const x = clamp(u * width - 0.5, 0, width - 1);
  const y = clamp(v * height - 0.5, 0, height - 1);
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = Math.min(x0 + 1, width - 1);
  const y1 = Math.min(y0 + 1, height - 1);
  return THREE.MathUtils.lerp(
    THREE.MathUtils.lerp(values[y0 * width + x0], values[y0 * width + x1], x - x0),
    THREE.MathUtils.lerp(values[y1 * width + x0], values[y1 * width + x1], x - x0),
    y - y0,
  );
}

function smoothField(cells, width, height) {
  const field = new Float32Array(cells.length);
  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      let sum = 0;
      let weight = 0;
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const w = (3 - Math.abs(dx)) * (3 - Math.abs(dy));
          const x = clamp(col + dx, 0, width - 1);
          const y = clamp(row + dy, 0, height - 1);
          sum += w * cells[y * width + x];
          weight += w;
        }
      }
      const index = row * width + col;
      field[index] = sum / weight * 0.92 + cells[index] * 0.08;
    }
  }
  return field;
}

function surfaceGrain() {
  const side = 128;
  const rng = randomSource(0x573bc357);
  const pixels = new Uint8Array(side * side * 4);
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < side; x++) {
      const grain = 218 + 18 * noise(x / 8, y / 8, 16) + 12 * noise(x / 2, y / 2, 64) + 8 * rng();
      pixels.set([grain, grain, grain - 6, 255], (y * side + x) * 4);
    }
  }
  const texture = new THREE.DataTexture(pixels, side, side);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.magFilter = texture.minFilter = THREE.LinearFilter;
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

export function waterSurfaceMaterial(envMap, transparent = false) {
  const { cameraViewMatrix, float, mix, positionView, positionWorld, smoothstep, uniform,
    vec2, vec3, vec4, vertexColor } = THREE.TSL;
  const phase = uniform(0);
  const surface = positionWorld.xz;
  const wave = (direction, speed, offset = 0) =>
    surface.dot(direction).add(phase.mul(speed)).add(offset).cos();
  const drift = wave(vec2(.92, .53), 5);
  const crossing = vec2(-4.2, 3.9);
  const long = vec2(2.3, 8.7);
  const short = vec2(12.3, -4.7);
  const cross = wave(crossing, 22);
  // The slow swell and crossing waves bend the smaller crests.
  const waves = long.mul(wave(long, 14, drift.mul(1.9).add(cross.mul(.95))).mul(.016))
    .add(short.mul(wave(short, 31, drift.mul(-1.6).add(cross.mul(.5))).mul(.010)))
    .add(crossing.mul(cross.mul(.010)));
  const depth = transparent ? smoothstep(.10, .84, vertexColor().a) : float(1);
  // Fade detail before distant ripples become smaller than a pixel while orbiting.
  const detail = float(1).sub(smoothstep(14, 42, positionView.length())).mul(mix(.28, 1, depth));
  const gradient = waves.mul(detail);
  const normal = vec3(gradient.x.negate(), 1, gradient.y.negate());
  const material = new THREE.MeshPhysicalNodeMaterial({
    vertexColors: true, ior: 1.333, roughness: .25, specularIntensity: .80,
    transparent, depthWrite: !transparent, envMap,
  });
  material.normalNode = cameraViewMatrix.mul(vec4(normal, 0)).xyz.normalize();
  // Keep the wave slopes legible outside the sun's narrow reflection.
  const lightAcrossWaves = gradient.dot(vec2(-.60, .80));
  material.colorNode = vec3(lightAcrossWaves.mul(.48).add(1));
  material.emissiveNode = vec3(.015, .028, .028).mul(smoothstep(.12, .29, lightAcrossWaves));
  return { material, phase };
}

function clipWater(ground, indices, halfX, halfZ, material) {
  const positions = [];
  const colors = [];
  const deep = new THREE.Color("#2b627b");
  const shore = new THREE.Color("#629a86");
  const tint = new THREE.Color();
  for (let i = 0; i < indices.length; i += 3) {
    const triangle = [0, 1, 2].map((j) => {
      const offset = indices[i + j] * 3;
      return [ground[offset], ground[offset + 1], ground[offset + 2]];
    });
    const wet = [];
    for (let j = 0; j < 3; j++) {
      const a = triangle[j];
      const b = triangle[(j + 1) % 3];
      const below = a[1] < WATER_LEVEL;
      if (below) wet.push(a);
      if (below !== (b[1] < WATER_LEVEL)) {
        const k = (WATER_LEVEL - a[1]) / (b[1] - a[1]);
        wet.push([THREE.MathUtils.lerp(a[0], b[0], k), WATER_LEVEL, THREE.MathUtils.lerp(a[2], b[2], k)]);
      }
    }
    for (let j = 1; j + 1 < wet.length; j++) {
      for (const [x, depth, z] of [wet[0], wet[j], wet[j + 1]]) {
        const ripple = (noise(x * .19, z * .24) - .5) * .12;
        tint.copy(shore).lerp(deep, clamp((WATER_LEVEL - depth) / 2.1 + ripple, 0, 1));
        positions.push(x, WATER_LEVEL + 0.012, z);
        colors.push(tint.r, tint.g, tint.b);
      }
    }
  }
  // Continue the ocean beyond the coastal mesh. Both meshes meet at the same
  // elevation and color, with no overlapping coplanar triangles.
  const inner = [[-halfX, -halfZ], [-halfX, halfZ], [halfX, halfZ], [halfX, -halfZ]];
  const outer = [[-430, -430], [-430, 430], [430, 430], [430, -430]];
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    for (const [x, z] of [outer[i], outer[j], inner[i], outer[j], inner[j], inner[i]]) {
      positions.push(x, WATER_LEVEL + .012, z);
      colors.push(deep.r, deep.g, deep.b);
    }
  }
  return new THREE.Mesh(coloredGeometry(positions, colors), material);
}

function coloredGeometry(vertices, colors, indices) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  if (indices) geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

export function buildTerrain(scene, environment, world, envMap) {
  const { width, height, elevations: cells } = environment;
  if (!width || !height || cells.length !== width * height) throw new Error("The simulation returned incomplete terrain.");
  const field = smoothField(cells, width, height);
  const sizeX = world.width * SCALE;
  const sizeZ = world.height * SCALE;
  const segmentsX = 176;
  const segmentsZ = 96;
  const fringe = 24;
  const columns = segmentsX + fringe * 2;
  const rows = segmentsZ + fringe * 2;
  const rowSize = columns + 1;
  const positions = [];
  const colors = [];
  const uv = [];
  const indices = [];
  const moss = new THREE.Color("#89994b");
  const grass = new THREE.Color("#475e37");
  const meadow = new THREE.Color("#657f41");
  const dust = new THREE.Color("#9a8362");
  const beach = new THREE.Color("#c0ab81");
  const stone = new THREE.Color("#737364");
  const sand = new THREE.Color("#566c64");
  const tint = new THREE.Color();
  const stepX = sizeX / segmentsX;
  const stepZ = sizeZ / segmentsZ;

  for (let j = 0; j <= rows; j++) {
    const v = (j - fringe) / segmentsZ;
    const z = v * sizeZ - sizeZ / 2;
    const outsideZ = Math.max(0, Math.abs(z) - sizeZ / 2);
    for (let i = 0; i <= columns; i++) {
      const u = (i - fringe) / segmentsX;
      const x = u * sizeX - sizeX / 2;
      const outsideX = Math.max(0, Math.abs(x) - sizeX / 2);
      const distance = Math.hypot(outsideX, outsideZ);
      let elevation;
      if (distance > 0) {
        // Continue the edge into a shelf that widens and drifts along the
        // shore. Straight extrusion repeats each boundary cell out to sea.
        const spreadU = outsideZ * .86 / sizeX;
        const spreadV = outsideX * .86 / sizeZ;
        const drift = noise(x * .137 + 27, z * .119) * 2 - 1;
        const coastalU = u + spreadU * drift;
        const coastalV = v + spreadV * drift;
        const center = samplePlane(field, width, height, coastalU, coastalV);
        const leading = samplePlane(field, width, height, coastalU + spreadU, coastalV + spreadV);
        const trailing = samplePlane(field, width, height, coastalU - spreadU, coastalV - spreadV);
        elevation = center * .5 + (leading + trailing) * .25;
      } else {
        elevation = samplePlane(field, width, height, u, v);
      }
      const relief = noise(x * .62, z * .58) - .5;
      const shelf = THREE.MathUtils.smoothstep(distance / (9.9 + noise(x * .095, z * .11) * 5.3), 0, 1);
      const rise = THREE.MathUtils.lerp((elevation - .32) * 22 + relief * .23, -3.9, shelf);
      const broad = noise(x * .082 + 21, z * .091);
      const cover = noise(x * .26, z * .23 - 17);
      tint.copy(grass).lerp(meadow, broad * .8 + cover * .2);
      tint.lerp(moss, THREE.MathUtils.smoothstep(broad * .73 + cover * .27, .42, .84) * .75);
      tint.lerp(dust, THREE.MathUtils.smoothstep(noise(x * .15 + 7, z * .18) + cover * .3, .68, 1.05) * .38);
      if (rise < 1.2) tint.lerp(rise < -.3 ? sand : beach, clamp(1 - rise / 1.38, 0, .93));
      const exposed = Math.abs(samplePlane(field, width, height, u + .02, v) - elevation)
        + Math.abs(samplePlane(field, width, height, u, v + .015) - elevation);
      const rockiness = clamp((elevation - .76) * 2.8 + exposed * 4.8 - .19 + broad * .12, 0, .8) * (1 - shelf);
      tint.lerp(stone, rockiness);
      positions.push(x, rise, z);
      colors.push(tint.r, tint.g, tint.b);
      uv.push(x * .38 + z * .08, z * .33 - x * .085);
      if (i < columns && j < rows) {
        const a = j * rowSize + i;
        indices.push(a, a + rowSize, a + 1, a + 1, a + rowSize, a + rowSize + 1);
      }
    }
  }

  const geometry = coloredGeometry(positions, colors, indices);
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardNodeMaterial({
    vertexColors: true,
    roughness: .98,
    map: surfaceGrain(),
  }));
  mesh.receiveShadow = true;
  scene.add(mesh);
  const { material: waterMaterial, phase: waterPhase } = waterSurfaceMaterial(envMap);
  const water = clipWater(positions, indices, sizeX / 2 + fringe * stepX, sizeZ / 2 + fringe * stepZ, waterMaterial);
  water.receiveShadow = true;
  if (water.geometry.getAttribute("position").count) scene.add(water);

  // Match the exact piecewise triangular surface used by the rendered mesh.
  function ground(x, z) {
    const u = clamp((x + sizeX / 2) / stepX + fringe, 0, columns);
    const v = clamp((z + sizeZ / 2) / stepZ + fringe, 0, rows);
    const i = Math.min(columns - 1, Math.floor(u));
    const j = Math.min(rows - 1, Math.floor(v));
    const dx = u - i;
    const dz = v - j;
    const index = (j * rowSize + i) * 3 + 1;
    const a = positions[index];
    const b = positions[index + 3];
    const c = positions[index + rowSize * 3];
    const d = positions[index + rowSize * 3 + 3];
    return dx + dz <= 1 ? a * (1 - dx - dz) + b * dx + c * dz
      : d * (dx + dz - 1) + b * (1 - dz) + c * (1 - dx);
  }
  const terrain = {
    mesh, sizeX, sizeZ, ground, waterLevel: WATER_LEVEL + .012, waterMaterial, waterPhase,
    surface(x, z) { return Math.max(ground(x, z), WATER_LEVEL + 0.012); },
    point([x, z]) { return [x * SCALE - sizeX / 2, z * SCALE - sizeZ / 2]; },
  };
  terrain.occluders = [mesh, ...plantMeadow(scene, terrain)];
  return terrain;
}

function plantMeadow(scene, terrain) {
  const next = randomSource(0x6409bd93);
  const plants = [];
  const tint = new THREE.Color();
  const colors = [];
  const grassBase = new THREE.Color("#405b32");
  const grassTip = new THREE.Color("#9aaa5b");
  for (let i = 0; i < 10500; i++) {
    const x = (next() - .5) * terrain.sizeX;
    const z = (next() - .5) * terrain.sizeZ;
    const patch = noise(x * .32, z * .31 + 6) * .64 + noise(x * .14, z * .17) * .36;
    const y = terrain.ground(x, z);
    if (y < .4 || next() > .25 + patch * .78) continue;
    const length = .11 + next() * .47 * patch;
    for (let j = 0; j < 4; j++) {
      const angle = next() * Math.PI * 2;
      const dx = Math.cos(angle);
      const dz = Math.sin(angle);
      const stemX = x + (next() - .5) * .36;
      const stemZ = z + (next() - .5) * .36;
      const base = terrain.ground(stemX, stemZ) - .012;
      const width = .022 + next() * .026;
      plants.push(stemX - dx * width, base, stemZ - dz * width,
        stemX + dx * width, base, stemZ + dz * width,
        stemX + dz * length * .37, base + length * (.64 + next() * .36), stemZ - dx * length * .37);
      tint.copy(grassBase).lerp(grassTip, .2 + next() * .34);
      colors.push(tint.r, tint.g, tint.b, tint.r, tint.g, tint.b, grassTip.r, grassTip.g, grassTip.b);
    }
  }
  const grass = new THREE.Mesh(coloredGeometry(plants, colors), new THREE.MeshStandardMaterial({
    vertexColors: true,
    side: THREE.DoubleSide,
    roughness: .96,
  }));
  grass.receiveShadow = true;
  scene.add(grass);
  return addScenery(scene, terrain, next);
}

function addScenery(scene, terrain, next) {
  const rock = new THREE.InstancedMesh(new THREE.DodecahedronGeometry(1, 0),
    new THREE.MeshStandardMaterial({ roughness: .96 }), 100);
  const trunk = new THREE.InstancedMesh(new THREE.CylinderGeometry(.16, .25, 1, 6),
    new THREE.MeshStandardMaterial({ color: "#575043", roughness: .95 }), 58);
  const crown = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 1),
    new THREE.MeshStandardMaterial({ roughness: .94 }), 58 * 5);
  const object = new THREE.Object3D();
  const color = new THREE.Color();
  const light = new THREE.Color("#738d47");
  const dark = new THREE.Color("#385438");
  rock.count = trunk.count = crown.count = 0;
  for (let i = 0; i < 230; i++) {
    const x = (next() - .5) * terrain.sizeX * .96;
    const z = (next() - .5) * terrain.sizeZ * .96;
    const y = terrain.ground(x, z);
    if (y < .65) continue;
    const slope = Math.abs(terrain.ground(x + .8, z) - y) + Math.abs(terrain.ground(x, z + .8) - y);
    const roll = next();
    if ((roll < .34 || slope > .9) && rock.count < 100) {
      const radius = .19 + next() * .81;
      object.position.set(x, y + radius * .24, z);
      object.scale.set(radius * 1.3, radius * .62, radius);
      object.rotation.set(next() * .8, next() * 6.28, next() * .4);
      object.updateMatrix();
      rock.setMatrixAt(rock.count, object.matrix);
      rock.setColorAt(rock.count++, color.setHSL(.12 + next() * .05, .09, .23 + next() * .21));
    } else if (roll > .57 && slope < .62 && trunk.count < 58 && noise(x * .089, z * .095) > .41) {
      const tall = 2.0 + next() * 2.7;
      object.position.set(x, y + tall * .30, z);
      object.scale.set(tall * .34, tall * .68, tall * .34);
      object.rotation.set(0, next() * 6.28, 0);
      object.updateMatrix();
      trunk.setMatrixAt(trunk.count++, object.matrix);
      const offset = next() * Math.PI * 2;
      for (let n = 0; n < 5; n++) {
        const angle = n * 2.4 + offset;
        const spread = n === 0 ? 0 : tall * (.16 + next() * .17);
        const span = tall * (.22 + next() * .12);
        object.position.set(x + Math.cos(angle) * spread, y + tall * (n === 0 ? .81 : .53 + next() * .22),
          z + Math.sin(angle) * spread);
        object.scale.set(span * (1 + next() * .34), span * (.58 + next() * .39), span * (.79 + next() * .35));
        object.rotation.set(.3 * next(), angle, -.27 * next());
        object.updateMatrix();
        crown.setMatrixAt(crown.count, object.matrix);
        crown.setColorAt(crown.count++, color.copy(dark).lerp(light, .22 + next() * .68));
      }
    }
  }
  const scenery = [rock, trunk, crown].filter((mesh) => mesh.count > 0);
  for (const mesh of scenery) {
    mesh.castShadow = mesh.receiveShadow = true;
    scene.add(mesh);
  }
  return scenery;
}
