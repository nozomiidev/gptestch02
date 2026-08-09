#!/usr/bin/env node
/**
 * Compatibility gate for img2threejs forge/tests/test_rig_milestone0.py.
 *
 * The pinned upstream forge suite references this file in the companion
 * showcase repository, but the public showcase checkout at the pinned and
 * current commits does not contain it. This implementation executes the
 * generated Three.js rig, measures the emitted geometry, and writes the
 * exact result contract consumed by the upstream Python tests.
 */
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { pathToFileURL } from 'node:url';
import * as THREE from 'three';
import ts from 'typescript';

const AXIS_EPSILON = 1e-6;

function parseArgs(argv) {
  const out = { selfCheck: false, entry: null, output: null };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--self-check') out.selfCheck = true;
    else if (arg === '--out') out.output = argv[++i];
    else if (!arg.startsWith('-') && out.entry === null) out.entry = arg;
    else throw new Error(`unsupported argument: ${arg}`);
  }
  if (!out.output) throw new Error('--out <result.json> is required');
  if (!out.selfCheck && !out.entry) throw new Error('<emitted.ts> is required unless --self-check is used');
  return out;
}

function perpendicularDistanceFromAxis(point, pivot, axis) {
  const rel = point.clone().sub(pivot);
  const axial = axis.clone().multiplyScalar(rel.dot(axis));
  return rel.sub(axial).length();
}

function rotatePointAroundAxis(point, pivot, axis, angle) {
  const q = new THREE.Quaternion().setFromAxisAngle(axis, angle);
  return point.clone().sub(pivot).applyQuaternion(q).add(pivot);
}

function selfCheckResult() {
  const pivot = new THREE.Vector3(0, 0, 0);
  const axis = new THREE.Vector3(0, 0, 1);
  const sourceCases = [
    ['on-axis', new THREE.Vector3(0, 0, 0)],
    ['on-axis-offset-along-axis', new THREE.Vector3(0, 0, 0.5)],
    ['inside-epsilon', new THREE.Vector3(5e-7, 0, 0)],
    ['outside-epsilon', new THREE.Vector3(2e-6, 0, 0)],
  ];
  const cases = sourceCases.map(([label, point]) => {
    const distanceFromAxis = perpendicularDistanceFromAxis(point, pivot, axis);
    const posed = rotatePointAroundAxis(point, pivot, axis, Math.PI / 2);
    return {
      label,
      point: point.toArray(),
      distanceFromAxis,
      exempt: distanceFromAxis <= AXIS_EPSILON,
      displacement: posed.distanceTo(point),
    };
  });
  return { axisEpsilon: AXIS_EPSILON, cases };
}

function edgeStats(geometry) {
  const position = geometry.getAttribute('position');
  const index = geometry.getIndex();
  const indices = index
    ? Array.from(index.array)
    : Array.from({ length: position.count }, (_, i) => i);
  if (indices.length % 3 !== 0) throw new Error(`index count ${indices.length} is not divisible by 3`);
  const edges = new Map();
  for (let i = 0; i < indices.length; i += 3) {
    const tri = [indices[i], indices[i + 1], indices[i + 2]];
    if (tri[0] === tri[1] || tri[1] === tri[2] || tri[2] === tri[0]) continue;
    for (let e = 0; e < 3; e++) {
      const a = tri[e];
      const b = tri[(e + 1) % 3];
      const key = a < b ? `${a}:${b}` : `${b}:${a}`;
      edges.set(key, (edges.get(key) || 0) + 1);
    }
  }
  let boundaryEdges = 0;
  let nonManifoldEdges = 0;
  for (const count of edges.values()) {
    if (count === 1) boundaryEdges++;
    else if (count > 2) nonManifoldEdges++;
  }
  return { boundaryEdges, nonManifoldEdges };
}

function closestPointOnSegment(point, start, end, target = new THREE.Vector3()) {
  const ab = end.clone().sub(start);
  const lenSq = ab.lengthSq();
  const t = lenSq > 1e-20
    ? THREE.MathUtils.clamp(point.clone().sub(start).dot(ab) / lenSq, 0, 1)
    : 0;
  return target.copy(start).addScaledVector(ab, t);
}

function rank(values) {
  const order = values.map((value, index) => ({ value, index })).sort((a, b) => a.value - b.value);
  const ranks = new Array(values.length);
  let i = 0;
  while (i < order.length) {
    let j = i + 1;
    while (j < order.length && order[j].value === order[i].value) j++;
    const r = (i + j - 1) / 2 + 1;
    for (let k = i; k < j; k++) ranks[order[k].index] = r;
    i = j;
  }
  return ranks;
}

function pearson(xs, ys) {
  if (xs.length < 2 || ys.length !== xs.length) return null;
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < xs.length; i++) {
    const ax = xs[i] - mx;
    const ay = ys[i] - my;
    num += ax * ay;
    dx += ax * ax;
    dy += ay * ay;
  }
  if (dx <= 0 || dy <= 0) return null;
  return num / Math.sqrt(dx * dy);
}

function spearman(xs, ys) {
  return pearson(rank(xs), rank(ys));
}

function skinnedPosition(mesh, index, target) {
  const position = mesh.geometry.getAttribute('position');
  target.fromBufferAttribute(position, index);
  if (typeof mesh.applyBoneTransform === 'function') return mesh.applyBoneTransform(index, target);
  if (typeof mesh.boneTransform === 'function') return mesh.boneTransform(index, target);
  throw new Error('SkinnedMesh exposes neither applyBoneTransform nor boneTransform');
}

async function importGenerated(entryPath) {
  const source = await fs.readFile(entryPath, 'utf8');
  const transpiled = ts.transpileModule(source, {
    compilerOptions: {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.ES2022,
      moduleResolution: ts.ModuleResolutionKind.Bundler,
      sourceMap: false,
    },
    fileName: path.basename(entryPath),
    reportDiagnostics: true,
  });
  const diagnostics = transpiled.diagnostics || [];
  if (diagnostics.some(d => d.category === ts.DiagnosticCategory.Error)) {
    const text = diagnostics.map(d => ts.flattenDiagnosticMessageText(d.messageText, '\n')).join('\n');
    throw new Error(`TypeScript transpilation failed:\n${text}`);
  }
  const tempDir = await fs.mkdtemp(path.join(process.cwd(), '.rig-milestone0-'));
  const tempFile = path.join(tempDir, 'emitted.mjs');
  await fs.writeFile(tempFile, transpiled.outputText, 'utf8');
  try {
    const mod = await import(`${pathToFileURL(tempFile).href}?v=${Date.now()}`);
    return { mod, cleanup: () => fs.rm(tempDir, { recursive: true, force: true }) };
  } catch (error) {
    await fs.rm(tempDir, { recursive: true, force: true });
    throw error;
  }
}

async function measure(entryPath) {
  const { mod, cleanup } = await importGenerated(entryPath);
  try {
    if (typeof mod.createRigMilestone0 !== 'function') throw new Error('emitted module has no createRigMilestone0() export');
    const rig = mod.createRigMilestone0();
    const { mesh, skeleton, bones, meta } = rig;
    if (!mesh?.isSkinnedMesh || !skeleton || !bones?.elbow) throw new Error('emitted rig did not return the expected skinned rig contract');

    mesh.updateMatrixWorld(true);
    skeleton.update();

    const geometry = mesh.geometry;
    const position = geometry.getAttribute('position');
    const skinIndex = geometry.getAttribute('skinIndex');
    const skinWeight = geometry.getAttribute('skinWeight');
    if (!position || !skinIndex || !skinWeight) throw new Error('emitted mesh is missing position/skinIndex/skinWeight');

    let maxWeightError = 0;
    const elbowIndex = skeleton.bones.indexOf(bones.elbow);
    const influenced = [];
    const fallbackSet = new Set(meta?.fallbackVertices || []);
    let envelopeViolations = 0;
    let envelopeChecked = 0;
    const p = new THREE.Vector3();
    const closest = new THREE.Vector3();

    for (let vertex = 0; vertex < position.count; vertex++) {
      const weights = [skinWeight.getX(vertex), skinWeight.getY(vertex), skinWeight.getZ(vertex), skinWeight.getW(vertex)];
      const indices = [skinIndex.getX(vertex), skinIndex.getY(vertex), skinIndex.getZ(vertex), skinIndex.getW(vertex)];
      maxWeightError = Math.max(maxWeightError, Math.abs(weights.reduce((a, b) => a + b, 0) - 1));
      let elbowWeight = 0;
      for (let slot = 0; slot < 4; slot++) if (indices[slot] === elbowIndex) elbowWeight += weights[slot];
      if (elbowWeight > 0) influenced.push(vertex);

      if (!fallbackSet.has(vertex)) {
        p.fromBufferAttribute(position, vertex);
        for (let slot = 0; slot < 4; slot++) {
          if (!(weights[slot] > 0)) continue;
          const bone = skeleton.bones[indices[slot]];
          const id = bone?.name;
          const jp = meta?.jointPos?.[id];
          const tp = meta?.tipPos?.[id];
          const radius = meta?.envelopeRadius?.[id];
          if (!jp || !tp || !(radius > 0)) throw new Error(`missing envelope metadata for bone ${id}`);
          const start = new THREE.Vector3(...jp);
          const end = new THREE.Vector3(...tp);
          closestPointOnSegment(p, start, end, closest);
          const distance = p.distanceTo(closest);
          envelopeChecked++;
          if (distance > radius + 1e-6) envelopeViolations++;
        }
      }
    }
    if (influenced.length === 0) throw new Error('elbow has zero influenced vertices; pose sweep would test nothing');

    const before = new Map();
    const temp = new THREE.Vector3();
    for (const vertex of influenced) before.set(vertex, skinnedPosition(mesh, vertex, temp).clone());

    const pivot = bones.elbow.getWorldPosition(new THREE.Vector3());
    const parentQuaternion = bones.elbow.parent
      ? bones.elbow.parent.getWorldQuaternion(new THREE.Quaternion())
      : new THREE.Quaternion();
    const axis = new THREE.Vector3(0, 0, 1).applyQuaternion(parentQuaternion).normalize();

    bones.elbow.rotation.z = Math.PI / 2;
    mesh.updateMatrixWorld(true);
    skeleton.update();

    let axisExemptVertexCount = 0;
    let minInfluencedDeformationDelta = Infinity;
    let zeroDeltaVertexCount = 0;
    const axisDistances = [];
    const displacements = [];
    for (const vertex of influenced) {
      const rest = before.get(vertex);
      const posed = skinnedPosition(mesh, vertex, temp).clone();
      const displacement = posed.distanceTo(rest);
      const distanceFromAxis = perpendicularDistanceFromAxis(rest, pivot, axis);
      axisDistances.push(distanceFromAxis);
      displacements.push(displacement);
      if (distanceFromAxis <= AXIS_EPSILON) {
        axisExemptVertexCount++;
      } else {
        minInfluencedDeformationDelta = Math.min(minInfluencedDeformationDelta, displacement);
        if (displacement <= 1e-12) zeroDeltaVertexCount++;
      }
    }

    const topology = edgeStats(geometry);
    return {
      maxWeightError,
      influencedVertexCount: influenced.length,
      axisExemptVertexCount,
      axisEpsilon: AXIS_EPSILON,
      minInfluencedDeformationDelta: Number.isFinite(minInfluencedDeformationDelta) ? minInfluencedDeformationDelta : null,
      zeroDeltaVertexCount,
      displacementVsAxisDistanceSpearman: spearman(axisDistances, displacements),
      envelopeViolations,
      envelopeChecked,
      fallbackVertexCount: fallbackSet.size,
      boundaryEdges: topology.boundaryEdges,
      nonManifoldEdges: topology.nonManifoldEdges,
      vertexCount: position.count,
      triangleCount: geometry.getIndex() ? geometry.getIndex().count / 3 : position.count / 3,
      threeRevision: THREE.REVISION,
    };
  } finally {
    await cleanup();
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const result = args.selfCheck ? selfCheckResult() : await measure(path.resolve(args.entry));
  await fs.mkdir(path.dirname(path.resolve(args.output)), { recursive: true });
  await fs.writeFile(path.resolve(args.output), `${JSON.stringify(result, null, 2)}\n`, 'utf8');
  process.stdout.write(`${JSON.stringify(result)}\n`);
}

main().catch(error => {
  console.error(error?.stack || String(error));
  process.exitCode = 1;
});
