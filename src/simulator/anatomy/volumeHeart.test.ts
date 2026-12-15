import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { populateLvSegmentsFromStructure } from '@/simulator/core/lvSegmentPopulate';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { GLSL_VOLUME_HEART } from '@/simulator/renderer/gpu/glslVolumeHeart';
import { volumeHeartGpu } from '@/simulator/renderer/gpu/volumeHeartGpu';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor, type Scene } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { classifyHeart, computeHeartPose, type HeartPose } from './heartModel';
import { aha17FromCode } from './lvSegments';
import { loadRoderoVolume } from './roderoAsset';
import { makeSample, Structure, Tissue } from './tissue';
import { AORTIC_CUSP_REACH_CM, volumeHeart, type AorticWarp, type VolumeHeart } from './volumeHeart';

const loadRodero = () =>
  loadRoderoVolume(async (path) =>
    Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer,
  );

test('Rodero CT populates AHA17 segment, transmural depth across all LV walls, and regional scar matching GLSL', async () => {
  const vol = await loadRodero();
  const infCase = loadCaseById('inferior-rwma');
  const normCase = loadCaseById('normal-excellent-window');
  const infM = buildCaseModels(infCase, REST_PATIENT);
  const normM = buildCaseModels(normCase, REST_PATIENT);
  const infEd = computeHeartPose(infM.heart, cycleStateAt(infM.tables, 0));
  const normEd = computeHeartPose(normM.heart, cycleStateAt(normM.tables, 0));
  const vhInf = volumeHeart(vol, infM.heart, infEd);
  const vhNorm = volumeHeart(vol, normM.heart, normEd);

  const clsInf = vhInf.classifier({ apparatus: infEd, motion: { pose: infEd, endDiastole: infEd } });
  const clsNorm = vhNorm.classifier({ apparatus: normEd, motion: { pose: normEd, endDiastole: normEd } });
  const q = makeSample();

  const wallsWithTransmural = new Set<Structure>();
  const ahaSeen = new Set<number>();
  let scarHi = 0;
  let scarZero = 0;
  let normScarAny = 0;
  let lvCount = 0;

  for (let z = 0; z <= 9.5; z += 0.45) {
    for (let y = -5; y <= 5; y += 0.45) {
      for (let x = -5; x <= 5; x += 0.45) {
        if (
          clsInf(x, y, z, q) &&
          q.tissue === Tissue.Myocardium &&
          q.structure >= Structure.LvWallSeptal &&
          q.structure <= Structure.LvApex
        ) {
          lvCount++;
          assert.ok(q.segment >= 1 && q.segment <= 20, `LV sample must have valid segment code, got ${q.segment}`);
          ahaSeen.add(aha17FromCode(q.segment));
          if (q.transmural >= 0) {
            assert.ok(q.transmural <= 1, `transmural must stay in [0, 1], got ${q.transmural}`);
            wallsWithTransmural.add(q.structure);
          }
          if (q.scar > 0.5) scarHi++;
          else if (q.scar === 0) scarZero++;
        }
        if (
          clsNorm(x, y, z, q) &&
          q.tissue === Tissue.Myocardium &&
          q.structure >= Structure.LvWallSeptal &&
          q.structure <= Structure.LvApex &&
          q.scar > 0
        ) {
          normScarAny++;
        }
      }
    }
  }

  assert.ok(lvCount > 200, `expected >200 LV myocardium samples, got ${lvCount}`);
  assert.ok(ahaSeen.size >= 14, `expected broad AHA17 coverage across LV, got ${[...ahaSeen].sort((a, b) => a - b)}`);
  assert.ok(ahaSeen.has(17), 'apical cap (AHA 17) must be reached past cavity tip');
  assert.ok(wallsWithTransmural.has(Structure.LvWallSeptal), 'septum carries transmural depth');
  assert.ok(wallsWithTransmural.has(Structure.LvWallLateral), 'lateral wall carries transmural depth');
  assert.ok(wallsWithTransmural.has(Structure.LvWallAnterior), 'anterior wall carries transmural depth');
  assert.ok(wallsWithTransmural.has(Structure.LvWallInferior), 'inferior wall carries transmural depth');
  assert.ok(scarHi > 50 && scarZero > 50, `inferior-rwma must separate scarred (${scarHi}) and remote (${scarZero}) myocardium`);
  assert.equal(normScarAny, 0, 'normal heart must have zero scar in Rodero CT');

  // Verify GLSL_VOLUME_HEART mirrors segment, transmural, and scar for all l == 1 using compiled lvSegmentCode/lvMotionAt
  assert.match(GLSL_VOLUME_HEART, /float phi = dot\(a\.xy, a\.xy\) > 1e-12 \? atan\(a\.y, a\.x\) : 0\.0;/);
  assert.match(GLSL_VOLUME_HEART, /float angle = dot\(d, d\) > 1e-12 \? atan\(d\.y, d\.x\) : 0\.0;/);
  assert.match(GLSL_VOLUME_HEART, /if \(l == 1\) \{[\s\S]*s\.transmural = clamp\(depth, 0\.0, 1\.0\);/);
  assert.match(GLSL_VOLUME_HEART, /s\.segment = int\(lvSegmentCode\(angle, levelFrac, RV_AZA, RV_AZP\) \+ 0\.5\);/);
  assert.match(GLSL_VOLUME_HEART, /float motion = lvMotionAt\(angle, levelFrac\);[\s\S]*s\.scar = clamp\(\(0\.5 - motion\) \/ 0\.4, 0\.0, 1\.0\);/);
});

test('Rodero CT transforms pulmonary cusp normals and membrane thickness via pWarp.m identically to aortic', async () => {
  const vol = await loadRodero();
  const c = loadCaseById('normal-excellent-window');
  const m = buildCaseModels(c, REST_PATIENT);
  const ed = computeHeartPose(m.heart, cycleStateAt(m.tables, 0));
  const vh = volumeHeart(vol, m.heart, ed);
  const pw = vh.pulmonaryWarp(ed)!;
  assert.ok(pw, 'Rodero volume must produce a pulmonary warp');

  const cls = vh.classifier({ apparatus: ed, motion: { pose: ed, endDiastole: ed } });
  const q = makeSample();
  const qa = makeSample();
  const w = pw.m;
  const wo = pw.o;
  let verified = 0;

  for (let dx = -1.5; dx <= 1.5; dx += 0.15) {
    for (let dy = -1.5; dy <= 1.5; dy += 0.15) {
      for (let dz = -1.0; dz <= 1.0; dz += 0.15) {
        const x = pw.centre[0] + dx;
        const y = pw.centre[1] + dy;
        const z = pw.centre[2] + dz;
        if (!cls(x, y, z, q) || q.structure !== Structure.PulmonaryValve) continue;
        const px = w[0]! * x + w[1]! * y + w[2]! * z + wo[0]!;
        const py = w[3]! * x + w[4]! * y + w[5]! * z + wo[1]!;
        const pz = w[6]! * x + w[7]! * y + w[8]! * z + wo[2]!;
        assert.ok(classifyHeart(m.heart, ed, px, py, pz, qa) && qa.structure === Structure.PulmonaryValve);
        const enx = w[0]! * qa.nx + w[3]! * qa.ny + w[6]! * qa.nz;
        const eny = w[1]! * qa.nx + w[4]! * qa.ny + w[7]! * qa.nz;
        const enz = w[2]! * qa.nx + w[5]! * qa.ny + w[8]! * qa.nz;
        const scale = Math.hypot(enx, eny, enz) || 1;
        assert.ok(Math.abs(q.nx - enx / scale) < 1e-6);
        assert.ok(Math.abs(q.ny - eny / scale) < 1e-6);
        assert.ok(Math.abs(q.nz - enz / scale) < 1e-6);
        if (qa.membraneCm && qa.membraneCm > 0) {
          assert.ok(Math.abs((q.membraneCm ?? 0) - qa.membraneCm / scale) < 1e-6);
        }
        verified++;
      }
    }
  }
  assert.ok(verified > 30, `expected >30 pulmonary cusp hits, got ${verified}`);
  assert.match(GLSL_VOLUME_HEART, /if \(aortic \|\| pulmonary\) \{[\s\S]*transpose\(aortic \? uVolAoM : uVolPvM\) \* s2\.n/);
});

test('volumeHeartGpu.frame uploads uVolAoReach even when aorticWarp is null and only pulmonaryWarp is present', () => {
  const pw: AorticWarp = {
    centre: [1, 2, 3],
    axis: [0, 0, 1],
    m: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    o: [0, 0, 0],
  };
  const vh = {
    motionParams: () => ({
      sL: 0,
      sR: 0,
      sP: 0,
      capLambda: 1,
      alpha: 0,
      twist: 0,
      roof: -3,
      rvRatio: 1,
      rvCollapse: 0,
      septalShiftCm: 0,
      raCollapse: 0,
      atrialScales: [1, 1],
    }),
    gpu: () => ({ raMidZ: -1 }),
    aorticWarp: () => null,
    aorticContinuation: (pose: HeartPose) => pose.aorta,
    pulmonaryWarp: () => pw,
    mitralWarp: () => null,
  } as unknown as VolumeHeart;

  const uniform2fCalls = new Map<string, [number, number]>();
  const gl = {
    getUniformLocation: (_prog: WebGLProgram, name: string) => name as unknown as WebGLUniformLocation,
    uniform1i: () => {},
    uniform1f: () => {},
    uniform2f: (loc: WebGLUniformLocation | null, x: number, y: number) => {
      if (loc) uniform2fCalls.set(loc as unknown as string, [x, y]);
    },
    uniform3f: () => {},
    uniform4f: () => {},
    uniform4fv: () => {},
    uniformMatrix3fv: () => {},
  } as unknown as WebGL2RenderingContext;

  const gpu = volumeHeartGpu(vh, {} as HeartPose);
  gpu.frame(gl, {} as WebGLProgram, { aorta: {} } as HeartPose);
  assert.deepEqual(uniform2fCalls.get('uVolAoReach'), [AORTIC_CUSP_REACH_CM[0], AORTIC_CUSP_REACH_CM[1]]);
});

test('populateLvSegmentsFromStructure populates exact Rodero CT AHA segments when GPU skips readback', async () => {
  const vol = await loadRodero();
  const c = loadCaseById('inferior-rwma');
  const m = buildCaseModels(c, REST_PATIENT);
  const ed = computeHeartPose(m.heart, cycleStateAt(m.tables, 0));
  const vh = volumeHeart(vol, m.heart, ed);
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'low');
  const beam = beamFrameFromPose(poseFromControl(m.thorax, canonicalControl(getViewTarget('a2c'), m.heart, m.thorax)), 1);
  const scene: Scene = {
    heart: vh.referenceHeart,
    heartPose: ed,
    thorax: m.thorax,
    physics: scenePhysicsFor(c, DEFAULT_ACQUISITION, { bloodFrame: 0 }),
    heartClassifier: vh.classifier({ apparatus: ed, motion: { pose: ed, endDiastole: ed } }),
    heartVolumeGpu: volumeHeartGpu(vh, ed),
  };
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render(scene, beam, spec, 0, frame);
  const expected = new Uint8Array(frame.segment);
  let nonZero = 0;
  for (let i = 0; i < expected.length; i++) if (expected[i]! > 0) nonZero++;
  assert.ok(nonZero > 100, `expected >100 Rodero LV segment samples, got ${nonZero}`);

  // Simulate GPU renderDisplay with needSegments=false clearing frame.segment
  frame.segment.fill(0);
  populateLvSegmentsFromStructure(frame, scene, beam, spec);
  assert.deepEqual(frame.segment, expected, 'Rodero populateLvSegmentsFromStructure must match heartClassifier bit-for-bit');
});
