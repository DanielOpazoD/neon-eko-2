import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { fastAtan2 } from '@/core/noise';
import { add, scale } from '@/core/vec3';
import { anchorsCached } from './anchors';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { classifyAorticExtension } from './aorticExtension';
import { classifyChambers, FAR_FROM_HEART_CM } from './classify';
import { classifyAorticRoot } from './classify/aorticRoot';
import { classifyAtria } from './classify/atria';
import {
  SVC_ROOF_FILLET_CM,
  SVC_ROOF_SLEEVE_CM,
  SVC_WALL_CM,
  svcDistance,
  svcRoofLumenFillet,
  svcRoofWallFillet,
} from './classify/atriaVessels';
import { ctx } from './classify/context';
import { classifyLeftVentricle } from './classify/leftVentricle';
import { classifyValves } from './classify/valves';
import { torsoToHeart } from './heartFrame';
import { classifyHeart, computeHeartPose, heartAnchors } from './heartModel';
import {
  IAS_FOSSA_CM,
  IAS_FOSSA_DESCENT_SHARE,
  IAS_FOSSA_REF_CM,
  IAS_LEFT_FACE_CM,
  IAS_MUSCULAR_ANALYTIC_CM,
  IAS_MUSCULAR_CM,
  iasThicknessFor,
} from './laGeometry';
import { lvProfileDG, lvProfileG } from './lvShape';
import { smin } from './sdf';
import { makeSample, Structure, Tissue } from './tissue';
import { skirtOffsetAt, tvInflowSdf } from './valveSkirt';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { noiseLatticeTexels } from '@/simulator/renderer/gpu/glHelpers';
import { GLSL_COMMON } from '@/simulator/renderer/gpu/glslCommon';
import { GLSL_HEART } from '@/simulator/renderer/gpu/glslHeart';
import { packScene, PARAM_TEXELS } from '@/simulator/renderer/gpu/paramLayout';
import { glslMirrors, MIRROR_TOLERANCE, mirrorDeviation, type GlslBindings } from '@/simulator/renderer/gpu/shaderMirrors';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';

const NORMAL = 'normal-excellent-window';

test('Analytic IAS preserves fossa thinning vs muscular rim relief in subcostal-4C & PSAX-AV while atrialVolumeReference stays untouched', () => {
  assert.equal(iasThicknessFor(0, IAS_FOSSA_CM, IAS_MUSCULAR_ANALYTIC_CM), IAS_FOSSA_CM);
  assert.equal(iasThicknessFor(1.8, IAS_FOSSA_CM, IAS_MUSCULAR_ANALYTIC_CM), IAS_MUSCULAR_ANALYTIC_CM);

  const c = loadCaseById(NORMAL);
  const { heart, tables } = buildCaseModels(c, REST_PATIENT);
  const refHeart = { ...heart, atrialVolumeReference: true, _anchors: undefined };
  const A = anchorsCached(heart);
  const hp = computeHeartPose(heart, cycleStateAt(tables, 0));
  const q = makeSample();

  const xRun = (model: typeof heart, y: number, z: number) => {
    let n = 0;
    for (let x = A.iasX - 0.8; x <= A.iasX + 0.8; x += 0.01) {
      if (classifyHeart(model, hp, x + hp.swingX, y, z, q) && q.structure === Structure.InteratrialSeptum) n++;
    }
    return n * 0.01;
  };

  const zF = A.fossaZ + IAS_FOSSA_DESCENT_SHARE * hp.zAnn;
  const analyticFossa = xRun(heart, A.fossaY, zF);
  const analyticSupRim = xRun(heart, A.fossaY, zF - 1.35);
  assert.ok(analyticFossa >= 0.14 && analyticFossa <= 0.18, `Analytic fossa thickness ${analyticFossa.toFixed(3)} cm`);
  assert.ok(analyticSupRim >= 0.26 && analyticSupRim <= 0.36, `Analytic superior rim ${analyticSupRim.toFixed(3)} cm`);
  assert.ok(analyticSupRim / analyticFossa >= 1.65, `Expected >= 1.65x fossa/limbus relief`);

  const refFossa = xRun(refHeart, A.fossaY, zF);
  const refSupRim = xRun(refHeart, A.fossaY, zF - 1.35);
  assert.ok(
    Math.abs(refFossa - IAS_FOSSA_REF_CM) <= 0.02,
    `atrialVolumeReference fossa thickness drifted: ${refFossa.toFixed(3)} vs ${IAS_FOSSA_REF_CM}`,
  );
  assert.ok(
    Math.abs(refSupRim - IAS_MUSCULAR_CM) <= 0.03,
    `atrialVolumeReference muscular thickness drifted: ${refSupRim.toFixed(3)} vs ${IAS_MUSCULAR_CM}`,
  );

  for (const [view, pos] of [
    ['subcostal-4c', 'subcostal-supine'],
    ['psax-av', 'left-lateral'],
  ] as const) {
    const models = buildCaseModels(c, { ...REST_PATIENT, position: pos });
    const pose = computeHeartPose(models.heart, cycleStateAt(models.tables, 0));
    const anc = anchorsCached(models.heart);
    const beam = beamFrameFromPose(
      poseFromControl(models.thorax, canonicalControl(getViewTarget(view), models.heart, models.thorax)),
      1,
    );
    let fossaSamples = 0;
    let rimSamples = 0;
    for (let fy = 7.0; fy <= 14.5; fy += 0.05) {
      for (let lx = -5.5; lx <= 2.0; lx += 0.05) {
        const pH = torsoToHeart(
          models.heart.frame,
          add(beam.origin, add(scale(beam.forward, fy), scale(beam.lateral, lx))),
        );
        if (!classifyHeart(models.heart, pose, pH.x, pH.y, pH.z, q) || q.structure !== Structure.InteratrialSeptum) {
          continue;
        }
        const fo = Math.hypot((q.my - anc.fossaY) / 0.6, (q.mz - anc.fossaZ - IAS_FOSSA_DESCENT_SHARE * pose.zAnn) / 0.7);
        if (fo < 0.85) fossaSamples++;
        else if (fo > 1.4) rimSamples++;
      }
    }
    assert.ok(fossaSamples >= 10 && rimSamples >= 30, `${view}: expected fossa (${fossaSamples}) & limbus (${rimSamples})`);
  }
});

test('SVC–RA roof junction has smooth filleted transition in analytic mode, gated off in atrialVolumeReference', () => {
  // Scalar fillet invariants: congruent inner boundary, tangential outer handoff, strict visceral sac containment
  assert.equal(svcRoofWallFillet(0, 0, 0.16), svcRoofLumenFillet(0, 0));
  assert.ok(svcRoofLumenFillet(0.03, 0.03) < 0, 'Inner ostial corner should round smoothly into blood');
  assert.ok(
    svcRoofWallFillet(0.16 + SVC_ROOF_SLEEVE_CM, SVC_WALL_CM, 0.16) >= 0.16 - 1e-12,
    'Outer RA wall fillet must hand off tangentially to the 1.2 mm SVC vessel wall',
  );
  for (let d = -0.1; d <= 0.5; d += 0.05) {
    for (let s = -0.1; s <= 0.5; s += 0.05) {
      const wall = svcRoofWallFillet(d, s, 0.16);
      const sac = Math.max(d - 0.16, smin(d, s, 0.32));
      assert.ok(wall >= sac - 1e-12, `Wall fillet (${wall}) must never protrude outside visceral sac (${sac})`);
    }
  }

  const c = loadCaseById(NORMAL);
  const { heart, tables } = buildCaseModels(c, REST_PATIENT);
  const refHeart = { ...heart, atrialVolumeReference: true, _anchors: undefined };
  const A = anchorsCached(heart);
  const refA = heartAnchors(refHeart);
  const q = makeSample();

  const edPose = computeHeartPose(heart, cycleStateAt(tables, 0));
  let filletedWallSamples = 0;
  let filletedLumenSamples = 0;
  for (let z = -3.4; z <= -1.4; z += 0.05) {
    for (let x = -5.6; x <= -2.0; x += 0.05) {
      for (let y = -2.8; y <= -1.0; y += 0.06) {
        const svc = svcDistance(A, x, y, z);
        if (svc < 0 || svc > SVC_ROOF_FILLET_CM) continue;
        if (!classifyHeart(heart, edPose, x + edPose.swingX, y, z, q)) continue;
        if (q.structure === Structure.Svc && q.tissue === Tissue.Blood) filletedLumenSamples++;
        if (q.structure === Structure.RaWall && svc < SVC_WALL_CM) filletedWallSamples++;
      }
    }
  }
  assert.ok(filletedLumenSamples > 0, `Expected smooth SVC roof lumen fillet samples, got ${filletedLumenSamples}`);
  assert.ok(filletedWallSamples > 20, `Expected smooth RA-to-SVC roof wall fillet samples, got ${filletedWallSamples}`);

  // Gated strictly off in atrialVolumeReference (no svc >= 0 samples labelled as SVC Blood via fillet)
  let refFilletLumen = 0;
  for (let z = -3.4; z <= -1.6; z += 0.06) {
    for (let x = -5.4; x <= -2.0; x += 0.06) {
      for (let y = -2.4; y <= -0.4; y += 0.08) {
        const svc = svcDistance(refA, x, y, z);
        if (svc < 0 || svc > SVC_ROOF_FILLET_CM) continue;
        if (
          classifyHeart(refHeart, edPose, x + edPose.swingX, y, z, q) &&
          q.structure === Structure.Svc &&
          q.tissue === Tissue.Blood
        ) {
          refFilletLumen++;
        }
      }
    }
  }
  assert.equal(refFilletLumen, 0, `atrialVolumeReference must not apply analytic SVC roof fillet`);
});

test('1:1 CPU↔GLSL parity for SVC–RA roof junction fillets and classifyAtria IAS/SVC point clouds', () => {
  const mirrors = glslMirrors([GLSL_COMMON + GLSL_HEART]);

  const scalarChecks: [string, (...args: number[]) => number, number[][]][] = [
    [
      'svcRoofLumenFillet',
      svcRoofLumenFillet,
      [
        [-0.2, 0.1],
        [0.0, 0.0],
        [0.04, 0.04],
        [0.05, 0.12],
        [0.18, 0.02],
        [0.3, 0.3],
      ],
    ],
    [
      'svcRoofWallFillet',
      svcRoofWallFillet,
      [
        [0.0, 0.0, 0.16],
        [0.06, 0.08, 0.16],
        [0.16, 0.12, 0.16],
        [0.24, 0.06, 0.16],
        [0.28, 0.12, 0.16],
        [0.12, 0.04, 0.22],
      ],
    ],
  ];
  for (const [name, cpuFn, inputs] of scalarChecks) {
    const m = mirrors.find((x) => x.tsName === name);
    assert.ok(m?.glsl, `Missing GLSL mirror for ${name}`);
    for (const args of inputs) {
      const cpu = cpuFn(...args);
      const glsl = m.glsl(...args) as number;
      assert.ok(Math.abs(cpu - glsl) < 1e-12, `${name}(${args.join(', ')}): CPU ${cpu} vs GLSL ${glsl}`);
    }
  }

  const c = loadCaseById(NORMAL);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const A = anchorsCached(heart);
  const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('a4c'), heart, thorax)), 1);
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'high');
  const physics = scenePhysicsFor(c, DEFAULT_ACQUISITION);
  const texels = noiseLatticeTexels(physics.seed);
  const blockNames = ['classifyChambers', 'rootCoordinates', 'classifyValves', 'classifyLeftVentricle', 'classifyAorticRoot', 'classifyAtria'] as const;

  let iasChecked = 0;
  let svcChecked = 0;
  let raWallChecked = 0;

  for (const phase of [0, tables.endSystoleS / tables.rrS]) {
    const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
    const data = new Float64Array(PARAM_TEXELS * 4);
    packScene({ heart, thorax, heartPose: pose, physics }, beam, spec, {
      data: data as unknown as Float32Array,
    });
    const bindings: GlslBindings = {
      P: (i) => data[i as number]!,
      uNoise: (coord) => {
        const [x, y, z] = coord as number[];
        const j = ((z! * 128 + y!) * 128 + x!) * 4;
        return [0, 1, 2, 3].map((k) => texels[j + k]! / 255);
      },
      lvProfileG: (z) => lvProfileG(heart.lv.shape, z as number),
      lvProfileDG: (z) => lvProfileDG(heart.lv.shape, z as number),
      tvOffsetAt: (q) => skirtOffsetAt(pose.valves.tv, (q as number[])[0]!, (q as number[])[1]!, true),
      tvInflowSdf: (p) =>
        tvInflowSdf((p as number[])[0]!, (p as number[])[1]!, (p as number[])[2]!, pose.valves.tv, pose.tvZ),
    };
    const runs = Object.fromEntries(
      blockNames.map((n) => {
        const m = mirrors.find((x) => x.kind === 'block' && x.tsName === n);
        assert.ok(m?.bindBlock, `Missing GLSL block mirror for ${n}`);
        return [
          n,
          m.bindBlock(
            n === 'rootCoordinates'
              ? { ...bindings, atan: (y, x) => fastAtan2(y as number, x as number) }
              : bindings,
          ),
        ];
      }),
    );

    const points: [number, number, number][] = [];
    const zF = A.fossaZ + IAS_FOSSA_DESCENT_SHARE * pose.zAnn;
    for (let dx = -0.5; dx <= 0.45; dx += 0.08) {
      for (let dy = -1.0; dy <= 1.0; dy += 0.25) {
        for (let dz = -1.4; dz <= 1.4; dz += 0.2) {
          points.push([pose.swingX + A.iasX + IAS_LEFT_FACE_CM + dx, A.fossaY + dy, zF + dz]);
        }
      }
    }
    for (let x = -5.0; x <= -2.4; x += 0.16) {
      for (let y = -2.2; y <= -0.6; y += 0.16) {
        for (let z = -3.0; z <= -1.6; z += 0.14) {
          points.push([pose.swingX + x, y, z]);
        }
      }
    }

    const aorta = makeSample();
    const out = makeSample();
    const cpuAtria = makeSample();

    for (const [x0, y, z] of points) {
      aorta.sdf = FAR_FROM_HEART_CM;
      classifyAorticExtension(pose.aorta, x0, y, z, aorta);
      const known: Record<string, unknown> = { p0: [x0, y, z], vascularDistance: aorta.sdf };
      let stoppedBeforeAtria = false;
      for (const n of blockNames) {
        if (n === 'classifyLeftVentricle') known.az = fastAtan2(known.y as number, known.x as number);
        known.s = { membraneCm: 0, mineralFraction: 0, myo: {} };
        const run = runs[n]!(known);
        if (n === 'classifyAtria') {
          classifyChambers(heart, pose, x0, y, z, out);
          ctx.aaOuter = aorta.sdf;
          if (classifyValves(ctx) || classifyLeftVentricle(ctx) || classifyAorticRoot(ctx)) {
            assert.fail('CPU stopped before classifyAtria while GLSL reached classifyAtria');
          }
          cpuAtria.membraneCm = 0;
          cpuAtria.mineralFraction = 0;
          ctx.out = cpuAtria;
          const cpuHit = classifyAtria(ctx);
          const glslHit = run.returned === true;
          assert.equal(glslHit, cpuHit, `Hit mismatch at (${x0.toFixed(3)}, ${y.toFixed(3)}, ${z.toFixed(3)}) φ=${phase}`);
          if (cpuHit) {
            const gs = run.values.s as {
              structure: number;
              tissue: number;
              sdf: number;
              n: number[];
              m: number[];
            };
            assert.equal(gs.structure, cpuAtria.structure);
            assert.equal(gs.tissue, cpuAtria.tissue);
            const dev = mirrorDeviation(
              [cpuAtria.sdf, cpuAtria.nx, cpuAtria.ny, cpuAtria.nz, cpuAtria.mx, cpuAtria.my, cpuAtria.mz],
              [gs.sdf, ...gs.n, ...gs.m],
            );
            assert.ok(
              dev <= MIRROR_TOLERANCE,
              `Sample deviation ${dev} at (${x0.toFixed(3)}, ${y.toFixed(3)}, ${z.toFixed(3)}) structure=${cpuAtria.structure}`,
            );
            if (cpuAtria.structure === Structure.InteratrialSeptum) iasChecked++;
            if (cpuAtria.structure === Structure.Svc) svcChecked++;
            if (cpuAtria.structure === Structure.RaWall) raWallChecked++;
          }
        } else {
          if (run.returned !== undefined) {
            stoppedBeforeAtria = true;
            break;
          }
          Object.assign(known, run.values);
        }
      }
      if (stoppedBeforeAtria) continue;
    }
  }
  assert.ok(iasChecked >= 200, `Expected >= 200 IAS parity points, checked ${iasChecked}`);
  assert.ok(svcChecked >= 200, `Expected >= 200 SVC parity points, checked ${svcChecked}`);
  assert.ok(raWallChecked >= 200, `Expected >= 200 RaWall parity points, checked ${raWallChecked}`);
});
