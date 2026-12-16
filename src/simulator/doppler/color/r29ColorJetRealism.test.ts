import test from 'node:test';
import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { cross, dot, normalize, v3 } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import {
  ColorFieldDriver,
  HeartFrameBeam,
  sampleColorFlowBox,
  type ColorUpdateContext,
} from '@/simulator/core/colorFieldDriver';
import {
  buildFlowParams,
  FLOW_MASK_AR_JET,
  FLOW_MASK_MR_JET,
  FLOW_MASK_MR_PISA,
  type FlowSample,
} from '@/simulator/doppler/flow-primitives/flowField';
import { fadeOut, freeJetCentreline } from '@/simulator/doppler/flow-primitives/jetProfiles';
import {
  aorticRegurgitantFrame,
  mitralRegurgitantOrigin,
  mrJetInitialDirection,
  sampleRegurgitantJets,
} from '@/simulator/doppler/flow-primitives/regurgitantJets';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { computeDopplerBoxBounds } from '@/simulator/renderer/gpu/deferredDoppler';
import { GLSL_PRESENT_FRAG } from '@/simulator/renderer/gpu/glslImage';
import {
  COLOR_MAP,
  COLOR_PALETTE_IDS,
  COLOR_PALETTES,
  colorMap,
  colorMapDefinesGlsl,
  colorMapGlsl,
  colorVarianceBlend,
} from '@/simulator/renderer/postprocess/colorMap';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import {
  allocPolarFrame,
  CALIBRATED_SPEC,
  DEFAULT_ACQUISITION,
  type PolarFrameSpec,
  type Scene,
} from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  colorBoxForView,
  DEFAULT_COLOR,
  VIEW_COLOR_BOX_PRESETS,
  type ColorSettings,
} from './colorDoppler';

function freshSample(): FlowSample {
  return { vx: 0, vy: 0, vz: 0, dispersion: 0, mixingWidthMps: 0, present: 0 };
}

test('R29 #1a: MR & AR vena contracta (along < 0.35 cm) and rho = 0 CW centerline stay invariant while downstream shear-layer eddies & MR mixingWidth activate', () => {
  // 1. MR central jet (hfref-severe-mr)
  {
    const c = loadCaseById('hfref-severe-mr');
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const phase = 0.22;
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const orig = mitralRegurgitantOrigin(flow, hp);
    const dir = mrJetInitialDirection(flow.mrJetDirRad);
    const q = sampleTable(m.tables.mrFlowMlps, phase);
    const vj = Math.max(1e-3, sampleTable(m.tables.mrVelocityMps, phase));
    const areaEff = Math.min(flow.mrEroCm2, q / vj / 100);
    const rVc = Math.sqrt(areaEff / Math.PI);

    // Axisymmetric invariance inside VC neck (along < 0.35 cm): zero azimuthal eddy modulation
    for (const along of [0.1, 0.25, 0.34]) {
      const rho = 0.7 * rVc;
      const speeds: number[] = [];
      for (const phi of [0, Math.PI / 2, Math.PI, (3 * Math.PI) / 2]) {
        const s = freshSample();
        sampleRegurgitantJets(
          flow,
          m.tables,
          hp,
          phase,
          orig.x + dir.x * along + rho * Math.cos(phi),
          orig.y + dir.y * along + rho * Math.sin(phi),
          orig.z + dir.z * along,
          s,
          FLOW_MASK_MR_JET,
        );
        speeds.push(Math.hypot(s.vx, s.vy, s.vz));
        assert.equal(s.mixingWidthMps, 0, `MR VC neck along=${along} must stay laminar with mixingWidthMps=0`);
      }
      const spread = Math.max(...speeds) - Math.min(...speeds);
      assert.ok(spread < 1e-9, `MR VC neck along=${along} must stay axisymmetric, got spread=${spread}`);
    }

    // Centerline (rho = 0) CW peak velocity invariance across along <= 3.5 cm
    for (const along of [0.15, 0.3, 1.0, 2.0, 3.0, 3.5]) {
      const s = freshSample();
      sampleRegurgitantJets(
        flow,
        m.tables,
        hp,
        phase,
        orig.x + dir.x * along,
        orig.y + dir.y * along,
        orig.z + dir.z * along,
        s,
        FLOW_MASK_MR_JET,
      );
      const expected = vj * freeJetCentreline(along, 2 * rVc);
      const actual = Math.hypot(s.vx, s.vy, s.vz);
      assert.ok(
        Math.abs(actual - expected) < 1e-6,
        `MR centerline at along=${along}: expected ${expected.toFixed(5)}, got ${actual.toFixed(5)}`,
      );
    }

    // Downstream off-center shear layer: phase-advected azimuthal eddies + non-zero mixingWidthMps
    const alongDown = 2.0;
    const expandAlong = alongDown - 0.35;
    const baseRHalf = 0.84 * (rVc + expandAlong * 0.28 * (1 - 0.055 * Math.min(4, expandAlong)));
    const rhoEdge = 0.85 * baseRHalf;
    const azSpeeds: number[] = [];
    let maxMix = 0;
    for (let k = 0; k < 8; k++) {
      const phi = (k * Math.PI) / 4;
      const s = freshSample();
      sampleRegurgitantJets(
        flow,
        m.tables,
        hp,
        phase,
        orig.x + dir.x * alongDown + rhoEdge * Math.cos(phi),
        orig.y + dir.y * alongDown + rhoEdge * Math.sin(phi),
        orig.z + dir.z * alongDown,
        s,
        FLOW_MASK_MR_JET,
      );
      azSpeeds.push(Math.hypot(s.vx, s.vy, s.vz));
      maxMix = Math.max(maxMix, s.mixingWidthMps ?? 0);
    }
    const azSpan = Math.max(...azSpeeds) - Math.min(...azSpeeds);
    assert.ok(azSpan > 0.2, `MR downstream shear layer should show organic azimuthal eddy variation, got span=${azSpan.toFixed(3)}`);
    assert.ok(maxMix > 0.15, `MR downstream shear layer should populate mixingWidthMps > 0.15, got ${maxMix.toFixed(3)}`);

    // LV PISA remains strictly laminar with zero mixingWidthMps
    const pisa = freshSample();
    sampleRegurgitantJets(flow, m.tables, hp, phase, orig.x, orig.y, orig.z + 0.5, pisa, FLOW_MASK_MR_PISA);
    assert.equal(pisa.present, 1);
    assert.ok(pisa.dispersion <= 0.08, `MR LV PISA dispersion must stay laminar, got ${pisa.dispersion}`);
    assert.equal(pisa.mixingWidthMps, 0);
  }

  // 2. AR jet (aortic-regurgitation-severe)
  {
    const c = loadCaseById('aortic-regurgitation-severe');
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const phase = 0.56;
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const frame = aorticRegurgitantFrame(flow, hp)!;
    const ax = frame.axis;
    const u1 = normalize(cross(ax, v3(0, 1, 0)));
    const u2 = cross(ax, u1);
    const vj = sampleTable(m.tables.arFlowMlps, phase) / (100 * flow.arEroCm2);
    const rVc = Math.sqrt(flow.arEroCm2 / Math.PI);

    // VC neck (along < 0.35 cm): exact peak velocity on axis & axisymmetric off-center
    for (const along of [0.1, 0.25, 0.34]) {
      const sAxis = freshSample();
      sampleRegurgitantJets(
        flow,
        m.tables,
        hp,
        phase,
        frame.centre.x - ax.x * along,
        frame.centre.y - ax.y * along,
        frame.centre.z - ax.z * along,
        sAxis,
        FLOW_MASK_AR_JET,
      );
      const axisSpeed = -dot(ax, v3(sAxis.vx, sAxis.vy, sAxis.vz));
      assert.ok(
        Math.abs(axisSpeed - vj) < 1e-5,
        `AR VC neck centerline along=${along}: expected ${vj.toFixed(5)}, got ${axisSpeed.toFixed(5)}`,
      );

      const rho = 0.7 * rVc;
      const ring: number[] = [];
      for (const phi of [0, Math.PI / 2, Math.PI, (3 * Math.PI) / 2]) {
        const rx = rho * (Math.cos(phi) * u1.x + Math.sin(phi) * u2.x);
        const ry = rho * (Math.cos(phi) * u1.y + Math.sin(phi) * u2.y);
        const rz = rho * (Math.cos(phi) * u1.z + Math.sin(phi) * u2.z);
        const s = freshSample();
        sampleRegurgitantJets(
          flow,
          m.tables,
          hp,
          phase,
          frame.centre.x - ax.x * along + rx,
          frame.centre.y - ax.y * along + ry,
          frame.centre.z - ax.z * along + rz,
          s,
          FLOW_MASK_AR_JET,
        );
        ring.push(Math.hypot(s.vx, s.vy, s.vz));
      }
      const spread = Math.max(...ring) - Math.min(...ring);
      assert.ok(spread < 1e-9, `AR VC neck along=${along} must stay axisymmetric, got spread=${spread}`);
    }

    // Centerline (rho = 0) at along = 2.0 cm is phase-invariant relative to eddy advection
    const sampleArCenter = (ph: number, along: number) => {
      const amlBend = 0.11 * ((along - 0.35) / (2.2 - 0.35) >= 1 ? 1 : (3 * ((along - 0.35) / 1.85) ** 2 - 2 * ((along - 0.35) / 1.85) ** 3));
      const shiftY = -amlBend * Math.max(0, along - 0.35);
      const bendX = -ax.x * ax.y, bendY = 1 - ax.y * ax.y, bendZ = -ax.z * ax.y;
      const s = freshSample();
      sampleRegurgitantJets(
        flow,
        m.tables,
        hp,
        ph,
        frame.centre.x - ax.x * along + bendX * shiftY,
        frame.centre.y - ax.y * along + bendY * shiftY,
        frame.centre.z - ax.z * along + bendZ * shiftY,
        s,
        FLOW_MASK_AR_JET,
      );
      const qNow = sampleTable(m.tables.arFlowMlps, ph);
      return Math.hypot(s.vx, s.vy, s.vz) / (qNow / (100 * flow.arEroCm2));
    };
    const normA = sampleArCenter(0.56, 2.2);
    const normB = sampleArCenter(0.72, 2.2);
    assert.ok(
      Math.abs(normA - normB) < 1e-6,
      `AR rho=0 normalized centerline must stay invariant across phase advection (${normA.toFixed(6)} vs ${normB.toFixed(6)})`,
    );
  }
});

test('R29 #1b: MR & AR distal tips round off parabolically (outer flank fades well ahead of axis, zero flat cutoff)', () => {
  // 1. MR central jet distal rounding (hfref-severe-mr)
  {
    const c = loadCaseById('hfref-severe-mr');
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const phase = 0.22;
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const orig = mitralRegurgitantOrigin(flow, hp);
    const dir = mrJetInitialDirection(flow.mrJetDirRad);
    const q = sampleTable(m.tables.mrFlowMlps, phase);
    const vj = Math.max(1e-3, sampleTable(m.tables.mrVelocityMps, phase));
    const rVc = Math.sqrt(Math.min(flow.mrEroCm2, q / vj / 100) / Math.PI);

    const mrSpeedAt = (along: number, rhoFrac: number): number => {
      const expandAlong = Math.max(0, along - 0.35);
      const baseRHalf = 0.84 * (rVc + expandAlong * 0.28 * (1 - 0.055 * Math.min(4, expandAlong)));
      const rho = rhoFrac * baseRHalf;
      // Average across 4 azimuths to isolate parabolic distal tip contour from eddy oscillation
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        const phi = (k * Math.PI) / 2;
        const s = freshSample();
        sampleRegurgitantJets(
          flow,
          m.tables,
          hp,
          phase,
          orig.x + dir.x * along + rho * Math.cos(phi),
          orig.y + dir.y * along + rho * Math.sin(phi),
          orig.z + dir.z * along,
          s,
          FLOW_MASK_MR_JET,
        );
        sum += Math.hypot(s.vx, s.vy, s.vz);
      }
      return sum / 4;
    };

    const reachFor = (rhoFrac: number): number => {
      let last = 0;
      for (let along = 3.0; along <= 5.7; along += 0.05) {
        if (mrSpeedAt(along, rhoFrac) >= 0.15) last = along;
      }
      return last;
    };
    const reachAxis = reachFor(0);
    const reachMid = reachFor(0.65);
    const reachEdge = reachFor(1.0);
    assert.ok(
      reachAxis > reachMid + 0.3 && reachMid > reachEdge + 0.4 && reachAxis - reachEdge >= 0.9,
      `MR distal tip must round off smoothly (axis=${reachAxis.toFixed(2)}, mid=${reachMid.toFixed(2)}, edge=${reachEdge.toFixed(2)} cm)`,
    );
    assert.ok(
      mrSpeedAt(4.6, 0) > 0.5 && mrSpeedAt(4.6, 1.0) < 0.05,
      `At MR along=4.6 cm axis should still carry flow (${mrSpeedAt(4.6, 0).toFixed(2)}) while outer flank has faded (${mrSpeedAt(4.6, 1.0).toFixed(3)})`,
    );
  }

  // 2. AR jet distal rounding (aortic-regurgitation-severe)
  {
    const c = loadCaseById('aortic-regurgitation-severe');
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const phase = 0.56;
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const frame = aorticRegurgitantFrame(flow, hp)!;
    const ax = frame.axis;
    const u1 = normalize(cross(ax, v3(0, 1, 0)));
    const u2 = cross(ax, u1);
    const rVc = Math.sqrt(flow.arEroCm2 / Math.PI);
    const bendX = -ax.x * ax.y, bendY = 1 - ax.y * ax.y, bendZ = -ax.z * ax.y;

    const arSpeedAt = (along: number, rhoFrac: number): number => {
      const expandAlong = Math.max(0, along - 0.35);
      const baseRHalf = 0.84 * (rVc + expandAlong * 0.3 * (1 - 0.05 * Math.min(4, expandAlong)));
      const rho = rhoFrac * baseRHalf;
      const shiftY = -0.11 * Math.max(0, along - 0.35);
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        const phi = (k * Math.PI) / 2;
        const rx = rho * (Math.cos(phi) * u1.x + Math.sin(phi) * u2.x);
        const ry = rho * (Math.cos(phi) * u1.y + Math.sin(phi) * u2.y);
        const rz = rho * (Math.cos(phi) * u1.z + Math.sin(phi) * u2.z);
        const s = freshSample();
        sampleRegurgitantJets(
          flow,
          m.tables,
          hp,
          phase,
          frame.centre.x - ax.x * along + bendX * shiftY + rx,
          frame.centre.y - ax.y * along + bendY * shiftY + ry,
          frame.centre.z - ax.z * along + bendZ * shiftY + rz,
          s,
          FLOW_MASK_AR_JET,
        );
        sum += Math.hypot(s.vx, s.vy, s.vz);
      }
      return sum / 4;
    };

    const reachFor = (rhoFrac: number): number => {
      let last = 0;
      for (let along = 3.5; along <= 5.95; along += 0.05) {
        if (arSpeedAt(along, rhoFrac) >= 0.15) last = along;
      }
      return last;
    };
    const reachAxis = reachFor(0);
    const reachMid = reachFor(0.65);
    const reachEdge = reachFor(1.0);
    assert.ok(
      reachAxis > reachMid + 0.25 && reachMid > reachEdge + 0.35 && reachAxis - reachEdge >= 0.75,
      `AR distal tip must round off smoothly (axis=${reachAxis.toFixed(2)}, mid=${reachMid.toFixed(2)}, edge=${reachEdge.toFixed(2)} cm)`,
    );
    assert.ok(
      arSpeedAt(5.0, 0) > 0.35 && arSpeedAt(5.0, 1.0) < 0.02,
      `At AR along=5.0 cm axis should still carry flow (${arSpeedAt(5.0, 0).toFixed(2)}) while outer flank has rounded off (${arSpeedAt(5.0, 1.0).toFixed(3)})`,
    );
  }
});

test('R29 #2 & #4: hfref-severe-mr A4C restores laminar LV PISA convergence, preserves off-plane MR turbulence, and extends dilated LA ROI past 14.8 cm at depthCm = 18', () => {
  const sectorRad = (80 * Math.PI) / 180;
  // depthCm <= 16 presets remain 100% identical
  for (const [viewId, preset] of Object.entries(VIEW_COLOR_BOX_PRESETS)) {
    assert.deepEqual(
      colorBoxForView(viewId, 16, sectorRad),
      preset,
      `depthCm=16 preset for ${viewId} must remain identical`,
    );
  }
  // depthCm = 18 smoothly extends boxRMaxCm beyond 14.8 cm for dilated hearts
  const box18 = colorBoxForView('a4c', 18, sectorRad);
  assert.ok(
    Math.abs(box18.boxRMaxCm - (VIEW_COLOR_BOX_PRESETS.a4c!.boxRMaxCm + 2 * 0.85)) < 1e-9,
    `Expected A4C depthCm=18 boxRMaxCm=16.5, got ${box18.boxRMaxCm}`,
  );

  // Render canonical hfref-severe-mr A4C at depthCm = 18, phase = 0.22
  const caseDef = loadCaseById('hfref-severe-mr');
  const models = buildCaseModels(caseDef, REST_PATIENT);
  const flow = buildFlowParams(caseDef, models.heart, models.tables, models.thorax);
  const ctrl = canonicalControl(getViewTarget('a4c'), models.heart, models.thorax);
  const beam = beamFrameFromPose(poseFromControl(models.thorax, ctrl));
  const phase = 0.22;
  const hp = computeHeartPose(models.heart, cycleStateAt(models.tables, phase, flow.flowPeaks));
  const spec: PolarFrameSpec = { ...CALIBRATED_SPEC, depthCm: 18 };
  const scene: Scene = {
    heart: models.heart,
    thorax: models.thorax,
    heartPose: hp,
    physics: scenePhysicsFor(caseDef, DEFAULT_ACQUISITION),
  };
  const frame = allocPolarFrame(spec);
  new ProceduralSliceRenderer().render(scene, beam, spec, phase, frame);

  const color: ColorSettings = { ...DEFAULT_COLOR, ...box18, persistence: 0 };
  const driver = new ColorFieldDriver();
  driver.resize(spec.lines * spec.samples);
  const ctx: ColorUpdateContext = {
    frame,
    scene,
    heart: models.heart,
    flow,
    tables: models.tables,
    beam,
    spec,
    phase,
    probe: ctrl,
    color,
    frequencyMHz: DEFAULT_ACQUISITION.frequencyMHz,
    harmonics: DEFAULT_ACQUISITION.harmonics,
    modelVersion: 1,
    timeS: 0,
    frameIntervalS: 1 / 30,
    seed: caseDef.seed,
  };
  const stepped = driver.step(ctx);
  const vel = stepped.vel!;
  const variance = stepped.variance!;

  const bnd = computeDopplerBoxBounds(spec, color);
  const nBox = bnd.boxW * bnd.boxH;
  const raw = new Float32Array(nBox * 4);
  const disp = new Float32Array(nBox);
  const vPerp = new Float32Array(nBox);
  sampleColorFlowBox(
    { frame, scene, heart: models.heart, flow, tables: models.tables, beam, spec, phase, color },
    bnd,
    0,
    new Float64Array(bnd.boxH).fill(phase),
    raw,
    undefined,
    { disp, vPerp },
  );

  const hb = new HeartFrameBeam(models.heart, beam, spec);
  const orig = mitralRegurgitantOrigin(flow, hp);
  const dr = spec.depthCm / spec.samples;

  let lvPisaPx = 0;
  let lvMaxDisp = 0;
  let laColPx = 0;
  let laDeepPx = 0;
  let laMaxR = 0;
  let laMaxDisp = 0;
  let laTurbPx = 0;

  for (let li = bnd.liMin; li <= bnd.liMax; li++) {
    hb.line(li);
    for (let si = bnd.siMin; si <= bnd.siMax; si++) {
      const idx = li * spec.samples + si;
      if (frame.tissue[idx] !== Tissue.Blood) continue;
      const st = frame.structure[idx]!;
      const r = (si + 0.5) * dr;
      const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
      if (st === Structure.LvCavity) {
        if (raw[g * 4 + 2]! > 0) lvMaxDisp = Math.max(lvMaxDisp, disp[g]!);
        const hx = hb.ox + hb.dx * r - hp.swingX;
        const hy = hb.oy + hb.dy * r;
        const hz = hb.oz + hb.dz * r;
        if (Number.isFinite(vel[idx]!) && Math.hypot(hx - orig.x, hy - orig.y, hz - orig.z) < 2.2) {
          lvPisaPx++;
        }
      } else if (st === Structure.LaCavity) {
        if (raw[g * 4 + 2]! > 0) laMaxDisp = Math.max(laMaxDisp, disp[g]!);
        if (Number.isFinite(vel[idx]!)) {
          laColPx++;
          if (r > laMaxR) laMaxR = r;
          if (r > 14.8) laDeepPx++;
          if (variance[idx]! > COLOR_MAP.VARIANCE_MIN) laTurbPx++;
        }
      }
    }
  }

  assert.ok(lvPisaPx >= 40, `Expected visible LV PISA hemisphere in hfref-severe-mr A4C (>= 40 px), got ${lvPisaPx}`);
  assert.ok(lvMaxDisp <= 0.1, `hfref-severe-mr A4C LV PISA must remain strictly laminar (<= 0.10), got ${lvMaxDisp.toFixed(3)}`);
  assert.ok(laDeepPx >= 25 && laMaxR >= 15.5, `Dilated LA MR color at depthCm=18 must extend past 14.8 cm (deepPx=${laDeepPx}, maxR=${laMaxR.toFixed(2)} cm)`);
  assert.ok(
    laColPx >= 300 && laMaxDisp >= 0.3 && laTurbPx / laColPx >= 0.7,
    `Off-plane hfref-severe-mr LA MR must stay turbulent (maxDisp=${laMaxDisp.toFixed(2)}, turbShare=${(laTurbPx / Math.max(1, laColPx)).toFixed(2)})`,
  );
});

test('R29 #3: CPU colorMap matches colorMapGlsl expectations and avoids flat G=226 zebra clipping at mid-variance', () => {
  assert.equal(COLOR_MAP.VARIANCE_MIN, 0.24);
  assert.equal(COLOR_MAP.VARIANCE_GAIN, 1.95);
  assert.equal(COLOR_MAP.VARIANCE_GREEN, 204);
  assert.equal(COLOR_MAP.VARIANCE_FADE, 0.18);

  const defs = colorMapDefinesGlsl();
  const glsl = colorMapGlsl();
  assert.ok(defs.includes('#define CM_VARIANCE_MIN 0.24'));
  assert.ok(defs.includes('#define CM_VARIANCE_GAIN 1.95'));
  assert.ok(defs.includes('#define CM_VARIANCE_GREEN 204.0'));
  assert.ok(defs.includes('#define CM_VARIANCE_FADE 0.18'));
  assert.ok(glsl.includes('float peakKeep = clamp((a - 0.62) / 0.38, 0.0, 1.0);'));
  assert.ok(GLSL_PRESENT_FRAG.includes('float peakKeep = clamp((a - 0.62) / 0.38, 0.0, 1.0);'));

  // Mid-variance plateau (~0.45..0.55) does NOT flat-clip to G=226: retains smooth gradation
  const midLo: [number, number, number] = [0, 0, 0];
  const midHi: [number, number, number] = [0, 0, 0];
  const highVar: [number, number, number] = [0, 0, 0];
  colorMap(0.3, 0.68, 0.45, true, midLo, 0, 'vivid');
  colorMap(0.3, 0.68, 0.55, true, midHi, 0, 'vivid');
  colorMap(0.3, 0.68, 0.72, true, highVar, 0, 'vivid');
  assert.ok(
    colorVarianceBlend(0.5, 'vivid') > 0.5 && colorVarianceBlend(0.5, 'vivid') < 0.6,
    `vivid blend at 0.50 should sit smoothly mid-range, got ${colorVarianceBlend(0.5, 'vivid').toFixed(3)}`,
  );
  assert.ok(
    midLo[1] < midHi[1] - 25 && midHi[1] < highVar[1] - 40 && highVar[1] <= 204,
    `Mid-variance green must progress smoothly without clipping at 226 (0.45->${midLo[1].toFixed(1)}, 0.55->${midHi[1].toFixed(1)}, 0.72->${highVar[1].toFixed(1)})`,
  );

  // High-speed aliased peaks (|t| -> 1) temper green blend so rich red-yellow & cyan-blue peaks survive
  const peakToward: [number, number, number] = [0, 0, 0];
  const peakAway: [number, number, number] = [0, 0, 0];
  colorMap(0.68, 0.68, 0.55, true, peakToward, 0, 'vivid');
  colorMap(-0.68, 0.68, 0.55, true, peakAway, 0, 'vivid');
  assert.ok(peakToward[0] > 235 && peakToward[1] > 215, `High-speed toward peak should stay rich gold-yellow, got ${peakToward}`);
  assert.ok(peakAway[2] > 235 && peakAway[1] > 215, `High-speed away peak should stay rich electric cyan-blue, got ${peakAway}`);

  // Confirm all 4 palettes have matching GLSL branches
  for (let i = 0; i < COLOR_PALETTE_IDS.length; i++) {
    const id = COLOR_PALETTE_IDS[i]!;
    const p = COLOR_PALETTES[id];
    assert.ok(glsl.includes(`varGreen = ${Number.isInteger(p.VARIANCE_GREEN) ? `${p.VARIANCE_GREEN}.0` : p.VARIANCE_GREEN};`));
  }
});

test('R29 #5: MR & AR off-axis eddy velocities never exceed Bernoulli centreSpeed/vj, holodiastolic AR wraps continuously across phase 0.999 -> 0.001, and prolapse-pocket PISA stays laminar', () => {
  // 1. MR dense off-axis Bernoulli cap + zero shear-layer mixingWidthMps holes
  {
    const c = loadCaseById('hfref-severe-mr');
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const phase = 0.22;
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const orig = mitralRegurgitantOrigin(flow, hp);
    const dir = mrJetInitialDirection(flow.mrJetDirRad);
    const q = sampleTable(m.tables.mrFlowMlps, phase);
    const vj = Math.max(1e-3, sampleTable(m.tables.mrVelocityMps, phase));
    const rVc = Math.sqrt(Math.min(flow.mrEroCm2, q / vj / 100) / Math.PI);

    let maxOverCentre = -Infinity;
    let maxOverVj = -Infinity;
    let mixHoles = 0;
    for (let along = 0.6; along <= 4.6; along += 0.25) {
      const centreSpeed = vj * freeJetCentreline(along, 2 * rVc) * fadeOut(along, 3.6, 5.6);
      const expandAlong = Math.max(0, along - 0.35);
      const rHalf = 0.84 * (rVc + expandAlong * 0.28 * (1 - 0.055 * Math.min(4, expandAlong)));
      for (const rhoFrac of [0.2, 0.35, 0.5, 0.7, 0.95, 1.2]) {
        const rho = rhoFrac * rHalf;
        for (let k = 0; k < 12; k++) {
          const phi = (k * Math.PI) / 6;
          const s = freshSample();
          sampleRegurgitantJets(
            flow,
            m.tables,
            hp,
            phase,
            orig.x + dir.x * along + rho * Math.cos(phi),
            orig.y + dir.y * along + rho * Math.sin(phi),
            orig.z + dir.z * along,
            s,
            FLOW_MASK_MR_JET,
          );
          const sp = Math.hypot(s.vx, s.vy, s.vz);
          maxOverCentre = Math.max(maxOverCentre, sp - centreSpeed);
          maxOverVj = Math.max(maxOverVj, sp - vj);
          if (along >= 1.5 && sp > 0.3 * centreSpeed && sp < 0.85 * centreSpeed && (s.mixingWidthMps ?? 0) <= 0) {
            mixHoles++;
          }
        }
      }
    }
    assert.ok(
      maxOverCentre <= 1e-6 && maxOverVj <= 1e-6,
      `MR off-axis velocity exceeded Bernoulli peak (overCentre=${maxOverCentre}, overVj=${maxOverVj})`,
    );
    assert.equal(mixHoles, 0, `MR shear layer produced ${mixHoles} mixingWidthMps=0 holes`);
  }

  // 2. AR dense off-axis Bernoulli cap + beat-periodic wrap continuity across phase 0.999 -> 0.001
  {
    const c = loadCaseById('aortic-regurgitation-severe');
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const phase = 0.56;
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const frame = aorticRegurgitantFrame(flow, hp)!;
    const ax = frame.axis;
    const u1 = normalize(cross(ax, v3(0, 1, 0)));
    const u2 = cross(ax, u1);
    const vj = sampleTable(m.tables.arFlowMlps, phase) / (100 * flow.arEroCm2);
    const rVc = Math.sqrt(flow.arEroCm2 / Math.PI);
    const bendX = -ax.x * ax.y, bendY = 1 - ax.y * ax.y, bendZ = -ax.z * ax.y;

    let maxOverCentre = -Infinity;
    let maxOverVj = -Infinity;
    for (let along = 0.6; along <= 5.0; along += 0.25) {
      const uBend = Math.min(1, Math.max(0, (along - 0.35) / 1.85));
      const amlBend = 0.11 * uBend * uBend * (3 - 2 * uBend);
      const shiftY = -amlBend * Math.max(0, along - 0.35);
      const cx = frame.centre.x - ax.x * along + bendX * shiftY;
      const cy = frame.centre.y - ax.y * along + bendY * shiftY;
      const cz = frame.centre.z - ax.z * along + bendZ * shiftY;
      const sCentre = freshSample();
      sampleRegurgitantJets(flow, m.tables, hp, phase, cx, cy, cz, sCentre, FLOW_MASK_AR_JET);
      const centreSpeed = Math.hypot(sCentre.vx, sCentre.vy, sCentre.vz);
      const expandAlong = Math.max(0, along - 0.35);
      const rHalf = 0.84 * (rVc + expandAlong * 0.3 * (1 - 0.05 * Math.min(4, expandAlong)));
      for (const rhoFrac of [0.2, 0.35, 0.5, 0.75, 1.0]) {
        const rho = rhoFrac * rHalf;
        for (let k = 0; k < 12; k++) {
          const phi = (k * Math.PI) / 6;
          const rx = rho * (Math.cos(phi) * u1.x + Math.sin(phi) * u2.x);
          const ry = rho * (Math.cos(phi) * u1.y + Math.sin(phi) * u2.y);
          const rz = rho * (Math.cos(phi) * u1.z + Math.sin(phi) * u2.z);
          const s = freshSample();
          sampleRegurgitantJets(flow, m.tables, hp, phase, cx + rx, cy + ry, cz + rz, s, FLOW_MASK_AR_JET);
          const sp = Math.hypot(s.vx, s.vy, s.vz);
          maxOverCentre = Math.max(maxOverCentre, sp - centreSpeed);
          maxOverVj = Math.max(maxOverVj, sp - vj);
        }
      }
    }
    assert.ok(
      maxOverCentre <= 1e-6 && maxOverVj <= 1e-6,
      `AR off-axis velocity exceeded Bernoulli peak (overCentre=${maxOverCentre}, overVj=${maxOverVj})`,
    );

    // Holodiastolic AR wrap continuity across phase = 0.999 -> 0.001 in active shear layer (along = 2.0 cm)
    const hp0 = computeHeartPose(m.heart, cycleStateAt(m.tables, 0, flow.flowPeaks));
    const f0 = aorticRegurgitantFrame(flow, hp0)!;
    const alongWrap = 2.0;
    const uBendW = Math.min(1, Math.max(0, (alongWrap - 0.35) / 1.85));
    const shiftYW = -0.11 * uBendW * uBendW * (3 - 2 * uBendW) * (alongWrap - 0.35);
    const rhoWrap = 0.28;
    const wx = f0.centre.x - f0.axis.x * alongWrap + bendX * shiftYW + rhoWrap * u1.x;
    const wy = f0.centre.y - f0.axis.y * alongWrap + bendY * shiftYW + rhoWrap * u1.y;
    const wz = f0.centre.z - f0.axis.z * alongWrap + bendZ * shiftYW + rhoWrap * u1.z;
    const sBefore = freshSample();
    const sAfter = freshSample();
    sampleRegurgitantJets(flow, m.tables, hp0, 0.999, wx, wy, wz, sBefore, FLOW_MASK_AR_JET);
    sampleRegurgitantJets(flow, m.tables, hp0, 0.001, wx, wy, wz, sAfter, FLOW_MASK_AR_JET);
    const vBefore = Math.hypot(sBefore.vx, sBefore.vy, sBefore.vz);
    const vAfter = Math.hypot(sAfter.vx, sAfter.vy, sAfter.vz);
    assert.ok(vBefore > 0.3 && vAfter > 0.3, `Expected active holodiastolic AR shear velocity at beat wrap (${vBefore.toFixed(3)}, ${vAfter.toFixed(3)})`);
    assert.ok(
      Math.abs(vBefore - vAfter) < 0.015,
      `Holodiastolic AR eddy must wrap smoothly across phase 0.999 -> 0.001 (${vBefore.toFixed(4)} vs ${vAfter.toFixed(4)} m/s)`,
    );
  }

  // 3. MVP A4C prolapse-pocket PISA stays laminar (no stale turbulent dispersion leaked from losing samples)
  {
    const c = loadCaseById('mvp-primary-mr');
    const m = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, m.heart, m.tables, m.thorax);
    const ctrl = canonicalControl(getViewTarget('a4c'), m.heart, m.thorax);
    const beam = beamFrameFromPose(poseFromControl(m.thorax, ctrl));
    const phase = 0.22;
    const hp = computeHeartPose(m.heart, cycleStateAt(m.tables, phase, flow.flowPeaks));
    const spec = CALIBRATED_SPEC;
    const frame = allocPolarFrame(spec);
    const scene: Scene = {
      heart: m.heart,
      thorax: m.thorax,
      heartPose: hp,
      physics: scenePhysicsFor(c, DEFAULT_ACQUISITION),
    };
    new ProceduralSliceRenderer().render(scene, beam, spec, phase, frame);
    const color: ColorSettings = { ...DEFAULT_COLOR, ...colorBoxForView('a4c', spec.depthCm, spec.sectorRad), persistence: 0 };
    const bnd = computeDopplerBoxBounds(spec, color);
    const nBox = bnd.boxW * bnd.boxH;
    const raw = new Float32Array(nBox * 4);
    const disp = new Float32Array(nBox);
    const vPerp = new Float32Array(nBox);
    sampleColorFlowBox(
      { frame, scene, heart: m.heart, flow, tables: m.tables, beam, spec, phase, color },
      bnd,
      0,
      new Float64Array(bnd.boxH).fill(phase),
      raw,
      undefined,
      { disp, vPerp },
    );
    const hb = new HeartFrameBeam(m.heart, beam, spec);
    const orig = mitralRegurgitantOrigin(flow, hp);
    const dr = spec.depthCm / spec.samples;
    let pocketPisaPx = 0;
    let maxPocketDisp = 0;
    for (let li = bnd.liMin; li <= bnd.liMax; li++) {
      hb.line(li);
      for (let si = bnd.siMin; si <= bnd.siMax; si++) {
        const idx = li * spec.samples + si;
        if (frame.tissue[idx] !== Tissue.Blood || frame.structure[idx] !== Structure.LaCavity) continue;
        const r = (si + 0.5) * dr;
        const hz = hb.oz + hb.dz * r;
        if (hz > orig.z + 0.1) {
          const g = (li - bnd.liMin) * bnd.boxW + (si - bnd.siMin);
          if (raw[g * 4 + 2]! > 0) {
            pocketPisaPx++;
            maxPocketDisp = Math.max(maxPocketDisp, disp[g]!);
          }
        }
      }
    }
    assert.ok(pocketPisaPx >= 20, `Expected visible MVP prolapse-pocket PISA samples, got ${pocketPisaPx}`);
    assert.ok(
      maxPocketDisp <= 0.15,
      `Prolapse-pocket PISA must stay laminar without stale loser turbulence, got maxDisp=${maxPocketDisp.toFixed(3)}`,
    );
  }
});
