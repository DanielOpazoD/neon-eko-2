import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose, torsoToHeart } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  COLOR_BLEND,
  COLOR_DARK_CHROMA_BOOST,
  COLOR_MAP,
  COLOR_TISSUE_PRIO_HI,
  COLOR_TISSUE_PRIO_LO,
  colorMap,
} from '@/simulator/renderer/postprocess/colorMap';
import { GLSL_DOPPLER_AUTOCORR_FRAG, dopplerDefinesGlsl } from '@/simulator/renderer/gpu/glslDoppler';
import { TURB_DECOUPLE_FLOOR_RAD } from './kasaiEstimator';
import {
  ST_SPATIAL_LAMINAR_MIX,
  ST_SPATIAL_TURB_MIX,
} from './spatiotemporalFilter';
import { buildFlowParams, sampleFlow, type FlowSample } from '../flow-primitives/flowField';
import { mrJetInitialDirection } from '../flow-primitives/regurgitantJets';
import { pulmonaryVelocityProfile } from '../flow-primitives/pulmonaryFlow';
import { aorticVelocityProfile } from '../flow-primitives/aorticNetwork';

describe('R110 Wave 15 · Color Doppler Commercial LUT, High-Freq Mosaic & Hemodynamic Fidelity', () => {
  it('15A: Vivid E95 Vel-Var LUT drains neon yellow-cyan glare, keeps dark zero-crossing valleys, and tightens TWP/blending', () => {
    assert.equal(COLOR_MAP.VARIANCE_FADE, 0.56);
    assert.equal(COLOR_MAP.VARIANCE_GREEN, 188);
    assert.equal(COLOR_BLEND, 0.66);
    assert.equal(COLOR_DARK_CHROMA_BOOST, 0.08);
    assert.equal(COLOR_TISSUE_PRIO_LO, 76);
    assert.equal(COLOR_TISSUE_PRIO_HI, 146);

    // Mid-velocity turbulent variance shifts toward rich clinical emerald (R/B drained well below 175)
    const midTurb: [number, number, number] = [0, 0, 0];
    colorMap(0.32, 0.68, 0.65, true, midTurb, 0, 'vivid');
    assert.ok(midTurb[1] >= 145 && midTurb[1] <= 190, `expected clinical emerald green, got ${midTurb}`);
    assert.ok(midTurb[0] <= 165, `red channel should drain out of neon yellow at mid-velocity turbulence, got ${midTurb}`);

    // Near-zero velocity turbulent crossing stays dark (zeroTaper micro-valley) rather than flat lime bar
    const zeroCross: [number, number, number] = [0, 0, 0];
    colorMap(0.02, 0.68, 0.75, true, zeroCross, 0, 'vivid');
    assert.ok(zeroCross[1] < 45, `near-zero turbulent crossing should stay dark micro-valley, got ${zeroCross}`);

    // High-speed aliased peaks preserve strong red/blue dominance (peakKeep tempering)
    const fastPos: [number, number, number] = [0, 0, 0];
    colorMap(0.66, 0.68, 0.65, true, fastPos, 0, 'vivid');
    assert.ok(fastPos[0] >= 190, `high-speed aliased peak must retain luminous red-gold, got ${fastPos}`);
  });

  it('15B: decouples excess broadband turbulent phase jitter from 2x2 blobs (1:1 CPU↔GPU) while keeping laminar/PISA exact', () => {
    assert.equal(ST_SPATIAL_TURB_MIX, 0.03);
    assert.equal(ST_SPATIAL_LAMINAR_MIX, 0.74);
    assert.equal(TURB_DECOUPLE_FLOOR_RAD, 0.85);
    assert.ok(dopplerDefinesGlsl().includes('#define TURB_DECOUPLE_FLOOR_RAD 0.85'));
    assert.match(GLSL_DOPPLER_AUTOCORR_FRAG, /jp0 \+= hashGaussianPair\(li, si, baseStream \+ 10u, uSeed\) \* turbIndep;/);
    assert.match(GLSL_DOPPLER_AUTOCORR_FRAG, /jp3 \+= hashGaussianPair\(li, si, baseStream \+ 16u, uSeed\) \* turbIndep;/);
  });

  it('15C: aligns P2 prolapse MR jet with canonical PLAX plane, shapes blunted-parabolic PA flow, and extends AS/MS plumes', () => {
    // P2 prolapse anteromedial jet aligns closely with PLAX plane (|dot(dir, plaxNormal)| < 0.05) while staying anteromedial
    const mvp = loadCaseById('mvp-primary-mr');
    const m = buildCaseModels(mvp, REST_PATIENT);
    const flow = buildFlowParams(mvp, m.heart, m.tables, m.thorax);
    const dir = mrJetInitialDirection(flow.mrJetDirRad);
    const ctrl = canonicalControl(getViewTarget('plax')!, m.heart, m.thorax);
    const bm = beamFrameFromPose(poseFromControl(m.thorax, ctrl));
    const p0 = torsoToHeart(m.heart.frame, bm.origin);
    const p1 = torsoToHeart(m.heart.frame, {
      x: bm.origin.x + bm.normal.x,
      y: bm.origin.y + bm.normal.y,
      z: bm.origin.z + bm.normal.z,
    });
    const en = { x: p1.x - p0.x, y: p1.y - p0.y, z: p1.z - p0.z };
    const outOfPlaxPerCm = Math.abs(dir.x * en.x + dir.y * en.y + dir.z * en.z);
    assert.ok(outOfPlaxPerCm < 0.05, `P2 prolapse MR jet drifts too far out of PLAX plane: ${outOfPlaxPerCm.toFixed(3)}`);
    assert.ok(dir.x < -0.3 && dir.y > 0.4 && dir.z < -0.75);

    // Blunted-parabolic PA profile retains exact 4/3 centerline peak, NaN/negative safety, and softer outer lumen
    assert.ok(Math.abs(pulmonaryVelocityProfile(0) - 4 / 3) < 1e-12);
    assert.equal(pulmonaryVelocityProfile(1), 0);
    assert.equal(pulmonaryVelocityProfile(Number.NaN), 0);
    assert.ok(Math.abs(pulmonaryVelocityProfile(-0.1) - 4 / 3) < 1e-12);
    assert.ok(
      pulmonaryVelocityProfile(0.7) < aorticVelocityProfile(0.7) - 0.3,
      `PA profile at r=0.7 (${pulmonaryVelocityProfile(0.7).toFixed(2)}) must roll off well below flat aortic plug (${aorticVelocityProfile(0.7).toFixed(2)})`,
    );

    // Severe MS diastolic inflow carries developing turbulent mixingWidthMps off-axis past leaflet tips
    const ms = loadCaseById('mitral-stenosis-severe');
    const msM = buildCaseModels(ms, REST_PATIENT);
    const msFlow = buildFlowParams(ms, msM.heart, msM.tables, msM.thorax);
    const msHp = computeHeartPose(msM.heart, cycleStateAt(msM.tables, 0.62, msFlow.flowPeaks));
    const fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, mixingWidthMps: 0, present: 0 };
    sampleFlow(
      msFlow,
      msM.tables,
      msHp,
      0.62,
      msFlow.mvCenter.x + msHp.swingX + 0.35,
      msFlow.mvCenter.y + 0.35,
      msHp.zAnn + 1.6,
      fs,
      Structure.LvCavity,
    );
    assert.ok((fs.mixingWidthMps ?? 0) > 0.15, `expected MS post-tip mixingWidthMps > 0.15, got ${fs.mixingWidthMps}`);
  });
});
