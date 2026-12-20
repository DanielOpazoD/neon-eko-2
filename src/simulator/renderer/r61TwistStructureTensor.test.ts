import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart } from '@/simulator/anatomy/classify';
import {
  LV_TWIST_APEX_RAD,
  LV_TWIST_BASE_RAD,
  LV_TWIST_REF_RADIAL_STRAIN,
} from '@/simulator/anatomy/classify/leftVentricle';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { GLSL_HEART } from './gpu/glslHeart';
import { GLSL_SRI_FRAG } from './gpu/glslImage';
import { glslMirrors } from './gpu/shaderMirrors';
import { applyConsole, createConsoleState } from './postprocess/consolePipeline';
import {
  applySriPolar,
  SRI_ISO_FLOOR,
  SRI_SHARP_COH_BOOST,
  SRI_SHARP_GAIN,
  SRI_TENSOR_EPS,
  sriDefinesGlsl,
} from './postprocess/sriFilter';
import { ProceduralSliceRenderer } from './procedural/sliceRenderer';
import { scenePhysicsFor } from './scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from './types';

function signedAngleDeltaDeg(x: number, y: number, mx: number, my: number): number {
  const a0 = Math.atan2(y, x);
  const a1 = Math.atan2(my, mx);
  let d = a1 - a0;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  // Positive twistRad rotates (mx, my) by -twistRad in atan2 (since mx = ux*c + uy*s, my = -ux*s + uy*c)
  return (-d * 180) / Math.PI;
}

function measureLvTwistAt(caseId: string, phase: number, zCm: number): number {
  const c = loadCaseById(caseId);
  const { heart, tables } = buildCaseModels(c, REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const out = makeSample();
  const deltas: number[] = [];
  for (let k = 0; k < 24; k++) {
    const th = (k / 24) * 2 * Math.PI;
    for (let r = 1.0; r <= 4.4; r += 0.12) {
      const x = r * Math.cos(th);
      const y = r * Math.sin(th);
      if (
        classifyHeart(heart, hp, x, y, zCm, out) &&
        out.tissue === Tissue.Myocardium &&
        out.structure >= Structure.LvWallSeptal &&
        out.structure <= Structure.LvApex
      ) {
        deltas.push(signedAngleDeltaDeg(x, y, out.mx, out.my));
        break;
      }
    }
  }
  assert.ok(deltas.length >= 12, `${caseId} ph=${phase} z=${zCm}: expected >= 12 LV wall samples, got ${deltas.length}`);
  return deltas.reduce((a, b) => a + b, 0) / deltas.length;
}

describe('R61 · LV Systolic Torsional Speckle Twist & 2×2 Structure-Tensor Anisotropic SRI', () => {
  it('applies calibrated Rodero CT systolic twist (HOCM > normal > HFrEF), clamps ED/over-expanded to 0°, keeps akinetic scar pinned, and projects constants to GLSL', () => {
    assert.ok(LV_TWIST_BASE_RAD < -0.1 && LV_TWIST_BASE_RAD > -0.15, `base twist=${LV_TWIST_BASE_RAD}`);
    assert.ok(LV_TWIST_APEX_RAD > 0.2 && LV_TWIST_APEX_RAD < 0.26, `apex twist=${LV_TWIST_APEX_RAD}`);
    assert.equal(LV_TWIST_REF_RADIAL_STRAIN, 0.33);
    assert.match(GLSL_HEART, /const float LV_TWIST_BASE_RAD = -0\.1204;/);
    assert.match(GLSL_HEART, /const float LV_TWIST_APEX_RAD = 0\.2269;/);
    assert.match(GLSL_HEART, /const float LV_TWIST_REF_RADIAL_STRAIN = 0\.33;/);
    assert.match(GLSL_HEART, /clamp\(\(1\.0 - rsWall\) \/ LV_TWIST_REF_RADIAL_STRAIN, 0\.0, 1\.5\)/);

    // 1. At ED (phase 0.0), radialScale ≈ 1 -> zero torsional twist (including PH where radialScale > 1.04)
    for (const cid of ['normal-excellent-window', 'pulmonary-hypertension-rv'] as const) {
      const edBase = measureLvTwistAt(cid, 0.0, 2.0);
      const edApex = measureLvTwistAt(cid, 0.0, 7.2);
      assert.ok(Math.abs(edBase) < 0.5, `${cid} ED base twist should be ~0°, got ${edBase.toFixed(2)}°`);
      assert.ok(Math.abs(edApex) < 0.5, `${cid} ED apex twist should be ~0°, got ${edApex.toFixed(2)}°`);
    }

    // 2. At true ES (phase 0.43, radialScale ≈ 0.667), normal LV matches Rodero CT (-6.9° base → +13.0° apex, no plateau)
    const esBase = measureLvTwistAt('normal-excellent-window', 0.43, 2.0);
    const esMid = measureLvTwistAt('normal-excellent-window', 0.43, 4.5);
    const esApex = measureLvTwistAt('normal-excellent-window', 0.43, 7.2);
    const netNorm = esApex - esBase;
    assert.ok(esBase < -2.0 && esBase > -8.0, `normal ES base twist=${esBase.toFixed(2)}°`);
    assert.ok(esApex > 7.5 && esApex < 14.5, `normal ES apex twist=${esApex.toFixed(2)}°`);
    assert.ok(esApex > esMid && esMid > esBase, `monotonic base→mid→apex: ${esBase.toFixed(2)}°, ${esMid.toFixed(2)}°, ${esApex.toFixed(2)}°`);
    assert.ok(netNorm >= 10.5 && netNorm <= 21.5, `normal net ES torsion should sit near Rodero CT (~15-20°), got ${netNorm.toFixed(2)}°`);

    // 3. Phenotype ordering at ES (phase 0.43): hyperdynamic HOCM > normal > failing HFrEF (no clamp collapse!)
    const netHocm = measureLvTwistAt('hocm-sam', 0.43, 7.2) - measureLvTwistAt('hocm-sam', 0.43, 2.0);
    const netHfref = measureLvTwistAt('hfref-severe-mr', 0.43, 7.2) - measureLvTwistAt('hfref-severe-mr', 0.43, 2.0);
    assert.ok(
      netHocm > netNorm + 1.5 && netNorm > netHfref + 4.0,
      `expected HOCM (${netHocm.toFixed(2)}°) > normal (${netNorm.toFixed(2)}°) > HFrEF (${netHfref.toFixed(2)}°)`,
    );

    // 4. Akinetic scar (inferior-rwma at ES): scar samples (out.scar > 0.9) have near-zero torsional shear
    const rwma = loadCaseById('inferior-rwma');
    const rwmaModels = buildCaseModels(rwma, REST_PATIENT);
    const hpEs = computeHeartPose(rwmaModels.heart, cycleStateAt(rwmaModels.tables, 0.43));
    const out = makeSample();
    const scarTwists: number[] = [];
    const viableTwists: number[] = [];
    for (let k = 0; k < 48; k++) {
      const th = (k / 48) * 2 * Math.PI;
      for (let r = 1.2; r <= 4.2; r += 0.1) {
        const x = r * Math.cos(th);
        const y = r * Math.sin(th);
        if (
          classifyHeart(rwmaModels.heart, hpEs, x, y, 5.5, out) &&
          out.tissue === Tissue.Myocardium &&
          out.structure >= Structure.LvWallSeptal &&
          out.structure <= Structure.LvApex
        ) {
          const deg = Math.abs(signedAngleDeltaDeg(x, y, out.mx, out.my));
          if (out.scar > 0.9) scarTwists.push(deg);
          else if (out.scar < 0.05) viableTwists.push(deg);
          break;
        }
      }
    }
    assert.ok(scarTwists.length >= 4 && viableTwists.length >= 6, `scar=${scarTwists.length}, viable=${viableTwists.length}`);
    const meanScar = scarTwists.reduce((a, b) => a + b, 0) / scarTwists.length;
    const meanViable = viableTwists.reduce((a, b) => a + b, 0) / viableTwists.length;
    assert.ok(meanScar < 1.2 && meanViable > meanScar + 2.0, `scar twist (${meanScar.toFixed(2)}°) vs viable (${meanViable.toFixed(2)}°)`);
  });

  it('4-quadrant 2×2 structure tensor preserves thin 1-px ridges in all 4 orientations, cancels isotropic spikes/checkerboard, handles borders/tiny grids, and matches GLSL 1:1', () => {
    assert.equal(SRI_SHARP_GAIN, 0.26);
    assert.ok(SRI_TENSOR_EPS > 0 && SRI_SHARP_COH_BOOST > 0 && SRI_ISO_FLOOR > 0 && SRI_ISO_FLOOR < 0.15);
    const defs = sriDefinesGlsl();
    assert.match(defs, /#define SRI_TENSOR_EPS /);
    assert.match(defs, /#define SRI_SHARP_COH_BOOST /);
    assert.match(defs, /#define SRI_ISO_FLOOR /);
    assert.match(GLSL_SRI_FRAG, /SRI_TENSOR_EPS/);
    assert.match(GLSL_SRI_FRAG, /SRI_SHARP_COH_BOOST/);
    assert.match(GLSL_SRI_FRAG, /SRI_ISO_FLOOR/);
    assert.match(GLSL_SRI_FRAG, /strength = min\(1\.0, strength\);/);

    // Tiny grids (< 3x3) copy unchanged without OOB/NaN
    for (const [gl, gs] of [
      [1, 1],
      [2, 2],
      [3, 3],
      [4, 4],
    ] as const) {
      const a = new Float32Array(gl * gs).map((_, idx) => ((idx * 37) % 100) / 100);
      const b = new Float32Array(gl * gs);
      applySriPolar(a, b, gl, gs, 0.8);
      for (let i = 0; i < b.length; i++) assert.ok(Number.isFinite(b[i]) && b[i]! >= 0 && b[i]! <= 1);
      if (gl < 3 || gs < 3) for (let i = 0; i < b.length; i++) assert.equal(b[i], a[i]);
    }

    const L = 40;
    const S = 40;
    const src = new Float32Array(L * S);
    const dst = new Float32Array(L * S);

    // 1. Exact identity at strength = 0 and exact DC preservation on uniform patch
    src.fill(0.42);
    applySriPolar(src, dst, L, S, 0);
    for (let i = 0; i < src.length; i++) assert.equal(dst[i], src[i]);
    applySriPolar(src, dst, L, S, 0.65);
    for (let i = 0; i < src.length; i++) assert.ok(Math.abs(dst[i]! - 0.42) < 1e-6);

    // 2. Thin 1-pixel bright ridges in ALL 4 orientations (0°, 90°, +45° diagonal, -45° antidiagonal)
    const mirrorSrc = GLSL_SRI_FRAG.replace('uniform int uSamples;', `#define uSamples ${S}`)
      .replace('uniform int uLines;', `#define uLines ${L}`)
      .replace('float sriAt(', '// src/simulator/renderer/postprocess/sriFilter.ts: applySriPolar\nfloat sriAt(');
    const sriMirror = glslMirrors([mirrorSrc]).find((m) => m.glslName === 'sriAt');
    assert.ok(sriMirror?.bind, sriMirror?.reason);

    for (const mode of ['horizontal', 'vertical', 'diagonal', 'antidiagonal'] as const) {
      src.fill(0.12);
      for (let li = 4; li < L - 4; li++) {
        for (let si = 4; si < S - 4; si++) {
          const onRidge =
            (mode === 'horizontal' && si === 20) ||
            (mode === 'vertical' && li === 20) ||
            (mode === 'diagonal' && li === si) ||
            (mode === 'antidiagonal' && li + si === L - 1);
          if (onRidge) src[li * S + si] = 0.78;
        }
      }
      applySriPolar(src, dst, L, S, 0.35);
      const sriAt = sriMirror.bind({
        uLog: (c) => [src[(c as number[])[1]! * S + (c as number[])[0]!]!, 0, 0, 1],
      });
      let worstGpu = 0;
      let peakSum = 0,
        peakN = 0,
        adjSum = 0,
        adjN = 0;
      for (let li = 0; li < L; li++) {
        for (let si = 0; si < S; si++) {
          const dGpu = Math.abs((sriAt(si, li, 0.35) as number) - dst[li * S + si]!);
          if (dGpu > worstGpu) worstGpu = dGpu;
          if (li >= 8 && li < L - 8 && si >= 8 && si < S - 8) {
            const onRidge =
              (mode === 'horizontal' && si === 20) ||
              (mode === 'vertical' && li === 20) ||
              (mode === 'diagonal' && li === si) ||
              (mode === 'antidiagonal' && li + si === L - 1);
            const nearRidge =
              (mode === 'horizontal' && Math.abs(si - 20) === 1) ||
              (mode === 'vertical' && Math.abs(li - 20) === 1) ||
              (mode === 'diagonal' && Math.abs(li - si) === 1) ||
              (mode === 'antidiagonal' && Math.abs(li + si - (L - 1)) === 1);
            if (onRidge) {
              peakSum += dst[li * S + si]!;
              peakN++;
            } else if (nearRidge) {
              adjSum += dst[li * S + si]!;
              adjN++;
            }
          }
        }
      }
      const peakMean = peakSum / peakN;
      const adjMean = adjSum / adjN;
      assert.ok(
        peakMean >= 0.78 && adjMean <= 0.14,
        `${mode} 1-px ridge: peak=${peakMean.toFixed(3)} >= 0.78, adj=${adjMean.toFixed(3)} <= 0.14`,
      );
      assert.ok(worstGpu < 1e-6, `${mode} CPU↔GLSL mirror worst diff=${worstGpu}`);
    }

    // 3. Isolated isotropic 1-px spike & checkerboard: rad === 0 cancels anisotropic edgeConf & never sharpens speckle
    src.fill(0.2);
    src[20 * S + 20] = 0.8;
    applySriPolar(src, dst, L, S, 0.75);
    assert.ok(dst[20 * S + 20]! < 0.8, `isolated isotropic spike should damp, got ${dst[20 * S + 20]!.toFixed(3)}`);

    for (let li = 0; li < L; li++) for (let si = 0; si < S; si++) src[li * S + si] = (li + si) % 2 === 0 ? 0.6 : 0.3;
    applySriPolar(src, dst, L, S, 0.75);
    const cbCenter = dst[20 * S + 20]!;
    assert.ok(cbCenter < 0.59, `checkerboard isotropic energy should smooth rather than sharpen, got ${cbCenter.toFixed(3)}`);

    // 4. Random isotropic speckle: preserves mean and cuts variance meaningfully
    let seed = 1337;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    for (let i = 0; i < src.length; i++) src[i] = 0.35 + (rand() - 0.5) * 0.24;
    applySriPolar(src, dst, L, S, 0.75);
    let m0 = 0,
      m1 = 0,
      v0 = 0,
      v1 = 0,
      n = 0;
    for (let li = 3; li < L - 3; li++) {
      for (let si = 3; si < S - 3; si++) {
        const idx = li * S + si;
        m0 += src[idx]!;
        m1 += dst[idx]!;
        n++;
      }
    }
    m0 /= n;
    m1 /= n;
    for (let li = 3; li < L - 3; li++) {
      for (let si = 3; si < S - 3; si++) {
        const idx = li * S + si;
        v0 += (src[idx]! - m0) ** 2;
        v1 += (dst[idx]! - m1) ** 2;
      }
    }
    const std0 = Math.sqrt(v0 / n);
    const std1 = Math.sqrt(v1 / n);
    assert.ok(Math.abs(m1 - m0) < 0.01, `mean drift=${Math.abs(m1 - m0).toFixed(4)}`);
    assert.ok(std1 < std0 * 0.78, `isotropic speckle std: ${std0.toFixed(4)} → ${std1.toFixed(4)}`);
  });

  it('delivers crisp mitral leaflet definition and clean LV myocardium-to-blood contrast in HIGH PLAX & PSAX-PM ES', () => {
    const renderer = new ProceduralSliceRenderer();
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);

    for (const [viewId, phase] of [
      ['plax', 0.0],
      ['psax-pm', 0.43],
    ] as const) {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const target = getViewTarget(viewId)!;
      const pose = poseFromControl(thorax, canonicalControl(target, heart, thorax));
      const beam = beamFrameFromPose(pose, 1);
      const settings = { ...DEFAULT_ACQUISITION, persistence: 0 };
      const spec = polarSpecFor(settings, 'high');
      const frame = allocPolarFrame(spec);
      renderer.render({ heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, settings) }, beam, spec, phase, frame);
      const display = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, settings, createConsoleState(c.seed), display);

      let lvCav = 0,
        lvCavN = 0,
        myo = 0,
        myoN = 0,
        mv = 0,
        mvN = 0;
      for (let i = 0; i < display.length; i++) {
        const st = frame.structure[i]!;
        const v = display[i]!;
        if (st === Structure.LvCavity) {
          lvCav += v;
          lvCavN++;
        } else if (st >= Structure.LvWallSeptal && st <= Structure.LvApex) {
          myo += v;
          myoN++;
        } else if (st === Structure.MitralAnterior || st === Structure.MitralPosterior) {
          mv += v;
          mvN++;
        }
      }
      const cavMean = lvCav / lvCavN;
      const myoMean = myo / myoN;
      assert.ok(cavMean < 52 && myoMean - cavMean > 35, `${viewId} ph=${phase}: myo=${myoMean.toFixed(1)}, cav=${cavMean.toFixed(1)}`);
      if (viewId === 'plax') {
        assert.ok(mvN > 15, `expected visible PLAX mitral leaflet samples, got ${mvN}`);
        const mvMean = mv / mvN;
        assert.ok(mvMean > myoMean + 3, `PLAX mitral leaflet (${mvMean.toFixed(1)}) should stand crisply above myocardium (${myoMean.toFixed(1)})`);
      }
    }
  });
});
