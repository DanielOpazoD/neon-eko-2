import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { describe, it } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { ExperimentalLoaders } from '@/simulator/core/experimentalLoaders';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { CALCIUM_ATTEN_THRESHOLD } from '@/simulator/renderer/acoustic/acoustics';
import { GLSL_GENERATED } from '@/simulator/renderer/gpu/glslGenerated';
import { GLSL_HEART } from '@/simulator/renderer/gpu/glslHeart';
import { GLSL_HEART_VALVES } from '@/simulator/renderer/gpu/glslHeartValves';
import { GLSL_THORAX } from '@/simulator/renderer/gpu/glslThorax';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { analyzeView } from '@/simulator/view-recognition/viewQuality';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { anchors, anchorsCached, atrialReferenceHeart } from './anchors';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { ivcDistance } from './classify/atriaVessels';
import { heartToTorso } from './heartFrame';
import { computeHeartPose } from './heartPose';
import {
  mitralCalciumPatch,
  mitralFreeEdge,
  mitralHalfThickness,
  mitralLeafletCalcium,
  mitralLeafletPoint,
} from './mitralValve';
import { sceneClassifier } from './sceneClassifier';
import {
  PORTAL_TRIAD_CUFF_CM,
  PORTAL_TRIADS_CM,
  superiorMediastinumDistance,
} from './thoraxModel';
import { makeSample, Structure, Tissue } from './tissue';

function pct(arr: number[], p: number): number {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor((s.length - 1) * p))]!;
}

function distToSegment3(
  p: { x: number; y: number; z: number },
  a: { x: number; y: number; z: number },
  b: { x: number; y: number; z: number },
): number {
  const vx = b.x - a.x;
  const vy = b.y - a.y;
  const vz = b.z - a.z;
  const wx = p.x - a.x;
  const wy = p.y - a.y;
  const wz = p.z - a.z;
  const l2 = vx * vx + vy * vy + vz * vz;
  const t = l2 > 0 ? Math.max(0, Math.min(1, (wx * vx + wy * vy + wz * vz) / l2)) : 0;
  return Math.hypot(wx - vx * t, wy - vy * t, wz - vz * t);
}

describe('R26 G2 3D anatomy visual fixes (#3b, #4, #5, #6)', () => {
  const renderer = new ProceduralSliceRenderer();

  it('#3b: renders intrahepatic portal triads with >= 0.5 cm IVC/HV clearance and thin dark hepatic vein wall', () => {
    // 1. Verify >= 0.5 cm 3D clearance from IVC & HV across all 10 cases x 3 postures x 2 respirations
    let minClearanceCm = Infinity;
    for (const { id } of listCases()) {
      const def = loadCaseById(id);
      for (const pos of ['left-lateral', 'supine', 'subcostal-supine'] as const) {
        for (const respiration of ['expiration', 'inspiration'] as const) {
          const { heart, thorax } = buildCaseModels(def, { ...REST_PATIENT, position: pos, respiration });
          const a = anchors(heart);
          const ivcA = heartToTorso(heart.frame, a.ivcA);
          const ivcB = heartToTorso(heart.frame, a.ivcB);
          const hvA = heartToTorso(heart.frame, a.hvA);
          const hvB = heartToTorso(heart.frame, a.hvB);
          const rIvc = a.ivcR + 0.14;
          const rHv = 0.42 + 0.03;
          for (const tr of PORTAL_TRIADS_CM) {
            const rTriad = tr[6] + PORTAL_TRIAD_CUFF_CM;
            for (let s = 0; s <= 10; s++) {
              const f = s / 10;
              const p = {
                x: tr[0] + (tr[3] - tr[0]) * f,
                y: tr[1] + (tr[4] - tr[1]) * f + thorax.diaphragmRiseCm,
                z: tr[2] + (tr[5] - tr[2]) * f,
              };
              const d = Math.min(
                distToSegment3(p, ivcA, ivcB) - rIvc - rTriad,
                distToSegment3(p, hvA, hvB) - rHv - rTriad,
              );
              if (d < minClearanceCm) minClearanceCm = d;
            }
          }
        }
      }
    }
    assert.ok(
      minClearanceCm >= 0.5,
      `portal triads must keep >= 0.50 cm clearance from IVC/HV everywhere (got ${minClearanceCm.toFixed(3)} cm)`,
    );

    // 2. Verify portal triads + dark thin-walled hepatic vein in normal subcostal-ivc
    const def = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(def, { ...REST_PATIENT, position: 'subcostal-supine' });
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.5));
    const ctrl = canonicalControl(getViewTarget('subcostal-ivc')!, heart, thorax);
    const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
    const settings = { ...DEFAULT_ACQUISITION, depthCm: 18, lineDensity: 'medium' as const };
    const spec = polarSpecFor(settings, 'medium');
    const frame = allocPolarFrame(spec);
    renderer.render({ heart, heartPose: hp, thorax, physics: scenePhysicsFor(def, settings) }, bm, spec, 0.5, frame);
    const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
    applyConsole(frame, settings, createConsoleState(42), u8);

    const hvAll: number[] = [];
    const hvBlood: number[] = [];
    const ivcBlood: number[] = [];
    const ptBlood: number[] = [];
    const ptCuff: number[] = [];
    const liverParenchyma: number[] = [];
    for (let i = 0; i < u8.length; i++) {
      const st = frame.structure[i];
      const ti = frame.tissue[i];
      if (st === Structure.HepaticVein) {
        hvAll.push(u8[i]!);
        if (ti === Tissue.Blood) hvBlood.push(u8[i]!);
      } else if (st === Structure.Ivc && ti === Tissue.Blood) {
        ivcBlood.push(u8[i]!);
      } else if (st === Structure.Liver) {
        if (ti === Tissue.Blood) ptBlood.push(u8[i]!);
        else if (ti === Tissue.Fibrous) ptCuff.push(u8[i]!);
        else if (ti === Tissue.Liver) liverParenchyma.push(u8[i]!);
      }
    }

    assert.ok(ptBlood.length >= 20, `subcostal-ivc must show anechoic portal triad lumens (got ${ptBlood.length})`);
    assert.ok(ptCuff.length >= 20, `subcostal-ivc must show echogenic Glisson cuffs (got ${ptCuff.length})`);
    assert.ok(
      pct(ptCuff, 0.5) >= pct(liverParenchyma, 0.5) + 25,
      `portal triad Glisson cuffs must be brighter than liver parenchyma (${pct(ptCuff, 0.5)} vs ${pct(liverParenchyma, 0.5)})`,
    );
    assert.ok(hvAll.length >= 30, `HepaticVein landmark must remain clearly visible (got ${hvAll.length} samples)`);
    assert.ok(
      pct(hvBlood, 0.5) <= 48 && pct(hvAll, 0.5) <= 52,
      `thin hepatic vein wall must keep HV lumen crisp & dark (blood p50=${pct(hvBlood, 0.5)}, all p50=${pct(hvAll, 0.5)})`,
    );
    assert.ok(
      Math.abs(pct(hvBlood, 0.5) - pct(ivcBlood, 0.5)) <= 10,
      `HV blood p50 (${pct(hvBlood, 0.5)}) should match IVC blood p50 (${pct(ivcBlood, 0.5)}) within 10 grey levels`,
    );

    // 3. M6: portal triads must not degrade mvp-primary-mr subcostal-4c rv-inferior landmark or score
    const mvp = loadCaseById('mvp-primary-mr');
    const { heart: mvpHeart, thorax: mvpThorax, tables: mvpTables } = buildCaseModels(mvp, {
      ...REST_PATIENT,
      position: 'subcostal-supine',
    });
    const mvpHp = computeHeartPose(mvpHeart, cycleStateAt(mvpTables, 0.5));
    const mvpCtrl = canonicalControl(getViewTarget('subcostal-4c')!, mvpHeart, mvpThorax);
    const mvpBm = beamFrameFromPose(poseFromControl(mvpThorax, mvpCtrl), 1);
    const mvpFrame = allocPolarFrame(spec);
    renderer.render(
      { heart: mvpHeart, heartPose: mvpHp, thorax: mvpThorax, physics: scenePhysicsFor(mvp, settings) },
      mvpBm,
      spec,
      0.5,
      mvpFrame,
    );
    const mvpU8 = new Uint8ClampedArray(spec.lines * spec.samples);
    applyConsole(mvpFrame, settings, createConsoleState(42), mvpU8);
    const mvpVq = analyzeView({
      heart: mvpHeart,
      heartPose: mvpHp,
      thorax: mvpThorax,
      control: mvpCtrl,
      beam: mvpBm,
      frame: mvpFrame,
      display: mvpU8,
      settings,
    });
    assert.ok(
      !mvpVq.missingLandmarks.includes('rv-inferior'),
      `mvp-primary-mr subcostal-4c must keep rv-inferior visible (missing: ${mvpVq.missingLandmarks.join(', ')})`,
    );
    // Homogeneous systolic RV contraction keeps the inferior RV lumen open at phase 0.5 (2.5 MHz medium tier: 83;
    // canonical 2.0 MHz / HIGH tier >= 90) while keeping rv-inferior clear of portal triads.
    assert.ok(mvpVq.score >= 82, `mvp-primary-mr subcostal-4c score must stay >= 82 (got ${mvpVq.score.toFixed(1)})`);
  });

  it('#4: produces nodular/commissural rheumatic MS calcification, recovers LvWallInferior behind PML, and curves basal PML organically', () => {
    // 1. Pure calcium patch unit invariants
    let commMax = 0;
    let midMin = 1;
    let asymDiff = 0;
    for (let i = 0; i <= 40; i++) {
      const f = i / 40;
      for (let j = -40; j <= 40; j++) {
        const q = j / 40;
        const aml = mitralLeafletCalcium(0.7, f, 0, 0, q);
        const pml = mitralLeafletCalcium(0.7, f, 1, 0, q);
        asymDiff = Math.max(asymDiff, Math.abs(aml - pml));
        if (Math.abs(q) >= 0.6 && Math.abs(q) <= 0.95) commMax = Math.max(commMax, aml, pml);
        if (Math.abs(q) <= 0.45 && f >= 0.15 && f <= 0.7) midMin = Math.min(midMin, aml, pml);
      }
    }
    assert.ok(commMax >= 0.58 && commMax <= 0.705, `commissural peak must lie in [0.58, 0.70] (got ${commMax.toFixed(3)})`);
    assert.ok(midMin < 0.25, `fibrous mid-body must drop well below CALCIUM_ATTEN_THRESHOLD=0.40 (got ${midMin.toFixed(3)})`);
    assert.ok(asymDiff >= 0.15, `AML vs PML must have distinct calcific plaque phases (max diff ${asymDiff.toFixed(3)})`);
    assert.equal(mitralLeafletCalcium(0, 0.5, 0, 0, 0.8), 0, 'normal mitral calcification=0 stays 0');
    assert.equal(
      mitralLeafletCalcium(0.5, 0.2, 1, 1, 0.8),
      mitralLeafletCalcium(0.5, 0.2, 1, 1, 0.0),
      'degenerative basal MAC (basal=1) stays azimuth-independent',
    );
    assert.ok(
      mitralCalciumPatch(0.85, 0.78, 0) > mitralCalciumPatch(0.35, 0.0, 0) + 0.4,
      'commissural rough zone must exceed mid-body fibrous zone',
    );
    // mitralHalfThickness stays unchanged (MVA/GOA/PHT bit-exact)
    assert.ok(Math.abs(mitralHalfThickness(0.18, 0.5, 1) - (0.18 * 0.52 * 0.5 + 0.032)) < 1e-12);

    // 2. Rendered severe MS PLAX & PSAX-MV heterogeneity + posterior wall recovery + basal PML curvature
    const def = loadCaseById('mitral-stenosis-severe');
    const { heart, thorax, tables } = buildCaseModels(def, REST_PATIENT);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.62));
    const mv = hp.valves.mitral;

    // Tip-polygon GOA at early E opening (ph = 0.57) must stay within <= 3% of 1.084 cm² baseline [1.05, 1.12]
    const hp57 = computeHeartPose(heart, cycleStateAt(tables, 0.57));
    const mv57 = hp57.valves.mitral;
    const poly: [number, number][] = [];
    const edgePt = [0, 0, 0];
    for (let i = 0; i <= 64; i++) {
      mitralFreeEdge(mv57, 0, -1 + (2 * i) / 64, edgePt);
      poly.push([edgePt[0]!, edgePt[1]!]);
    }
    for (let i = 64; i >= 0; i--) {
      mitralFreeEdge(mv57, 1, -1 + (2 * i) / 64, edgePt);
      poly.push([edgePt[0]!, edgePt[1]!]);
    }
    let twiceArea = 0;
    for (let i = 0; i < poly.length; i++) {
      const [x0, y0] = poly[i]!;
      const [x1, y1] = poly[(i + 1) % poly.length]!;
      twiceArea += x0 * y1 - x1 * y0;
    }
    const goaCm2 = Math.abs(twiceArea) * 0.5;
    assert.ok(
      goaCm2 >= 1.05 && goaCm2 <= 1.12,
      `MS tip-polygon GOA at ph=0.57 must stay in [1.05, 1.12] cm² (got ${goaCm2.toFixed(4)} cm²)`,
    );

    // Basal PML curvature at P2 (q = 0) in diastole
    const pts: number[][] = [];
    for (const frac of [0, 1 / 3, 2 / 3, 1]) {
      const out = [0, 0, 0];
      mitralLeafletPoint(mv, 1, 0, frac, out);
      pts.push(out);
    }
    const projU = (p: number[]) => (p[0]! - mv.cx) * mv.ux + (p[1]! - mv.cy) * mv.uy;
    const segDeg = [0, 1, 2].map((i) => {
      const du = projU(pts[i + 1]!) - projU(pts[i]!);
      const dz = pts[i + 1]![2]! - pts[i]![2]!;
      return (Math.atan2(du, dz) * 180) / Math.PI;
    });
    const bend01 = segDeg[1]! - segDeg[0]!;
    const totalBend = segDeg[2]! - segDeg[0]!;
    assert.ok(
      bend01 >= 1.5 && totalBend >= 2.5,
      `rheumatic PML must curve smoothly off posterior annulus without collapsing GOA (bend01=${bend01.toFixed(1)}°, total=${totalBend.toFixed(1)}°)`,
    );

    const classify = sceneClassifier({ heart, heartPose: hp, thorax });
    const q = makeSample();
    for (const vid of ['plax', 'psax-mv'] as const) {
      const ctrl = canonicalControl(getViewTarget(vid)!, heart, thorax);
      const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
      const settings = { ...DEFAULT_ACQUISITION, depthCm: 16, lineDensity: 'medium' as const };
      const spec = polarSpecFor(settings, 'medium');
      const frame = allocPolarFrame(spec);
      renderer.render({ heart, heartPose: hp, thorax, physics: scenePhysicsFor(def, settings) }, bm, spec, 0.62, frame);
      const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
      applyConsole(frame, settings, createConsoleState(42), u8);

      const exs: number[] = [];
      const dr = spec.depthCm / spec.samples;
      const half = spec.sectorRad / 2;
      for (let li = 0; li < spec.lines; li++) {
        const th = -half + (spec.sectorRad * (li + 0.5)) / spec.lines;
        const cf = Math.cos(th);
        const sl = Math.sin(th);
        for (let si = 0; si < spec.samples; si++) {
          const r = (si + 0.5) * dr;
          classify(
            bm.origin.x + r * (bm.forward.x * cf + bm.lateral.x * sl),
            bm.origin.y + r * (bm.forward.y * cf + bm.lateral.y * sl),
            bm.origin.z + r * (bm.forward.z * cf + bm.lateral.z * sl),
            q,
          );
          if (q.structure === Structure.MitralAnterior || q.structure === Structure.MitralPosterior) {
            exs.push(q.extraReflect);
          }
        }
      }
      const mean = exs.reduce((a, b) => a + b, 0) / exs.length;
      const std = Math.sqrt(exs.reduce((a, b) => a + (b - mean) ** 2, 0) / exs.length);
      const belowPct = (100 * exs.filter((x) => x < CALCIUM_ATTEN_THRESHOLD).length) / exs.length;
      assert.ok(exs.length >= 60, `${vid} must sample mitral leaflets (got ${exs.length})`);
      assert.ok(std >= 0.12, `${vid} nodular calcification must have high heterogeneity (std=${std.toFixed(3)})`);
      assert.ok(belowPct >= 50, `${vid} fibrous mid-body must stay below 0.40 threshold (${belowPct.toFixed(1)}%)`);
      assert.ok(Math.max(...exs) >= 0.58, `${vid} calcific nodules/commissures must peak >= 0.58 (got ${Math.max(...exs).toFixed(3)})`);

      if (vid === 'plax') {
        const infBehindPml: number[] = [];
        for (let li = 0; li < spec.lines; li++) {
          let sawPml = false;
          for (let si = 0; si < spec.samples; si++) {
            const idx = li * spec.samples + si;
            if (frame.structure[idx] === Structure.MitralPosterior) sawPml = true;
            if (sawPml && frame.structure[idx] === Structure.LvWallInferior) infBehindPml.push(u8[idx]!);
          }
        }
        // Pre-R26 blanket shadow was p50=28; homogeneous infundibular RV contraction + R29/R30 receiver-noise tuning keep recovery strong (p50~61 medium, ~70 HIGH).
        assert.ok(
          infBehindPml.length >= 30 && pct(infBehindPml, 0.5) >= 60,
          `PLAX LvWallInferior behind PML must recover from blanket shadow (n=${infBehindPml.length}, p50=${pct(infBehindPml, 0.5)})`,
        );
      }
    }
  });

  it('#5: clears closed TricuspidValve shelf from IVC-RA ostium in subcostal-ivc while preserving RA/IVC/HV continuity, pure ivcDistance, and Rodero CT PH score', async () => {
    for (const cid of ['normal-excellent-window', 'pericardial-effusion-tamponade'] as const) {
      const def = loadCaseById(cid);
      const { heart, thorax, tables } = buildCaseModels(def, { ...REST_PATIENT, position: 'subcostal-supine' });
      const a = anchors(heart);
      const aRef = anchorsCached(atrialReferenceHeart(heart));
      assert.deepEqual(
        a.ivcA,
        aRef.ivcA,
        `${cid}: anchors(heart).ivcA must match anchors(atrialReferenceHeart(heart)).ivcA for CT ivcOffset parity`,
      );
      // I2: ivcDistance must select calibrated ref endpoints explicitly via useRef with no global side-channel
      assert.ok(aRef.ivcRefA, `${cid}: atrialReferenceHeart must expose calibrated ivcRefA`);
      const dAnalytic = ivcDistance(aRef, 0, aRef.ivcRefA.x, aRef.ivcRefA.y, aRef.ivcRefA.z, false);
      const dRef = ivcDistance(aRef, 0, aRef.ivcRefA.x, aRef.ivcRefA.y, aRef.ivcRefA.z, true);
      assert.ok(
        dRef < -0.5 && dRef < dAnalytic - 0.1,
        `${cid}: ivcDistance(..., useRef=true) must directly evaluate calibrated ivcRefA (${dRef.toFixed(3)} vs ${dAnalytic.toFixed(3)})`,
      );

      const ctrl = canonicalControl(getViewTarget('subcostal-ivc')!, heart, thorax);
      const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
      const ivcAT = heartToTorso(heart.frame, a.ivcA);
      const raCT = heartToTorso(heart.frame, a.raCenter);

      for (const ph of [0.5, 0.75] as const) {
        const hp = computeHeartPose(heart, cycleStateAt(tables, ph));
        const classify = sceneClassifier({ heart, heartPose: hp, thorax });
        const q = makeSample();
        let tvTotal = 0;
        let tvAtOstium = 0;
        let ivcN = 0;
        let hvN = 0;
        let raN = 0;
        const half = (45 * Math.PI) / 180;
        for (let li = 0; li < 64; li++) {
          const th = -half + (2 * half * (li + 0.5)) / 64;
          const cf = Math.cos(th);
          const sl = Math.sin(th);
          let sawIvc = false;
          for (let si = 0; si < 128; si++) {
            const r = (18 * (si + 0.5)) / 128;
            const px = bm.origin.x + r * (bm.forward.x * cf + bm.lateral.x * sl);
            const py = bm.origin.y + r * (bm.forward.y * cf + bm.lateral.y * sl);
            const pz = bm.origin.z + r * (bm.forward.z * cf + bm.lateral.z * sl);
            classify(px, py, pz, q);
            if (q.structure === Structure.Ivc) {
              ivcN++;
              sawIvc = true;
            } else if (q.structure === Structure.HepaticVein) {
              hvN++;
            } else if (q.structure === Structure.RaCavity) {
              raN++;
            } else if (q.structure === Structure.TricuspidValve) {
              tvTotal++;
              if (sawIvc || distToSegment3({ x: px, y: py, z: pz }, ivcAT, raCT) < 1.5) tvAtOstium++;
            }
          }
        }
        if (ph === 0.5) {
          assert.equal(tvTotal, 0, `${cid} ph=0.50 must have 0 closed TV hits in subcostal-ivc (got ${tvTotal})`);
        }
        assert.equal(tvAtOstium, 0, `${cid} ph=${ph} must have 0 TV hits across IVC-RA ostium (got ${tvAtOstium})`);
        assert.ok(ivcN >= 300 && hvN >= 20 && raN >= 250, `${cid} ph=${ph} must keep IVC/HV/RA continuous (ivc=${ivcN}, hv=${hvN}, ra=${raN})`);

        const settings = { ...DEFAULT_ACQUISITION, depthCm: 18, lineDensity: 'medium' as const };
        const spec = polarSpecFor(settings, 'medium');
        const frame = allocPolarFrame(spec);
        renderer.render({ heart, heartPose: hp, thorax, physics: scenePhysicsFor(def, settings) }, bm, spec, ph, frame);
        const u8 = new Uint8ClampedArray(spec.lines * spec.samples);
        applyConsole(frame, settings, createConsoleState(42), u8);
        const vq = analyzeView({ heart, heartPose: hp, thorax, control: ctrl, beam: bm, frame, display: u8, settings });
        assert.equal(vq.bestViewId, 'subcostal-ivc', `${cid} ph=${ph} must classify as subcostal-ivc`);
        assert.ok(vq.score >= 90, `${cid} ph=${ph} viewQuality score must stay >= 90 (got ${vq.score.toFixed(1)})`);
      }
    }

    // I3: Rodero CT PH subcostal-ivc must solve skin point on the CT ostium + RA plane (score >= 86)
    const phDef = loadCaseById('pulmonary-hypertension-rv');
    const { heart: phHeart, thorax: phThorax, tables: phTables } = buildCaseModels(phDef, {
      ...REST_PATIENT,
      position: 'subcostal-supine',
    });
    const loaders = new ExperimentalLoaders(
      async (path) => Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer,
      () => {},
    );
    await loaders.roderoReady('rodero', phHeart, phTables, phThorax);
    const native = loaders.roderoHeart('rodero', phHeart, phTables, phThorax)!;
    const phHp = computeHeartPose(phHeart, cycleStateAt(phTables, 0.5));
    const heartClassifier = native.vh.classifier({
      apparatus: phHp,
      motion: { pose: phHp, endDiastole: native.endDiastole },
    });
    const phCtrl = canonicalControl(getViewTarget('subcostal-ivc')!, phHeart, phThorax, native.vh);
    const phBm = beamFrameFromPose(poseFromControl(phThorax, phCtrl), 1);
    const settings = { ...DEFAULT_ACQUISITION, depthCm: 18, lineDensity: 'medium' as const };
    const spec = polarSpecFor(settings, 'medium');
    const phFrame = allocPolarFrame(spec);
    renderer.render(
      { heart: phHeart, heartPose: phHp, thorax: phThorax, heartClassifier, physics: scenePhysicsFor(phDef, settings) },
      phBm,
      spec,
      0.5,
      phFrame,
    );
    const phU8 = new Uint8ClampedArray(spec.lines * spec.samples);
    applyConsole(phFrame, settings, createConsoleState(42), phU8);
    const phVq = analyzeView({
      heart: phHeart,
      presetGeometry: native.vh,
      heartPose: phHp,
      thorax: phThorax,
      control: phCtrl,
      beam: phBm,
      frame: phFrame,
      display: phU8,
      settings,
    });
    assert.equal(phVq.bestViewId, 'subcostal-ivc', 'Rodero PH subcostal-ivc must classify as subcostal-ivc');
    assert.ok(phVq.score >= 86, `Rodero PH subcostal-ivc score must stay >= 86 (got ${phVq.score.toFixed(1)})`);
  });

  it('#6: eliminates pleural white bars in suprasternal-arch APW & 2:30 flank and keeps DescAo continuous to 15 cm without affecting y <= 4.2 or TTE views', () => {
    // 1. Geometry check: posterior superior ellipse covers APW & DescAo past z=-14.5 while y <= 4.2 stays unchanged
    assert.ok(superiorMediastinumDistance(1.2, 7.0, -14.8) < 0, 'superior mediastinum must enclose DescAo at z=-14.8');
    assert.ok(superiorMediastinumDistance(1.2, 5.2, -12.5) < 0, 'bridge-to-superior seam at y=5.2 must stay enclosed');
    assert.ok(superiorMediastinumDistance(1.2, 4.2, -6.0) > 0, 'y <= 4.2 outside bridge stays outside superior ellipse');
    assert.ok(superiorMediastinumDistance(3.1, 7.0, -8.6) > 0, 'lateral x bound (x - 1.2) / halfWidth stays untouched');

    // 2. Suprasternal arch scan in both left-lateral and supine positions
    const def = loadCaseById('normal-excellent-window');
    for (const pos of ['left-lateral', 'supine'] as const) {
      const { heart, thorax, tables } = buildCaseModels(def, { ...REST_PATIENT, position: pos });
      const hp = computeHeartPose(heart, cycleStateAt(tables, 0.3));
      const classify = sceneClassifier({ heart, heartPose: hp, thorax });
      const bm = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget('suprasternal-arch')!, heart, thorax)),
        1,
      );
      const q = makeSample();
      let apwLung = 0;
      let flankLung = 0;
      let descAoInnerWallOccluded = 0;
      let maxUnoccludedAoDepth = 0;

      for (let li = 0; li < 90; li++) {
        const deg = -45 + (90 * (li + 0.5)) / 90;
        const th = (deg * Math.PI) / 180;
        const cf = Math.cos(th);
        const sl = Math.sin(th);
        let sawLungBefore15 = false;
        let sawAoAfterLung = false;
        for (let si = 0; si < 180; si++) {
          const r = (18 * (si + 0.5)) / 180;
          classify(
            bm.origin.x + r * (bm.forward.x * cf + bm.lateral.x * sl),
            bm.origin.y + r * (bm.forward.y * cf + bm.lateral.y * sl),
            bm.origin.z + r * (bm.forward.z * cf + bm.lateral.z * sl),
            q,
          );
          const isLung = q.tissue === Tissue.Lung || q.structure === Structure.Lung;
          if (isLung && deg >= -4 && deg <= 4 && r >= 9 && r <= 13) apwLung++;
          if (isLung && deg >= 22 && deg <= 36 && r >= 8.5 && r <= 11) flankLung++;
          if (isLung && r <= 15) sawLungBefore15 = true;
          const isAo = q.structure === Structure.AorticArch || q.structure === Structure.DescendingAorta;
          if (isAo && !sawLungBefore15) maxUnoccludedAoDepth = Math.max(maxUnoccludedAoDepth, r);
          if (deg >= -9.5 && deg <= 15 && sawLungBefore15 && r <= 15 && isAo) {
            sawAoAfterLung = true;
          }
        }
        if (sawAoAfterLung) descAoInnerWallOccluded++;
      }

      assert.equal(apwLung, 0, `suprasternal-arch (${pos}) APW must have 0 lung hits (got ${apwLung})`);
      assert.equal(flankLung, 0, `suprasternal-arch (${pos}) 2:30 flank must have 0 lung hits (got ${flankLung})`);
      assert.equal(
        descAoInnerWallOccluded,
        0,
        `suprasternal-arch (${pos}) DescAo inner-wall corridor must stay unoccluded down to 15 cm (got ${descAoInnerWallOccluded} rays)`,
      );
      assert.ok(
        maxUnoccludedAoDepth >= 15.0,
        `suprasternal-arch (${pos}) DescAo inner wall must remain continuous down to >= 15 cm (got ${maxUnoccludedAoDepth.toFixed(2)} cm)`,
      );
    }

    // 3. TTE views (plax, a4c, a2c, a3c, a5c): 0 pre-lung changes between old and new superiorMediastinumDistance
    const oldSuperiorMediastinum = (x: number, y: number, z: number): number => {
      const u = Math.min(1, Math.max(0, (y - 4.2) / 1.8));
      const halfWidth = 1.8 * u * u * (3 - 2 * u);
      let superior = 1;
      if (halfWidth > 0.05) {
        const sx = (x - 1.2) / halfWidth;
        const sz = (z + 5.8) / 4.8;
        superior = sx * sx + sz * sz - 1;
      }
      const v = Math.min(1, Math.max(0, (y - 2.2) / 1.2));
      const w = Math.min(1, Math.max(0, (y - 5.0) / 0.3));
      const radius = 1.15 * v * v * (3 - 2 * v) * (1 - w * w * (3 - 2 * w));
      let bridge = 1;
      if (radius > 0.05) {
        const bx = 1.7 - 1.2;
        const bz = -14.5 + 8.3;
        const t = Math.min(1, Math.max(0, ((x - 1.2) * bx + (z + 8.3) * bz) / (bx * bx + bz * bz)));
        const dx = (x - 1.2 - t * bx) / radius;
        const dz = (z + 8.3 - t * bz) / radius;
        bridge = dx * dx + dz * dz - 1;
      }
      return Math.min(superior, bridge);
    };
    const { heart, thorax, tables } = buildCaseModels(def, REST_PATIENT);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.3));
    const classify = sceneClassifier({ heart, heartPose: hp, thorax });
    const q = makeSample();
    for (const vid of ['plax', 'a4c', 'a2c', 'a3c', 'a5c'] as const) {
      const bm = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget(vid)!, heart, thorax)), 1);
      let preLungDiffs = 0;
      const half = (40 * Math.PI) / 180;
      for (let li = 0; li < 64; li++) {
        const th = -half + (2 * half * (li + 0.5)) / 64;
        const cf = Math.cos(th);
        const sl = Math.sin(th);
        let hitLung = false;
        for (let si = 0; si < 128; si++) {
          const r = (16 * (si + 0.5)) / 128;
          const px = bm.origin.x + r * (bm.forward.x * cf + bm.lateral.x * sl);
          const py = bm.origin.y + r * (bm.forward.y * cf + bm.lateral.y * sl);
          const pz = bm.origin.z + r * (bm.forward.z * cf + bm.lateral.z * sl);
          classify(px, py, pz, q);
          if (q.tissue === Tissue.Lung) hitLung = true;
          if (!hitLung && (oldSuperiorMediastinum(px, py, pz) <= 0) !== (superiorMediastinumDistance(px, py, pz) <= 0)) {
            preLungDiffs++;
          }
        }
      }
      assert.equal(preLungDiffs, 0, `TTE ${vid} must have 0 pre-lung superior mediastinum changes (got ${preLungDiffs})`);
    }
  });

  it('maintains 1:1 CPU↔WebGL2 GLSL parity across all R26 G2 shaders', () => {
    assert.ok(GLSL_THORAX.includes('PORTAL_TRIAD_CUFF_CM'), 'GLSL_THORAX must mirror portal triad Glisson cuff constant');
    assert.ok(GLSL_HEART.includes('dHv < 0.03') && GLSL_HEART.includes('T_LIVER'), 'GLSL_HEART must mirror thin low-specular HV wall');
    assert.ok(GLSL_HEART_VALVES.includes('out float qOut'), 'GLSL_HEART_VALVES mitralDistance must expose azimuth qOut');
    assert.ok(GLSL_GENERATED.includes('float mitralCalciumPatch('), 'GLSL_GENERATED must mirror mitralCalciumPatch');
    assert.ok(
      GLSL_GENERATED.includes('float mitralLeafletCalcium(float amount, float fraction, float leaflet, float basal, float q)'),
      'GLSL_GENERATED must mirror 5-arg mitralLeafletCalcium',
    );
    assert.ok(
      GLSL_GENERATED.includes('float postZ = 10.0 - 0.6 * smoothstep(6.5, 8.0, y);') &&
        GLSL_GENERATED.includes('float w = min(1.0, max(0.0, (y - 5.4) / 0.4));'),
      'GLSL_GENERATED must mirror extended superiorMediastinumDistance',
    );
  });
});
