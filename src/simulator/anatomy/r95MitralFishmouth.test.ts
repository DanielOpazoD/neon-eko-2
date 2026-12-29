import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import {
  mitralFreeEdge,
  mitralLeafletPoint,
  rheumaticDomingFactor,
  rheumaticOpeningCurve,
} from '@/simulator/anatomy/mitralValve';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

describe('R95 · Rheumatic Severe MS "Fish-Mouth" PSAX Orifice & Monotonic PLAX Hockey-Stick (PR #103)', () => {
  it('keeps rheumaticOpeningCurve exact pass-through on every non-rheumatic case and caps severe MS to an opening-snap plateau with clean systolic closure', () => {
    for (const meta of listCases()) {
      const def = loadCaseById(meta.id);
      const dome = rheumaticDomingFactor(def.anatomy.mitral.maxOpeningDeg);
      if (meta.id === 'mitral-stenosis-severe') {
        assert.ok(dome > 0.85, `severe MS dome=${dome.toFixed(3)} must exceed 0.85`);
      } else {
        assert.equal(dome, 0, `non-rheumatic case ${meta.id} must have dome=0`);
      }
    }
    const ms = loadCaseById('mitral-stenosis-severe');
    const msDome = rheumaticDomingFactor(ms.anatomy.mitral.maxOpeningDeg);

    for (const x of [-0.1, 0, 0.25, 0.58, 0.85, 1, 1.1]) {
      assert.equal(rheumaticOpeningCurve(x, 0), x);
    }
    assert.equal(rheumaticOpeningCurve(0, msDome), 0);
    const earlyMs = rheumaticOpeningCurve(0.578, msDome);
    const peakMs = rheumaticOpeningCurve(0.967, msDome);
    const maxMs = rheumaticOpeningCurve(1, msDome);
    assert.ok(earlyMs >= 0.5 && earlyMs <= 0.62, `early MS opening snap=${earlyMs.toFixed(3)}`);
    assert.ok(peakMs > earlyMs && peakMs <= maxMs && maxMs <= 0.64, `capped MS plateau=${peakMs.toFixed(3)} / cap=${maxMs.toFixed(3)}`);
    assert.ok(peakMs - earlyMs < 0.05, `flat opening-snap plateau: Δ=${(peakMs - earlyMs).toFixed(3)}`);
  });

  it('produces a strictly monotonic PLAX hockey-stick dome, a severe-range elliptical PSAX-MV fish-mouth lumen, and preserves normal PLAX EPSS', () => {
    const msDef = loadCaseById('mitral-stenosis-severe');
    const targetMva = msDef.hemodynamics.mvEffectiveAreaCm2 ?? 1.1;
    const { heart: msH, thorax: msT, tables: msTab } = buildCaseModels(msDef, REST_PATIENT);
    const hp62 = computeHeartPose(msH, cycleStateAt(msTab, 0.62));
    const mv = hp62.valves.mitral;

    // 1. Strictly monotonic anterior leaflet doming in PLAX (q = 0): ZERO S-bend
    const aPts = [0, 1 / 3, 2 / 3, 1].map((al) => {
      const o = [0, 0, 0];
      mitralLeafletPoint(mv, 0, 0, al, o);
      return o;
    });
    const projV = (p: number[]) => (p[0]! - mv.cx) * mv.ux + (p[1]! - mv.cy) * mv.uy;
    const aSegDeg = [0, 1, 2].map(
      (i) => (Math.atan2(-(projV(aPts[i + 1]!) - projV(aPts[i]!)), aPts[i + 1]![2]! - aPts[i]![2]!) * 180) / Math.PI,
    );
    const bend01 = aSegDeg[1]! - aSegDeg[0]!;
    const bend12 = aSegDeg[2]! - aSegDeg[1]!;
    assert.ok(aSegDeg[0]! < -5, `proximal AML must dome anteriorly (< -5°), got ${aSegDeg[0]!.toFixed(1)}°`);
    assert.ok(
      bend01 >= 15 && bend12 >= 15,
      `AML hockey-stick must bend monotonically posteriorly with no S-bend: segs=[${aSegDeg.map((x) => x.toFixed(1)).join(',')}]° (+${bend01.toFixed(1)}°/+${bend12.toFixed(1)}°)`,
    );

    // 2. Peak-diastole 3D tip GOA stays strictly in severe MS range (<= 1.45 cm², down from 2.32 cm²)
    const poly: [number, number][] = [];
    const pt = [0, 0, 0];
    for (let i = 0; i <= 64; i++) {
      mitralFreeEdge(mv, 0, -1 + (2 * i) / 64, pt);
      poly.push([pt[0]!, pt[1]!]);
    }
    for (let i = 64; i >= 0; i--) {
      mitralFreeEdge(mv, 1, -1 + (2 * i) / 64, pt);
      poly.push([pt[0]!, pt[1]!]);
    }
    let twiceArea = 0;
    for (let i = 0; i < poly.length; i++) {
      const [x0, y0] = poly[i]!, [x1, y1] = poly[(i + 1) % poly.length]!;
      twiceArea += x0 * y1 - x1 * y0;
    }
    const goa62 = Math.abs(twiceArea) * 0.5;
    assert.ok(
      goa62 >= targetMva - 0.15 && goa62 <= 1.45,
      `Severe MS peak-diastole tip GOA=${goa62.toFixed(3)} cm² must stay in severe MS range (target ${targetMva} cm², was 2.32 cm²)`,
    );

    // 3. Rendered canonical PSAX-MV blood lumen: severe planimetry area (<= 1.42 cm²) & elliptical PCA aspect (>= 1.65)
    const cls = sceneClassifier({ heart: msH, thorax: msT, heartPose: hp62 });
    const s = makeSample();
    const bm = beamFrameFromPose(
      poseFromControl(msT, canonicalControl(getViewTarget('psax-mv')!, msH, msT)),
      1,
    );
    let cxB = 0, cyB = 0, nM = 0;
    for (let y = 4; y <= 11; y += 0.15) {
      for (let x = -3.5; x <= 3.5; x += 0.15) {
        cls(bm.origin.x + bm.forward.x * y + bm.lateral.x * x, bm.origin.y + bm.forward.y * y + bm.lateral.y * x, bm.origin.z + bm.forward.z * y + bm.lateral.z * x, s);
        if (s.structure === Structure.MitralAnterior || s.structure === Structure.MitralPosterior) {
          cxB += x; cyB += y; nM++;
        }
      }
    }
    cxB /= Math.max(1, nM); cyB /= Math.max(1, nM);
    const lumPts: [number, number][] = [];
    const step = 0.05;
    for (let x = cxB - 2.2; x <= cxB + 2.2; x += step) {
      let antY = Infinity, postY = -Infinity;
      for (let y = cyB - 2.0; y <= cyB + 2.0; y += step) {
        cls(bm.origin.x + bm.forward.x * y + bm.lateral.x * x, bm.origin.y + bm.forward.y * y + bm.lateral.y * x, bm.origin.z + bm.forward.z * y + bm.lateral.z * x, s);
        if (s.structure === Structure.MitralAnterior) antY = Math.min(antY, y);
        if (s.structure === Structure.MitralPosterior) postY = Math.max(postY, y);
      }
      if (postY > antY + 0.06) {
        for (let y = antY; y <= postY; y += step) {
          cls(bm.origin.x + bm.forward.x * y + bm.lateral.x * x, bm.origin.y + bm.forward.y * y + bm.lateral.y * x, bm.origin.z + bm.forward.z * y + bm.lateral.z * x, s);
          if (s.structure === Structure.LvCavity) lumPts.push([x, y]);
        }
      }
    }
    const lumArea = lumPts.length * step * step;
    let mx = 0, my = 0;
    for (const [x, y] of lumPts) { mx += x; my += y; }
    mx /= Math.max(1, lumPts.length); my /= Math.max(1, lumPts.length);
    let cxx = 0, cxy = 0, cyy = 0;
    for (const [x, y] of lumPts) { const dx = x - mx, dy = y - my; cxx += dx * dx; cxy += dx * dy; cyy += dy * dy; }
    const th = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
    const ct = Math.cos(th), st = Math.sin(th);
    let uMin = Infinity, uMax = -Infinity, vMin = Infinity, vMax = -Infinity;
    for (const [x, y] of lumPts) {
      const u = (x - mx) * ct + (y - my) * st;
      const v = -(x - mx) * st + (y - my) * ct;
      uMin = Math.min(uMin, u); uMax = Math.max(uMax, u);
      vMin = Math.min(vMin, v); vMax = Math.max(vMax, v);
    }
    const hpSys = computeHeartPose(msH, cycleStateAt(msTab, 0.20));
    assert.equal(hpSys.valves.mitral.open, 0, 'Severe MS mitral valve must stay fully closed in systole');
    const hp58 = computeHeartPose(msH, cycleStateAt(msTab, 0.58));
    const hp75 = computeHeartPose(msH, cycleStateAt(msTab, 0.75));
    assert.ok(
      Math.abs(hp62.valves.mitral.open - hp58.valves.mitral.open) < 0.04 &&
        Math.abs(hp75.valves.mitral.open - hp62.valves.mitral.open) < 0.04,
      `Severe MS opening plateau must hold steady across diastole (0.58:${hp58.valves.mitral.open.toFixed(3)}, 0.62:${hp62.valves.mitral.open.toFixed(3)}, 0.75:${hp75.valves.mitral.open.toFixed(3)})`,
    );

    const majorCm = Math.max(uMax - uMin, vMax - vMin);
    const minorCm = Math.min(uMax - uMin, vMax - vMin);
    const pcaAspect = majorCm / Math.max(0.05, minorCm);
    const nPts = Math.max(1, lumPts.length);
    const sxx = cxx / nPts, sxy = cxy / nPts, syy = cyy / nPts;
    const tr = sxx + syy;
    const disc = Math.sqrt(Math.max(0, (sxx - syy) * (sxx - syy) + 4 * sxy * sxy));
    const eigAspect = Math.sqrt((tr + disc) / Math.max(1e-6, tr - disc));
    const majorAngleDeg = (Math.abs(Math.atan2(st, ct)) * 180) / Math.PI;
    const horizAngleDeg = Math.min(majorAngleDeg, Math.abs(180 - majorAngleDeg));
    assert.ok(
      lumArea >= targetMva - 0.15 && lumArea <= 1.42,
      `Severe MS PSAX-MV rendered blood lumen=${lumArea.toFixed(2)} cm² must stay in ACC/AHA 2020 severe MS range [0.95, 1.42] (target ${targetMva} cm², was 2.39 cm²)`,
    );
    assert.ok(
      pcaAspect >= 1.65 && eigAspect >= 1.50,
      `Severe MS PSAX-MV blood-lumen aspect must be clearly elliptical fish-mouth (extent=${pcaAspect.toFixed(2)}, eig=${eigAspect.toFixed(2)})`,
    );
    assert.ok(
      horizAngleDeg <= 35,
      `Severe MS fish-mouth major axis must orient horizontally commissure-to-commissure (got ${horizAngleDeg.toFixed(1)}°)`,
    );

    // 4. Normal PLAX EPSS stays strictly physiological (< 8 mm)
    const normDef = loadCaseById('normal-excellent-window');
    const { heart: nH, thorax: nT, tables: nTab } = buildCaseModels(normDef, REST_PATIENT);
    const ePeak = (nTab.timings.mitralOpenS + nTab.timings.eAccelS) / nTab.rrS;
    const nHp = computeHeartPose(nH, cycleStateAt(nTab, ePeak));
    const nCls = sceneClassifier({ heart: nH, thorax: nT, heartPose: nHp });
    const bmPlax = beamFrameFromPose(
      poseFromControl(nT, canonicalControl(getViewTarget('plax')!, nH, nT)),
      1,
    );
    const antPts: [number, number][] = [];
    const sepPts: [number, number][] = [];
    for (let y = 3; y <= 12; y += 0.1) {
      for (let x = -4; x <= 4; x += 0.1) {
        nCls(bmPlax.origin.x + bmPlax.forward.x * y + bmPlax.lateral.x * x, bmPlax.origin.y + bmPlax.forward.y * y + bmPlax.lateral.y * x, bmPlax.origin.z + bmPlax.forward.z * y + bmPlax.lateral.z * x, s);
        if (s.structure === Structure.MitralAnterior) antPts.push([x, y]);
        else if (s.structure === Structure.LvWallSeptal) sepPts.push([x, y]);
      }
    }
    let minD = Infinity;
    for (const [ax, ay] of antPts) {
      for (const [sx, sy] of sepPts) {
        const d = Math.hypot(ax - sx, ay - sy);
        if (d < minD) minD = d;
      }
    }
    assert.ok(minD <= 0.8, `Normal PLAX EPSS=${(minD * 10).toFixed(1)} mm must stay <= 8 mm`);
  });
});
