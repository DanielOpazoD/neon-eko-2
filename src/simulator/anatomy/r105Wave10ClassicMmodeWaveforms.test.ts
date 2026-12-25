import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { atrialReferenceHeart } from './anchors';
import { hocmAorticNotch } from './aorticValve';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { computeHeartPose } from './heartPose';
import { arLeafletFlutter, mitralLeafletPoint } from './mitralValve';
import { cycleStateAt, lvedpBBump } from '@/simulator/cardiac-cycle/cycleState';

describe('R105 Wave 10 · Classic Clinical M-Mode Waveforms (AR Flutter, HOCM Ao Notch, HFrEF B-Bump) (PR #116)', () => {
  it('produces high-frequency beat-periodic diastolic AML flutter exclusively in severe AR while keeping systole, non-AR cases, and Rodero CT invariant', () => {
    // Periodic at phase 0/1, zero in systole & non-AR
    assert.equal(arLeafletFlutter(0, 0.8, 0.65, 0.85), 0);
    assert.equal(arLeafletFlutter(1, 0.05, 0.2, 0.85), 0);
    assert.ok(Math.abs(arLeafletFlutter(1, 0.8, 0, 0.857) - arLeafletFlutter(1, 0.8, 1, 0.857)) < 1e-12);

    const ar = loadCaseById('aortic-regurgitation-severe');
    const { heart, tables } = buildCaseModels(ar, REST_PATIENT);
    const refHeart = atrialReferenceHeart(heart);

    // Track AML mid-belly vertical position across diastole (phases 0.55..0.85) -> oscillating high-frequency ripple
    const ys: number[] = [];
    const ysRef: number[] = [];
    const pt: [number, number, number] = [0, 0, 0];
    const ptRef: [number, number, number] = [0, 0, 0];
    for (let i = 0; i < 64; i++) {
      const ph = 0.55 + (0.3 * i) / 63;
      const st = cycleStateAt(tables, ph);
      if (st.mvOpen < 0.35) continue;
      const hp = computeHeartPose(heart, st);
      const hpRef = computeHeartPose(refHeart, st);
      mitralLeafletPoint(hp.valves.mitral, 0, 0, 0.72, pt);
      mitralLeafletPoint(hpRef.valves.mitral, 0, 0, 0.72, ptRef);
      ys.push(pt[1]);
      ysRef.push(ptRef[1]);
    }
    let signChanges = 0;
    for (let i = 2; i < ys.length; i++) {
      const d1 = ys[i - 1]! - ys[i - 2]!;
      const d2 = ys[i]! - ys[i - 1]!;
      if (d1 * d2 < 0) signChanges++;
    }
    assert.ok(signChanges >= 8, `severe AR diastolic AML must exhibit high-frequency flutter (>=8 reversals, got ${signChanges})`);

    // Rodero CT reference stays completely smooth (<= 2 reversals from normal E/A wave)
    let refChanges = 0;
    for (let i = 2; i < ysRef.length; i++) {
      const d1 = ysRef[i - 1]! - ysRef[i - 2]!;
      const d2 = ysRef[i]! - ysRef[i - 1]!;
      if (d1 * d2 < 0) refChanges++;
    }
    assert.ok(refChanges <= 2, `Rodero CT AR reference must remain free of analytic flutter (got ${refChanges} reversals)`);
  });

  it('produces mid-systolic aortic cusp partial closure (notching) exclusively in obstructive HCM while preserving peak-flow EOA and Rodero CT', () => {
    // Zero for non-SAM and zero at early-systolic peak flow (u <= 0.43)
    assert.equal(hocmAorticNotch(0, 0.6, 0.9), 0);
    assert.equal(hocmAorticNotch(0.7, 0.4, 1.0), 0);
    assert.ok(hocmAorticNotch(0.7, 0.6, 0.9) >= 0.45, 'HOCM mid-systolic notch should exceed 45% depth near u=0.60');

    const hocm = loadCaseById('hocm-sam');
    const { heart, tables } = buildCaseModels(hocm, REST_PATIENT);
    const refHeart = atrialReferenceHeart(heart);
    const tm = tables.timings;
    const et = tm.ejectionEndS - tm.ejectionStartS;
    const openAtU = (h: typeof heart, u: number) => {
      const ph = (tm.ejectionStartS + u * et) / tables.rrS;
      return computeHeartPose(h, cycleStateAt(tables, ph)).valves.aortic.open;
    };
    const early = openAtU(heart, 0.38);
    const mid = openAtU(heart, 0.6);
    const late = openAtU(heart, 0.8);
    const midRef = openAtU(refHeart, 0.6);

    assert.ok(early > 0.9, `early systolic HOCM AV opening should stay wide (${early.toFixed(3)})`);
    assert.ok(mid < early * 0.58, `mid-systolic HOCM AV notch (${mid.toFixed(3)}) must dip sharply below early opening (${early.toFixed(3)})`);
    assert.ok(late > mid + 0.12, `late-systolic HOCM AV cusp (${late.toFixed(3)}) must rebound above mid-systolic notch (${mid.toFixed(3)})`);
    assert.ok(midRef > mid + 0.25, `Rodero CT HOCM reference (${midRef.toFixed(3)}) must remain unnotched vs analytic (${mid.toFixed(3)})`);

    // Zero notch on all 10 non-HOCM clinical cases
    for (const meta of listCases()) {
      if (meta.id === 'hocm-sam') continue;
      const c = loadCaseById(meta.id);
      assert.equal(hocmAorticNotch(c.anatomy.mitral.samSeverity, 0.6, 0.95), 0, `${meta.id} must have zero aortic notch`);
    }
  });

  it('produces a telediastolic mitral B-bump exclusively under severe dilated restrictive elevated-LVEDP physiology (HFrEF)', () => {
    // Only HFrEF triggers B-bump among all 11 clinical cases
    for (const meta of listCases()) {
      const c = loadCaseById(meta.id);
      const { tables } = buildCaseModels(c, REST_PATIENT);
      const bump = lvedpBBump(tables, 0.78);
      if (meta.id === 'hfref-severe-mr') {
        assert.ok(bump >= 0.16 && bump <= 0.22, `HFrEF telediastolic B-bump expected ~0.19, got ${bump.toFixed(3)}`);
        // Zero at C-point closure & ED/ES
        assert.equal(lvedpBBump(tables, 0.95), 0);
        assert.equal(lvedpBBump(tables, 0.6), 0);
        const stEd = cycleStateAt(tables, 0.0);
        const stEs = cycleStateAt(tables, 0.35);
        assert.equal(stEd.mvOpen, 0, 'HFrEF mitral valve stays closed at phase=0 (ED)');
        assert.equal(stEs.mvOpen, 0, 'HFrEF mitral valve stays closed at phase=0.35 (ES)');
      } else {
        assert.equal(bump, 0, `${meta.id} must not exhibit elevated-LVEDP B-bump`);
      }
    }
  });
});
