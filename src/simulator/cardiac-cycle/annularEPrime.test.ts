import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { heartAnchors, type HeartModel } from '@/simulator/anatomy/heartModel';
import { CardiacClock } from '@/simulator/cardiac-cycle/clock';
import { cycleStateAt, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { buildChainedBeatTables, computePhaseMarks } from '@/simulator/core/beatChaining';
import type { SimInput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { sampleTissueVelocity } from '@/simulator/doppler/flow-primitives/flowField';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { MEASUREMENT_SPECS } from '@/simulator/measurements/protocol';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

/**
 * The annulus recoils at the case's e′ where e′ is read. At 108 bpm the tamponade fuses E and A: the atria contract
 * 49 ms after mitral opening, long before its E wave would end. The early recoil, capped at atrial onset, could not
 * reach e′ in that time: septal 6.3 cm/s for 11 and lateral 8.1 for 14, below the a′ of 9.3, the pattern of impaired
 * relaxation in a case declared normal, and the automatic tissue Doppler read 5.9 and 6.5. Once the early recoil ran
 * past atrial onset to reach e′, the atrial course started where it stood and waited for the volume to catch up: the
 * annulus coasted through the atrial contraction on what was left of e′, and a′ fell to 3-6 cm/s for 7.3 on many
 * free-breathing beats.
 */

/**
 * Window of the automatic e′ measurement (autoMeasureTdiEPrime), as phases of the beat: from mitral opening to the end
 * of the E wave or, when the atria contract before it ends (fused E/A), to their contraction. Past it the annulus
 * carries a′ on what is left of e′.
 */
function ePrimeWindow(tables: BeatTables): [number, number] {
  const marks = computePhaseMarks(tables);
  return [marks.mitralOpen, Math.min(marks.aStart, marks.eEnd)];
}

/**
 * Peak recoil (cm/s, towards the atrium) of the septal and lateral ends of the mitral ring over [from, to] in phase,
 * 2 mm on the ventricular side. The regional wall motion is left out: its term is referred to the walls where the
 * automatic gates read e′ (lvRegionalMotion.test checks the inferior infarction there), and the ring ends lie on that
 * infarct's borders. The velocity is interpolated linearly between the samples of the beat tables, so its peak lies on
 * one of them or at an end of the window: those are the phases read.
 */
function annularRecoilCmps(model: HeartModel, tables: BeatTables, from: number, to: number): [number, number] {
  const heart: HeartModel = { ...model, regionalMeanFrac: 0 };
  const A = heartAnchors(heart);
  const phases = [from, to];
  for (let i = 0; i < tables.n; i++) {
    const p = (i + 0.5) / tables.n;
    if (p > from && p < to) phases.push(p);
  }
  const peaks: [number, number] = [0, 0];
  for (const [site, x] of [A.mvCenter.x - A.mvR, A.mvCenter.x + A.mvR].entries())
    for (const p of phases) {
      const zAnn = heart.physiology.mapseCm * cycleStateAt(tables, p).longitudinal;
      const v = sampleTissueVelocity(heart, tables, p, x, A.mvCenter.y, zAnn + 0.2);
      peaks[site] = Math.max(peaks[site]!, -v.vz * 100);
    }
  return peaks;
}

/**
 * a′ of the septal and lateral ends of the mitral ring (cm/s, towards the atrium), read over the atrial contraction at
 * the samples of the beat tables. In a fused E/A beat that window opens on the falling e′, so a′ is the largest recoil
 * past the trough that follows it: 0 when the recoil only falls, an annulus with no atrial wave of its own.
 */
function atrialRecoilPastTroughCmps(model: HeartModel, tables: BeatTables): [number, number] {
  const heart: HeartModel = { ...model, regionalMeanFrac: 0 };
  const A = heartAnchors(heart);
  const marks = computePhaseMarks(tables);
  const peaks: [number, number] = [0, 0];
  for (const [site, x] of [A.mvCenter.x - A.mvR, A.mvCenter.x + A.mvR].entries()) {
    let previous = Infinity;
    let falling = true;
    for (let i = 0; i < tables.n; i++) {
      const p = (i + 0.5) / tables.n;
      if (p <= marks.aStart || p >= marks.aEnd) continue;
      const zAnn = heart.physiology.mapseCm * cycleStateAt(tables, p).longitudinal;
      const v = -sampleTissueVelocity(heart, tables, p, x, A.mvCenter.y, zAnn + 0.2).vz * 100;
      // past the trough only once the recoil grows: two equal samples on the way down are not a rise
      if (v > previous) falling = false;
      if (!falling) peaks[site] = Math.max(peaks[site]!, v);
      previous = v;
    }
  }
  return peaks;
}

describe('Annular e′ where it is measured', () => {
  it('every built-in case recoils at its declared septal and lateral e′ within the measurement window', () => {
    for (const input of CASE_INPUTS) {
      const { heart, tables } = buildCaseModels(loadCaseById(input.id), REST_PATIENT);
      const ph = heart.physiology;
      const [from, to] = ePrimeWindow(tables);
      const [septal, lateral] = annularRecoilCmps(heart, tables, from, to);
      for (const [site, read, declared] of [
        ['septal', septal, ph.ePrimeSeptalCmps],
        ['lateral', lateral, ph.ePrimeLateralCmps],
      ] as const)
        assert.ok(
          Math.abs(read / declared - 1) < 0.02,
          `${input.id} ${site} e′ ${read.toFixed(2)} cm/s, declared ${declared}`,
        );
      // with E above A the annulus keeps one ratio in both waves (a′ = A·e′/E), so e′ stays the largest diastolic
      // velocity: a′ above it is the pattern of impaired relaxation, which the tamponade showed
      if (ph.ePeakMps > ph.aPeakMps) {
        const [septalDiastole] = annularRecoilCmps(heart, tables, from, 1);
        assert.ok(
          septalDiastole < ph.ePrimeSeptalCmps * 1.02,
          `${input.id}: septal diastolic peak ${septalDiastole.toFixed(2)} cm/s above e′ ${ph.ePrimeSeptalCmps}`,
        );
      }
    }
  });

  it('keeps the tamponade e′ in every beat under free breathing', () => {
    const c = loadCaseById('pericardial-effusion-tamponade');
    const { heart, tables: nominal } = buildCaseModels(c, REST_PATIENT);
    const clock = new CardiacClock(c.rhythm, c.seed);
    let prev = nominal;
    let timeS = 0;
    // two breaths: inspiration lowers the E wave, and the shortest beats leave only 36 ms before atrial contraction
    for (let beat = 0; beat < 16; beat++) {
      const b = clock.current;
      const tables = buildChainedBeatTables(c, b, timeS, true, prev, nominal);
      const [from, to] = ePrimeWindow(tables);
      const [septal, lateral] = annularRecoilCmps(heart, tables, from, to);
      assert.ok(
        Math.abs(septal / c.physiology.ePrimeSeptalCmps - 1) < 0.02,
        `beat ${beat}: septal e′ ${septal.toFixed(2)} cm/s, declared ${c.physiology.ePrimeSeptalCmps}`,
      );
      assert.ok(
        Math.abs(lateral / c.physiology.ePrimeLateralCmps - 1) < 0.02,
        `beat ${beat}: lateral e′ ${lateral.toFixed(2)} cm/s, declared ${c.physiology.ePrimeLateralCmps}`,
      );
      prev = tables;
      clock.advance(b.rrS);
      timeS += b.rrS;
    }
  });

  it('carries the tamponade a′ = A·e′/E past its e′, in the nominal beat and every beat under free breathing', () => {
    const c = loadCaseById('pericardial-effusion-tamponade');
    const { heart, tables: nominal } = buildCaseModels(c, REST_PATIENT);
    const ph = heart.physiology;
    // tissue and blood keep one ratio in both filling waves (decision 162): 7.3 cm/s septal, 9.3 lateral
    const expected = [ph.ePrimeSeptalCmps, ph.ePrimeLateralCmps].map((e) => (ph.aPeakMps * e) / ph.ePeakMps);
    const check = (label: string, tables: BeatTables): void => {
      const reads = atrialRecoilPastTroughCmps(heart, tables);
      for (const [k, site] of ['septal', 'lateral'].entries())
        assert.ok(
          Math.abs(reads[k]! / expected[k]! - 1) < 0.1,
          `${label}: ${site} a′ ${reads[k]!.toFixed(2)} cm/s past the trough, A·e′/E ${expected[k]!.toFixed(2)}`,
        );
      // and stays below e′, the largest diastolic recoil with E above A
      const [septalDiastole] = annularRecoilCmps(heart, tables, computePhaseMarks(tables).mitralOpen, 1);
      assert.ok(
        septalDiastole < ph.ePrimeSeptalCmps * 1.02,
        `${label}: septal diastolic peak ${septalDiastole.toFixed(2)} cm/s above e′ ${ph.ePrimeSeptalCmps}`,
      );
    };
    check('nominal beat', nominal);
    const clock = new CardiacClock(c.rhythm, c.seed);
    let prev = nominal;
    let timeS = 0;
    for (let beat = 0; beat < 16; beat++) {
      const b = clock.current;
      const tables = buildChainedBeatTables(c, b, timeS, true, prev, nominal);
      check(`beat ${beat}`, tables);
      prev = tables;
      clock.advance(b.rrS);
      timeS += b.rrS;
    }
  });

  it('measures the tamponade e′ automatically on apical four-chamber tissue Doppler', () => {
    const c = loadCaseById('pericardial-effusion-tamponade');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const inp: SimInput = {
      ...baseInput(),
      probe: canonicalControl(getViewTarget('a4c'), heart, thorax),
      modality: '2d',
      quality: 'low',
      rendererBackend: 'procedural',
      display: { width: 480, height: 380 },
    };
    const truth = computeGroundTruth(c);
    for (const [target, specId, declared] of [
      ['tdi-septal', 'e-prime-septal', truth.mitral.ePrimeSeptalCmps],
      ['tdi-lateral', 'e-prime-lateral', truth.mitral.ePrimeLateralCmps],
    ] as const) {
      const core = new SimulatorCore(c, inp);
      try {
        for (let i = 0; i < 18; i++) core.step(0.05);
        const aim = core.request({ kind: 'autoDopplerTarget', target });
        assert.ok(aim?.kind === 'autoDopplerTarget' && aim.result.ok, `${target}: no Doppler target`);
        const tdi: SimInput = {
          ...inp,
          modality: 'tdi',
          cursorThetaRad: aim.result.thetaRad,
          gateDepthCm: aim.result.rCm,
          spectral: spectralDefaultsFor('tdi'),
        };
        core.setInput(tdi);
        for (let i = 0; i < 47; i++) core.step(0.05);
        core.setInput({ ...tdi, frozen: true });
        core.step(0.05);
        const res = core.request({ kind: 'autoMeasureStrip', target: 'tdi-e-prime' });
        assert.ok(res?.kind === 'autoMeasureStrip');
        assert.ok(
          res.result.ok && res.result.target === 'tdi-e-prime',
          `${target}: ${res.result.ok ? res.result.target : res.result.message}`,
        );
        const measured = Math.abs(res.result.ePrime.velocityMps) * 100;
        const relErr = Math.abs(measured / declared - 1);
        // the tolerance of the other automatic e′ (autoMeasureStrip.test), and the one a student's reading is scored
        // with: a correct reading of the strip must score as correct
        const scoring = MEASUREMENT_SPECS.find((m) => m.id === specId)!.tolerancePct / 100;
        assert.ok(relErr < 0.3, `${target}: measured ${measured.toFixed(2)} cm/s, declared ${declared}`);
        assert.ok(
          relErr < scoring,
          `${target}: measured ${measured.toFixed(2)} cm/s, declared ${declared}, scored within ${scoring * 100}%`,
        );
      } finally {
        core.dispose();
      }
    }
  });
});
