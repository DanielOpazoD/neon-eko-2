// Validate the phase-dependent production leaflet/cord geometry for the full case catalog.
import assert from 'node:assert/strict';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { CHORD_SEGMENTS, CHORD_STRIDE } from '@/simulator/anatomy/chordae';
import { classifyHeart } from '@/simulator/anatomy/classify';
import { computeHeartPose } from '@/simulator/anatomy/heartPose';
import { mitralLeafletPoint, mitralAnnulusDistance, mitralHingeZ } from '@/simulator/anatomy/mitralValve';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { skirtTip } from '@/simulator/anatomy/valveSkirt';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';

const phases = 32;
const vector = (a: ArrayLike<number>, off: number) => [a[off]!, a[off + 1]!, a[off + 2]!];
function separation(a: number[], b: number[]) {
  return Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!);
}

const cases = CASE_INPUTS.map(entry => {
  const { heart, tables } = buildCaseModels(loadCaseById(entry.id), REST_PATIENT);
  let labeled = 0, sampled = 0, overlap = 0, maxErrorCm = 0;
  let maxSAM = 0, minPosteriorTipRelativeToRingCm = Infinity;
  let trunkDiameterMm = 0, branchDiameterMm = 0, tubeRadiusMm = 0;
  let shortestSegmentCm = Infinity;
  const sample = makeSample();
  const tip = [0, 0, 0];
  for (let i = 0; i < phases; i++) {
    const state = cycleStateAt(tables, (i + 0.5) / phases);
    const hp = computeHeartPose(heart, state);
    const { chordae, chordaeBounds, mitral: mv, tv } = hp.valves;
    assert.equal(chordae.length, CHORD_SEGMENTS * CHORD_STRIDE);
    for (let fan = 0; fan < 5; fan++) {
      const trunk = fan * 3 * CHORD_STRIDE;
      const papTip = fan === 4 ? vector(hp.rvPap, 3) : vector(hp.paps, fan % 2 === 0 ? 3 : 11);
      maxErrorCm = Math.max(maxErrorCm, separation(vector(chordae, trunk), papTip));
      for (let branch = 0; branch < 2; branch++) {
        const off = trunk + (branch + 1) * CHORD_STRIDE;
        maxErrorCm = Math.max(maxErrorCm, separation(vector(chordae, off), vector(chordae, trunk + 3)));
        if (fan === 4) skirtTip(tv, tv.zones[0]!, branch === 0 ? -0.5 : 0.4, tip);
        else {
          const leaflet = fan < 2 ? 0 : 1;
          const q = (fan % 2 === 0 ? -1 : 1) * (leaflet === 0 ? [0.20, 0.50] : [0.48, 0.76])[branch]!;
          mitralLeafletPoint(mv, leaflet, q, leaflet === 0 && branch === 1 ? 0.79 : 1, tip);
        }
        maxErrorCm = Math.max(maxErrorCm, separation(vector(chordae, off + 3), tip));
      }
    }
    // Test the finite thickness geometry *after* all higher-priority structures have been classified.
    for (let off = 0; off < chordae.length; off += CHORD_STRIDE) {
      const a = vector(chordae, off), b = vector(chordae, off + 3);
      shortestSegmentCm = Math.min(shortestSegmentCm, separation(a, b));
      for (const f of [0.25, 0.50, 0.75]) {
        const p = a.map((x,k) => x + (b[k]! - x) * f);
        for (let k = 0; k < 3; k++) {
          assert(p[k]! >= chordaeBounds[k]! && p[k]! <= chordaeBounds[k + 3]!);
        }
        assert(classifyHeart(heart, hp, p[0]! + hp.swingX, p[1]!, p[2]!, sample));
        if (sample.structure === Structure.Chordae) labeled++;
        else if ([Structure.MitralAnterior, Structure.MitralPosterior, Structure.TricuspidValve,
          Structure.MitralAnnulus, Structure.TricuspidAnnulus].includes(sample.structure)) overlap++;
        sampled++;
      }
    }
    trunkDiameterMm = 20 * chordae[6]!;
    branchDiameterMm = 20 * chordae[CHORD_STRIDE + 6]!;
    maxSAM = Math.max(maxSAM, mv.samBlend);
    if (state.avOpen > 0.1) {
      mitralLeafletPoint(mv, 1, 0, 1, tip);
      minPosteriorTipRelativeToRingCm = Math.min(minPosteriorTipRelativeToRingCm,
        tip[2]! - mitralHingeZ(tip[0]!, tip[1]!, mv));
    }
    const x = mv.cx - mv.R * mv.ux, y = mv.cy - mv.R * mv.uy;
    tubeRadiusMm = -10 * mitralAnnulusDistance(x, y, mitralHingeZ(x,y,mv), mv, 0.11);
  }
  assert.equal(maxErrorCm, 0, 'Detached papillary, fork or leaflet insertion: ' + entry.id);
  assert.equal(labeled + overlap, sampled, 'Missing cord in the blood pool: ' + entry.id);
  assert(labeled > 0 && shortestSegmentCm > 0.01, 'Degenerate cord: ' + entry.id);
  assert(Number.isFinite(minPosteriorTipRelativeToRingCm));
  return { id: entry.id, maxAttachmentErrorCm: maxErrorCm, classifiedChordSamples: labeled, leafletOrAnnulusOverlap: overlap, totalChordSamples: sampled,
    shortestSegmentCm, mitralTrunkDiameterMm: trunkDiameterMm, firstMarginalBranchDiameterMm: branchDiameterMm,
    posteriorMitralRingTubeRadiusMm: tubeRadiusMm, minimumCentralPosteriorTipRelativeToLocalHingeCm: minPosteriorTipRelativeToRingCm,
    maxSamBlend: maxSAM };
});
const find = (id: string) => cases.find(c => c.id === id)!;
assert(find('mitral-stenosis-severe').mitralTrunkDiameterMm > find('normal-excellent-window').mitralTrunkDiameterMm);
assert(find('mvp-primary-mr').minimumCentralPosteriorTipRelativeToLocalHingeCm < 0);
assert(find('hocm-sam').maxSamBlend > 0 && find('normal-excellent-window').maxSamBlend === 0);
console.log(JSON.stringify({ phaseSamples: phases, samplesPerSegment: 3, units: 'centimetres unless suffixed Mm',
  positiveZ: 'toward LV apex', groups: 'Four mitral and one tricuspid bifurcating fan (fifteen segments).',
  sampling: 'Within each segment at 25%, 50% and 75% of its centreline, after the priority classifier.', cases }, null, 2));
