import type { CaseDefinition } from '@/cases/schema';
import { caseWithWindowDifficulty, type WindowDifficulty } from './windowDifficulty';
import { computeHeartPose, createHeartModel, heartLandmarks, type HeartModel } from './heartModel';
import {
  createThoraxModel,
  descendingAortaAreaStrain,
  type PatientState,
  type ThoraxModel,
} from './thoraxModel';
import {
  buildBeatTables,
  cycleStateAt,
  type BeatTables,
} from '@/simulator/cardiac-cycle/cycleModel';
import { fitMovingDiaphragm } from './diaphragm';
import { aorticOpeningForEoa, aorticRootProfile } from './aorticValve';
import { sizedRightAtrialBody } from './raGeometry';
import { iasBowBiasFromCase } from './laGeometry';
import { csRadiusFromRap } from './classify/atriaVessels';
import { caseOutflow } from '@/simulator/cardiac-cycle/outflow';
import { sampleTable } from '@/simulator/cardiac-cycle/cycleState';

/**
 * The models of a case for a patient state: thorax → heart (placed by the thorax, with the IVC collapse the
 * patient's breathing dictates) → beat tables at the case's heart rate, with the heart's landmarks cached → the
 * diaphragm fitted under the right heart (decision 229).
 *
 * This is the only place that chains the three constructors (it lives in `anatomy` so the core, the renderer's
 * clinical comparison, the app and the workers can all import it without a cycle). The 2026-09-16 engineering audit (B2) found the
 * chain copied in the simulator core, the main-thread cache behind the 3D navigator and the presets, the mesh
 * worker and the backend-comparison hook — and the main-thread copy already omitted the IVC collapse, so the
 * navigator cut a different vena cava from the one the beam imaged.
 */
/** The patient every case starts with and the offline tools render: left lateral, in expiration, lying flat. */
export const REST_PATIENT: PatientState = {
  position: 'left-lateral',
  respiration: 'expiration',
  headElevationDeg: 0,
};

export interface CaseModels {
  caseDef: CaseDefinition;
  thorax: ThoraxModel;
  heart: HeartModel;
  tables: BeatTables;
}

/** Shared by the rendered model and the standalone scoring model. Residual aortic opening
 * in diastole also controls the regurgitant jet's impingement on the anterior mitral leaflet. */
export function calibrateAorticOpenings(heart: HeartModel, caseDef: CaseDefinition): void {
  const root = aorticRootProfile(caseDef.anatomy);
  const thickness = caseDef.anatomy.aorticValve.cuspThicknessCm;
  heart.aorticOpening = aorticOpeningForEoa(root, thickness, caseDef.hemodynamics.avEffectiveAreaCm2);
  const ar = caseDef.hemodynamics.regurgitation.ar;
  heart.aorticClosureOpening = ar && ar.eroaCm2 > 0
    ? Math.min(heart.aorticOpening, aorticOpeningForEoa(root, thickness, ar.eroaCm2))
    : 0;
}

export function buildCaseModels(
  source: CaseDefinition,
  patient: PatientState,
  windowDifficulty: WindowDifficulty = 'case',
): CaseModels {
  const caseDef = caseWithWindowDifficulty(source, windowDifficulty);
  const thorax = createThoraxModel(
    caseDef.bodyHabitus,
    caseDef.acousticWindow,
    patient,
    caseDef.anatomy.ivc.collapsePct,
    caseDef.anatomy.pericardium.effusionCm,
    caseDef.anatomy.la.apDiameterCm,
  );
  const heart = createHeartModel(
    caseDef.anatomy,
    caseDef.physiology,
    thorax.heartOffset,
    caseDef.seed,
    thorax.ivcCollapse,
    thorax.columnShiftCm,
    thorax.posturalColumnShiftCm,
    thorax.laDilationColumnShiftCm,
  );
  // In lateral decubitus an enlarged apex displaces the lingula. The
  // notch otherwise occludes the anterolateral wall of a dilated LV.
  // Keep the displacement fixed over the beat and independent of the
  // patient's inspiratory lung shift and the right pleural reflection.
  if (patient.position === 'left-lateral') {
    const eff = caseDef.anatomy.pericardium.effusionCm;
    const notchCap = eff >= 1.5 ? 3.2 : 1.2;
    thorax.apicalNotchCm = Math.min(
      notchCap,
      Math.max(0, 2.4 * (heart.lv.rMax - 3), (eff >= 1.5 ? 1.35 : 0.75) * eff),
    );
  }
  heart.iasBowBiasCm = iasBowBiasFromCase(caseDef.anatomy, caseDef.hemodynamics);
  heart.csRadiusCm = csRadiusFromRap(caseDef.hemodynamics.rapMmHg);
  // the descending aorta pulses as much as the patient's age lets it (decision 272)
  thorax.descAortaAreaStrain = descendingAortaAreaStrain(caseDef.demographics.ageYears);
  heart.descAortaAreaStrain = thorax.descAortaAreaStrain;
  heart.pulsePressureMmHg = Math.max(15, caseDef.hemodynamics.systolicBpMmHg - caseDef.hemodynamics.diastolicBpMmHg);
  calibrateAorticOpenings(heart, caseDef);
  const ar = caseDef.hemodynamics.regurgitation.ar;
  const restBeat = (atrialVolumeReference: boolean) => buildBeatTables(
    60 / caseDef.rhythm.heartRateBpm,
    caseDef.physiology,
    caseDef.rhythm,
    caseDef.hemodynamics,
    { outflow: caseOutflow(caseDef), atrialVolumeReference },
  );
  const tables = restBeat(false);
  heart.referenceBeat = tables;
  // The registered labels use the volume curve of the original valve
  // events. Keep that transform separate from all live hemodynamics.
  if (ar?.eroaCm2 || caseDef.hemodynamics.regurgitation.mr?.timing === 'late-systolic')
    heart.registrationBeat = restBeat(true);
  const pulmonaryClosure = tables.timings.pulmonaryCloseS / tables.rrS;
  heart.rvReferenceEjection = { state: cycleStateAt(tables, pulmonaryClosure),
    strokeMl: sampleTable(tables.rvVolumeChangeMl, tables.timings.tvcS / tables.rrS)
      - sampleTable(tables.rvVolumeChangeMl, pulmonaryClosure) };
  // The RA volume fit was registered against the original tricuspid motion.
  const fit = heart.registrationBeat ?? tables;
  heart.raBodyScale = sizedRightAtrialBody(caseDef, heart,
    cycleStateAt({ ...fit, ...fit.rvRegistration }, (fit.timings.tricuspidOpenS - 0.004) / fit.rrS));
  heartLandmarks(heart);
  // The subcostal contact map is registered at QRS. Fitting it at MVC
  // would open a gap over the liver during the terminal A wave.
  const restingContact = computeHeartPose(heart, cycleStateAt(tables, 0));
  const endSystole = computeHeartPose(heart, cycleStateAt(tables, tables.timings.ejectionEndS / tables.rrS));
  thorax.diaphragmMap = fitMovingDiaphragm(heart, thorax, restingContact, endSystole);
  thorax.descAortaTopY = restingContact.aorta.geometry.descendingTopTorsoY;
  return { caseDef, thorax, heart, tables };
}
