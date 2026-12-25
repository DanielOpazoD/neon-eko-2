import type { CaseDefinition } from '@/cases/schema';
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

export function buildCaseModels(caseDef: CaseDefinition, patient: PatientState): CaseModels {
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
  heart.iasBowBiasCm = iasBowBiasFromCase(caseDef.anatomy, caseDef.hemodynamics);
  heart.csRadiusCm = csRadiusFromRap(caseDef.hemodynamics.rapMmHg);
  // the descending aorta pulses as much as the patient's age lets it (decision 272)
  thorax.descAortaAreaStrain = descendingAortaAreaStrain(caseDef.demographics.ageYears);
  heart.descAortaAreaStrain = thorax.descAortaAreaStrain;
  // the aortic cusps open as far as the Doppler's effective orifice needs, so the 2D and the Doppler show one valve
  const root = aorticRootProfile(caseDef.anatomy);
  const thickness = caseDef.anatomy.aorticValve.cuspThicknessCm;
  heart.aorticOpening = aorticOpeningForEoa(root, thickness, caseDef.hemodynamics.avEffectiveAreaCm2);
  const ar = caseDef.hemodynamics.regurgitation.ar;
  if (ar && ar.eroaCm2 > 0) {
    heart.aorticClosureOpening = Math.min(heart.aorticOpening, aorticOpeningForEoa(root, thickness, ar.eroaCm2));
  }
  const tables = buildBeatTables(
    60 / caseDef.rhythm.heartRateBpm,
    caseDef.physiology,
    caseDef.rhythm,
    caseDef.hemodynamics,
    { outflow: caseOutflow(caseDef) },
  );
  heart.referenceBeat = tables;
  const pulmonaryClosure = tables.timings.pulmonaryCloseS / tables.rrS;
  heart.rvReferenceEjection = { state: cycleStateAt(tables, pulmonaryClosure),
    strokeMl: -sampleTable(tables.rvVolumeChangeMl, pulmonaryClosure) };
  heart.raBodyScale = sizedRightAtrialBody(caseDef, heart,
    cycleStateAt(tables, (tables.timings.tricuspidOpenS - 0.004) / tables.rrS));
  heartLandmarks(heart);
  const endDiastole = computeHeartPose(heart, cycleStateAt(tables, 0));
  const endSystole = computeHeartPose(heart, cycleStateAt(tables, tables.timings.ejectionEndS / tables.rrS));
  thorax.diaphragmMap = fitMovingDiaphragm(heart, thorax, endDiastole, endSystole);
  thorax.descAortaTopY = endDiastole.aorta.geometry.descendingTopTorsoY;
  return { caseDef, thorax, heart, tables };
}
