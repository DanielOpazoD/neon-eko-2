import type { CaseDefinition } from '@/cases/schema';
import { add, dot, scale, sub, v3 } from '@/core/vec3';
import { anchorsCached } from '@/simulator/anatomy/anchors';
import { diaphragmAtRvScale } from '@/simulator/anatomy/diaphragm';
import { computeHeartPose, type HeartModel, type HeartPose } from '@/simulator/anatomy/heartModel';
import type { PatientState, ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { cycleStateAt, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { FREE_BREATHING_LUNG_SHIFT_CM, respiratoryDepth, tidalHeartOrigin } from '@/simulator/cardiac-cycle/respiration';
import type { FlowFieldParams } from '@/simulator/doppler/flow-primitives/flowField';
import type { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import type { Scene, ScenePhysics } from '@/simulator/renderer/types';
import type { BeatHistory } from './beatHistory';
import type { ExperimentalLoaders } from './experimentalLoaders';
import type { SimInput } from './protocol';
import type { StripCtx } from './stripEngine';

export interface CoreBeatContext {
  tables: BeatTables;
  flow: FlowFieldParams;
  tablesVersion: number;
  heart: HeartModel;
  thorax: ThoraxModel;
}

/**
 * The thorax at `timeS`: in free breathing the lung border slides medially by up to 1.15 cm and the
 * diaphragm descends 0.9 cm with the depth of inspiration; otherwise `base`, the patient's static thorax.
 */
export function thoraxAtTime(
  base: ThoraxModel,
  respiration: PatientState['respiration'],
  timeS: number,
): ThoraxModel {
  if (respiration !== 'free-breathing') return base;
  const d = respiratoryDepth(timeS);
  const diaphragmTravelCm = -0.9 * d;
  const heartOffset = tidalHeartOrigin(base.heartOffset, d);
  const dz = heartOffset.z - base.heartOffset.z;
  return {
    ...base,
    heartOffset,
    columnShiftCm: base.columnShiftCm + dz,
    posturalColumnShiftCm: base.posturalColumnShiftCm + dz,
    descAortaTopY: base.descAortaTopY + heartOffset.y - base.heartOffset.y,
    lungShiftCm: base.lungShiftCm + FREE_BREATHING_LUNG_SHIFT_CM * d,
    diaphragmRiseCm: base.diaphragmRiseCm + diaphragmTravelCm,
    diaphragmTravelCm,
  };
}

/** Place a single acquired frame without moving the cached preset or an earlier cine frame.
 * The diaphragm carries the distal cava and its hepatic tributary. Only their residual
 * excursion relative to the translated atrial ostium belongs in heart coordinates. */
export function breathingHeart(
  referenceHeart: HeartModel,
  heartPose: HeartPose,
  base: ThoraxModel,
  breathing: ThoraxModel,
) {
  const shift = sub(breathing.heartOffset, base.heartOffset);
  const f = referenceHeart.frame;
  const heart = {
    ...referenceHeart,
    frame: { ...f, origin: add(f.origin, shift) },
    columnShiftCm: breathing.columnShiftCm,
    posturalColumnShiftCm: breathing.posturalColumnShiftCm,
  };
  if (!referenceHeart.atrialVolumeReference) {
    const a = anchorsCached(referenceHeart);
    const relative = sub(v3(0, breathing.diaphragmTravelCm, 0), shift);
    const excursion = v3(dot(relative, f.ex), dot(relative, f.ey), dot(relative, f.ez));
    const respiratoryAnchors = {
      ...a,
      ivcB: add(a.ivcB, excursion),
      hvA: add(a.hvA, scale(excursion, 2.4 / 5)),
      hvB: add(a.hvB, excursion),
    };
    heartPose = { ...heartPose, respiratoryAnchors };
  }
  return { heart, heartPose, referenceHeart };
}

/**
 * Assemble the scene a beat's heart in `heartPose` is acquired in at `timeS`: shared recipe for 2D,
 * colour, M-mode frames and every spectral column, including breathing thorax and experimental anatomy/image formation.
 */
export function buildCoreScene(
  heart: HeartModel,
  heartPose: HeartPose,
  thorax: ThoraxModel,
  timeS: number,
  input: SimInput,
  physics: ScenePhysics,
  experimental: ExperimentalLoaders,
): Scene {
  const cole = experimental.coleImage(input.imageFormation);
  const movedDiaphragm = diaphragmAtRvScale(thorax.diaphragmMap, heartPose.rvScale);
  const activeThorax =
    movedDiaphragm === thorax.diaphragmMap ? thorax : { ...thorax, diaphragmMap: movedDiaphragm };
  const breathing = thoraxAtTime(activeThorax, input.patient.respiration, timeS);
  return {
    ...(breathing !== activeThorax
      ? breathingHeart(heart, heartPose, activeThorax, breathing)
      : { heart, heartPose }),
    thorax: breathing,
    physics,
    ...(cole ? { imageFormation: cole.COLE_FORMATION, scatterGpu: cole.COLE_GPU } : {}),
  };
}

/** Per-beat 256-bin HeartPose cache shared across spectral strip column synthesis. */
export class HeartPoseBinCache {
  private heart: HeartModel | null = null;
  private tablesVersion = -1;
  private bins: Array<HeartPose | undefined> = new Array(256);

  at(bc: CoreBeatContext, phase: number): HeartPose {
    if (this.heart !== bc.heart || this.tablesVersion !== bc.tablesVersion) {
      this.heart = bc.heart;
      this.tablesVersion = bc.tablesVersion;
      this.bins.fill(undefined);
    }
    const phaseBin = Math.floor((((phase % 1) + 1) % 1) * 256) & 255;
    let pose = this.bins[phaseBin];
    if (!pose) {
      const binPhase = (phaseBin + 0.5) / 256;
      pose = computeHeartPose(bc.heart, cycleStateAt(bc.tables, binPhase, bc.flow.flowPeaks));
      this.bins[phaseBin] = pose;
    }
    return pose;
  }
}

export interface BuildStripCtxArgs {
  input: SimInput;
  caseDef: CaseDefinition;
  heart: HeartModel;
  tables: BeatTables;
  flow: FlowFieldParams;
  timeS: number;
  modelVersion: number;
  tablesVersion: number;
  phaseNow: number;
  rrS: number;
  procedural: ProceduralSliceRenderer;
  beatHistory: BeatHistory<CoreBeatContext>;
  poseCache: HeartPoseBinCache;
  sceneAt: (heart: HeartModel, heartPose: HeartPose, thorax: ThoraxModel, timeS: number) => Scene;
  scene: (phase: number) => Scene;
  physics: () => ScenePhysics;
}

/** Build the per-call StripCtx service view bridging SimulatorCore and StripEngine. */
export function buildStripCtx(a: BuildStripCtxArgs): StripCtx {
  return {
    input: a.input,
    caseDef: a.caseDef,
    heart: a.heart,
    tables: a.tables,
    flow: a.flow,
    timeS: a.timeS,
    modelVersion: a.modelVersion,
    tablesVersion: a.tablesVersion,
    phaseNow: a.phaseNow,
    rrS: a.rrS,
    procedural: a.procedural,
    moment: (timeS) => {
      const beat = a.beatHistory.at(timeS);
      const bc = beat.context;
      let cachedScene: Scene | undefined;
      return {
        phase: beat.phase,
        rrS: beat.rrS,
        beatIndex: beat.beatIndex,
        tablesVersion: bc.tablesVersion,
        tables: bc.tables,
        flow: bc.flow,
        get scene(): Scene {
          if (!cachedScene) {
            // Spectral synthesis can share the 256-bin table. Fast leaflet and annular
            // motion in M-mode needs the true sub-bin phase, even across an R wave.
            const heartPose = a.input.modality === 'm-mode' || a.input.modality === 'cmm'
              ? computeHeartPose(bc.heart, cycleStateAt(bc.tables, beat.phase, bc.flow.flowPeaks), beat.beatIndex)
              : a.poseCache.at(bc, beat.phase);
            cachedScene = a.sceneAt(bc.heart, heartPose, bc.thorax, timeS);
          }
          return cachedScene;
        },
      };
    },
    scene: a.scene,
    physics: a.physics,
  };
}
