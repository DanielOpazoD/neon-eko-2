import type { CaseDefinition } from '@/cases/schema';
import { diaphragmAtRvScale } from '@/simulator/anatomy/diaphragm';
import { computeHeartPose, type HeartModel, type HeartPose } from '@/simulator/anatomy/heartModel';
import type { PatientState, ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { cycleStateAt, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { FREE_BREATHING_LUNG_SHIFT_CM, respiratoryDepth } from '@/simulator/cardiac-cycle/respiration';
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
 * diaphragm descends 0.5 cm with the depth of inspiration; otherwise `base`, the patient's static thorax.
 */
export function thoraxAtTime(
  base: ThoraxModel,
  respiration: PatientState['respiration'],
  timeS: number,
): ThoraxModel {
  if (respiration !== 'free-breathing') return base;
  const d = respiratoryDepth(timeS);
  return {
    ...base,
    lungShiftCm: base.lungShiftCm + FREE_BREATHING_LUNG_SHIFT_CM * d,
    diaphragmRiseCm: base.diaphragmRiseCm - 0.5 * d,
  };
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
  activeHeart: HeartModel,
  activeTables: BeatTables,
): Scene {
  const rodero = experimental.roderoHeart(input.anatomy, activeHeart, activeTables, thorax);
  const cole = experimental.coleImage(input.imageFormation);
  const native = rodero?.heart === heart ? rodero : null;
  const movedDiaphragm = diaphragmAtRvScale(native?.diaphragm ?? thorax.diaphragmMap, heartPose.rvScale);
  const baseThorax = movedDiaphragm === thorax.diaphragmMap ? thorax : { ...thorax, diaphragmMap: movedDiaphragm };
  const activeThorax =
    native && baseThorax.laDilationColumnShiftCm > 0
      ? {
          ...baseThorax,
          columnShiftCm: baseThorax.columnShiftCm + baseThorax.laDilationColumnShiftCm,
          laDilationColumnShiftCm: 0,
        }
      : baseThorax;
  return {
    heart: native?.vh.referenceHeart ?? heart,
    heartPose,
    thorax: thoraxAtTime(activeThorax, input.patient.respiration, timeS),
    physics,
    ...(cole ? { imageFormation: cole.COLE_FORMATION, scatterGpu: cole.COLE_GPU } : {}),
    ...(native
      ? {
          heartClassifier: native.vh.classifier({
            apparatus: heartPose,
            motion: { pose: heartPose, endDiastole: native.endDiastole },
          }),
          heartVolumeGpu: native.gpu,
        }
      : {}),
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
      const heartPose = a.poseCache.at(bc, beat.phase);
      return {
        phase: beat.phase,
        beatIndex: beat.beatIndex,
        tablesVersion: bc.tablesVersion,
        tables: bc.tables,
        flow: bc.flow,
        scene: a.sceneAt(bc.heart, heartPose, bc.thorax, timeS),
      };
    },
    scene: a.scene,
    physics: a.physics,
  };
}
