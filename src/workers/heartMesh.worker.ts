import { v3 } from '@/core/vec3';
import { isVolumeAnatomy, type AnatomyChoice } from '@/simulator/core/protocol';
import type { LabelVolume, VolumeHeart } from '@/simulator/anatomy/volumeHeart';
import type { CaseDefinition } from '@/cases/schema';
import { buildHeartFrame, computeHeartPose, type HeartModel, type HeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { buildHeartMeshes, type MeshGroup } from '@/simulator/anatomy/heartMesh';
import {
  heartGhostPrimitives,
  heartLandmarks,
  type GhostPrimitive,
} from '@/simulator/anatomy/heartModel';
import { heartToTorso } from '@/simulator/anatomy/heartFrame';
import type { HeartFrame } from '@/simulator/anatomy/heartFrame';
import { createThoraxModel, type PatientState, type ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { canonicalControl, VIEW_TARGETS, type WindowId } from '@/simulator/windows/viewTargets';
import { navigatorRibClearanceCm } from '@/ui/navigator/thoraxClearance';

/**
 * Builds the navigator's heart surfaces off the UI thread (decision 57). Extraction samples the implicit
 * model a few hundred thousand times, which freezes the interface for seconds if done inline.
 *
 * One mesh per cardiac phase, emitted as each one is ready (decision 68): the navigator shows the first
 * phase immediately and starts beating once enough of them have arrived, instead of waiting for the whole
 * set. A 3D heart standing still next to a beating image is the first thing that gives the model away.
 */
export interface MeshRequest {
  kind?: 'build';
  anatomy?: AnatomyChoice;
  caseDef: CaseDefinition;
  patient: PatientState;
  stepCm: number;
  /** Cycle phases to extract, in [0,1). The first one is rendered as soon as it arrives. */
  phases: number[];
}
/** Lightweight posture/respiration update for the active case: reuses cached rib clearance and heart meshes. */
export interface UpdatePatientRequest {
  kind: 'updatePatient';
  anatomy?: AnatomyChoice;
  caseDef: CaseDefinition;
  patient: PatientState;
}
export type HeartMeshWorkerRequest = MeshRequest | UpdatePatientRequest;
/** The worker could not build the surfaces: the navigator keeps its ghost and says why. */
export interface MeshError {
  caseId: string;
  error: string;
}

/**
 * What the navigator needs of the models, as plain data, sent before the meshes (audit B7): the thorax the
 * skin, ribs and probe pose are built from, the heart frame the meshes are placed with, the LV length of the
 * long-axis hint and the schematic ghost shown until the surfaces arrive. The main thread never builds the
 * models itself, so the anatomy engine stays out of the entry chunk.
 */
export interface NavigatorModel {
  kind: 'model';
  caseId: string;
  thorax: ThoraxModel;
  frame: HeartFrame;
  lvLengthCm: number;
  ghost: GhostPrimitive[];
  /** Where each canonical view is acquired on this patient's skin (decision 132). */
  windows: WindowMark[];
  /** Named points of the anatomy (torso cm) the cut view labels when the plane passes near them (decision 137). */
  landmarks: { id: string; label: string; p: { x: number; y: number; z: number } }[];
  /**
   * Anterior clearance lift (cm, >= 0) so the 3D rib cage never clips the beating heart. Clears both the current state
   * and the rest posture for analytic and Rodero anatomies alike, so the drawn chest wall stays put across posture changes.
   */
  ribClearanceCm: number;
}

/** Short names for the cut face; the landmark's own label otherwise. */
const SHORT_LABELS: Record<string, string> = {
  'lv-mid': 'VI',
  'lv-apex': 'ápex',
  'lv-apical-cavity': 'VI ap',
  rv: 'VD',
  'rv-anterior': 'VD ant',
  'rv-inferior': 'VD inf',
  la: 'AI',
  ra: 'AD',
  mv: 'VM',
  av: 'VAo',
  tv: 'VT',
  lvot: 'TSVI',
  rvot: 'TSVD',
  'aortic-root': 'Ao',
  pa: 'AP',
  'pa-bifurcation': 'AP bif',
  ivc: 'VCI',
  svc: 'VCS',
  'desc-aorta': 'Ao desc',
  ias: 'TIA',
  'pap-al': 'pap AL',
  'pap-pm': 'pap PM',
  'hepatic-vein': 'v. hep.',
};

/** Skin position (torso cm) of one canonical view's acoustic window, solved for the case anatomy. */
export interface WindowMark {
  viewId: string;
  name: string;
  window: WindowId;
  u: number;
  v: number;
}

export interface MeshReply {
  caseId: string;
  /** Index into the requested phases, and how many were asked for. */
  index: number;
  total: number;
  phase: number;
  groups: MeshGroup[];
  ms: number;
}

interface CachedCase {
  caseId: string;
  anatomy: AnatomyChoice | undefined;
  heart: HeartModel;
  tables: BeatTables;
  ct: VolumeHeart | undefined;
  ribClearanceCm: number;
  modelsByPatient: Map<string, NavigatorModel>;
}

function patientCacheKey(p: PatientState): string {
  return `${p.position}|${p.respiration}|${p.headElevationDeg}`;
}

function buildNavigatorModel(
  caseId: string,
  heart: HeartModel,
  thorax: ThoraxModel,
  ribClearanceCm: number,
  ct: VolumeHeart | undefined,
): NavigatorModel {
  return {
    kind: 'model',
    caseId,
    thorax,
    frame: heart.frame,
    lvLengthCm: heart.lv.lengthCm,
    ghost: heartGhostPrimitives(heart),
    windows: VIEW_TARGETS.map((view) => {
      const c = canonicalControl(view, heart, thorax);
      return { viewId: view.id, name: view.name, window: view.window, u: c.u, v: c.v };
    }),
    landmarks: heartLandmarks(heart)
      .filter((l) => !l.id.startsWith('wall-') && !l.id.startsWith('ivs-'))
      .map((l) => ({
        id: l.id,
        label: SHORT_LABELS[l.id] ?? l.label,
        p: heartToTorso(
          heart.frame,
          ct && l.id === 'la'
            ? v3(...ct.leftAtrialCentre)
            : ct && l.id === 'ra'
              ? v3(...ct.rightAtrialCentre)
              : l.p,
        ),
      })),
    ribClearanceCm,
  };
}

function buildRepositionedModel(
  cached: CachedCase,
  caseDef: CaseDefinition,
  patient: PatientState,
): NavigatorModel {
  const key = patientCacheKey(patient);
  const existing = cached.modelsByPatient.get(key);
  if (existing) return existing;
  const rawThorax = createThoraxModel(
    caseDef.bodyHabitus,
    caseDef.acousticWindow,
    patient,
    caseDef.anatomy.ivc.collapsePct,
    caseDef.anatomy.pericardium.effusionCm,
    caseDef.anatomy.la.apDiameterCm,
  );
  const thorax =
    cached.ct && rawThorax.laDilationColumnShiftCm > 0
      ? {
          ...rawThorax,
          columnShiftCm: rawThorax.columnShiftCm + rawThorax.laDilationColumnShiftCm,
          laDilationColumnShiftCm: 0,
        }
      : rawThorax;
  thorax.descAortaAreaStrain = cached.heart.descAortaAreaStrain;
  const { _anchors: _dropAnchors, ...baseHeart } = cached.heart as HeartModel & { _anchors?: unknown };
  const heart: HeartModel = {
    ...baseHeart,
    frame: buildHeartFrame(cached.heart.anatomy, thorax.heartOffset),
    ivcCollapse: Math.min(0.95, Math.max(0, thorax.ivcCollapse)),
    columnShiftCm: thorax.columnShiftCm,
    posturalColumnShiftCm: thorax.posturalColumnShiftCm,
    laDilationColumnShiftCm: thorax.laDilationColumnShiftCm,
  };
  const model = buildNavigatorModel(cached.caseId, heart, thorax, cached.ribClearanceCm, cached.ct);
  cached.modelsByPatient.set(key, model);
  return model;
}

/**
 * Stateful worker request handler extracted so Node tests can exercise both full builds and fast
 * `updatePatient` posture/respiration updates directly without spawning a browser Web Worker.
 */
export function createHeartMeshWorkerHandler(
  post: (msg: NavigatorModel | MeshReply | MeshError, transfer?: Transferable[]) => void,
) {
  let cached: CachedCase | null = null;
  let activeCaseId: string | null = null;
  let activeAnatomy: AnatomyChoice | undefined;
  let pendingPatient: PatientState | null = null;
  let buildToken = 0;
  const volumeCache = new Map<string, LabelVolume>();

  async function buildAllPhases({ caseDef, patient, stepCm, phases, anatomy }: MeshRequest): Promise<void> {
    const myToken = ++buildToken;
    cached = null;
    activeCaseId = caseDef.id;
    activeAnatomy = anatomy;
    pendingPatient = null;
    const caseId = caseDef.id;
    const { heart: caseHeart, thorax, tables } = buildCaseModels(caseDef, patient);
    const caseEd = computeHeartPose(caseHeart, cycleStateAt(tables, 0));
    let ct: VolumeHeart | undefined;
    if (isVolumeAnatomy(anatomy)) {
      // Immediately post a preliminary analytic NavigatorModel (<10 ms) so the 3D torso, ribs,
      // probe, acoustic fan and ghost heart appear right away instead of sitting blank black
      // while the 1 mm CT volume loads and binds (Ronda 75).
      post(buildNavigatorModel(caseId, caseHeart, thorax, 0, undefined));
      const [{ loadCt4dVolume, loadRoderoVolume, fetchFromAppBase }, { selectCt4dAssetId }, { volumeHeart }] =
        await Promise.all([
          import('@/simulator/anatomy/roderoAsset'),
          import('@/simulator/anatomy/ct4dManifest'),
          import('@/simulator/anatomy/volumeHeart'),
        ]);
      const assetKey = anatomy === 'ct4d' ? selectCt4dAssetId(caseHeart.anatomy) : 'rodero-mean';
      let vol = volumeCache.get(assetKey);
      if (!vol) {
        vol =
          assetKey === 'rodero-mean'
            ? await loadRoderoVolume(fetchFromAppBase)
            : await loadCt4dVolume(fetchFromAppBase, assetKey);
        volumeCache.set(assetKey, vol);
      }
      if (myToken !== buildToken) return;
      const isCt4d = anatomy === 'ct4d';
      ct = volumeHeart(vol, caseHeart, caseEd, {
        remodelLv: isCt4d,
        subVoxelSdf: isCt4d,
        regionalMotion: isCt4d,
      });
    }
    if (myToken !== buildToken) return;
    const heart = ct?.referenceHeart ?? caseHeart;
    const sceneThorax =
      ct && thorax.laDilationColumnShiftCm > 0
        ? {
            ...thorax,
            columnShiftCm: thorax.columnShiftCm + thorax.laDilationColumnShiftCm,
            laDilationColumnShiftCm: 0,
          }
        : thorax;
    const edPose = ct?.endDiastole ?? caseEd;
    const sysPose = computeHeartPose(heart, cycleStateAt(tables, 0.28));
    const classifierFor =
      ct &&
      ((pose: HeartPose) =>
        ct.classifier({ apparatus: pose, motion: { pose, endDiastole: edPose } }));
    const ribClearanceCm = navigatorRibClearanceCm(
      heart,
      sceneThorax,
      [edPose, sysPose],
      createThoraxModel(
        caseDef.bodyHabitus,
        caseDef.acousticWindow,
        REST_PATIENT,
        caseDef.anatomy.ivc.collapsePct,
        caseDef.anatomy.pericardium.effusionCm,
        caseDef.anatomy.la.apDiameterCm,
      ).heartOffset,
      classifierFor,
    );
    const initialModel = buildNavigatorModel(caseId, heart, sceneThorax, ribClearanceCm, ct);
    const modelsByPatient = new Map<string, NavigatorModel>([[patientCacheKey(patient), initialModel]]);
    cached = { caseId, anatomy, heart, tables, ct, ribClearanceCm, modelsByPatient };
    const latest = pendingPatient;
    pendingPatient = null;
    const model = latest ? buildRepositionedModel(cached, caseDef, latest) : initialModel;
    post(model);
    for (let i = 0; i < phases.length; i++) {
      if (i > 0) await new Promise<void>((r) => setTimeout(r, 0));
      if (myToken !== buildToken) return;
      const phase = phases[i]!;
      const t0 = performance.now();
      const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
      // Thoracic aorta moves minimally across the beat: extract once on phase 0 and reuse across phases
      const meshPose = ct ? { ...pose, aorta: ct.aorticContinuation(pose) } : pose;
      const groups = buildHeartMeshes(heart, meshPose, {
        stepCm,
        heartClassifier: classifierFor?.(pose),
        thorax: sceneThorax,
        includeAorta: i === 0,
        includeCoronaries: true,
      });
      const reply: MeshReply = {
        caseId,
        index: i,
        total: phases.length,
        phase,
        groups,
        ms: performance.now() - t0,
      };
      const transfer: Transferable[] = [];
      for (const g of groups) {
        transfer.push(g.positions.buffer, g.normals.buffer, g.indices.buffer);
        if (g.ao) transfer.push(g.ao.buffer);
        if (g.groove) transfer.push(g.groove.buffer);
        if (g.segments) transfer.push(g.segments.buffer);
      }
      post(reply, transfer);
    }
  }

  function updatePatient({ caseDef, patient, anatomy }: UpdatePatientRequest): void {
    if (cached && cached.caseId === caseDef.id && cached.anatomy === anatomy) {
      post(buildRepositionedModel(cached, caseDef, patient));
      return;
    }
    if (caseDef.id === activeCaseId && anatomy === activeAnatomy) {
      pendingPatient = patient;
    }
  }

  return async (req: HeartMeshWorkerRequest): Promise<void> => {
    const caseId = req.caseDef.id;
    try {
      if (req.kind === 'updatePatient') {
        updatePatient(req);
      } else {
        await buildAllPhases(req);
      }
    } catch (e) {
      const reply: MeshError = {
        caseId,
        error: e instanceof Error ? (e.stack ?? e.message) : String(e),
      };
      post(reply);
    }
  };
}

if (typeof self !== 'undefined') {
  const handleRequest = createHeartMeshWorkerHandler((msg, transfer) => {
    if (transfer) (self as unknown as Worker).postMessage(msg, transfer);
    else (self as unknown as Worker).postMessage(msg);
  });
  self.onmessage = (ev: MessageEvent<HeartMeshWorkerRequest>) => {
    void handleRequest(ev.data);
  };
}
