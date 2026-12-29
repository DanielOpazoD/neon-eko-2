import type { AnatomyChoice } from '@/simulator/core/protocol';
import { breathingHeart, thoraxAtTime } from '@/simulator/core/coreSceneBuilder';
import type { CycleState } from '@/simulator/cardiac-cycle/cycleState';
import type { CaseDefinition } from '@/cases/schema';
import { buildHeartFrame, computeHeartPose, type HeartModel } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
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
/** One selected cine frame, independent of the evenly spaced live cache. */
export interface FrozenMeshRequest {
  kind: 'frozen';
  caseId: string;
  frameId: number;
  patient: PatientState;
  timeS: number;
  beatIndex: number;
  state: CycleState;
}
export type HeartMeshWorkerRequest = MeshRequest | UpdatePatientRequest | FrozenMeshRequest;
/** The worker could not build the surfaces: the navigator keeps its ghost and says why. */
export interface MeshError {
  frozenFrameId?: number;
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
  /** Set only on a one-off frozen mesh. Never round it into a live phase slot. */
  frozenFrameId?: number;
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
  caseDef: CaseDefinition;
  stepCm: number;
  ribClearanceCm: number;
  modelsByPatient: Map<string, { model: NavigatorModel; heart: HeartModel }>;
}

function patientCacheKey(p: PatientState): string {
  return `${p.position}|${p.respiration}|${p.headElevationDeg}`;
}

function buildNavigatorModel(
  caseId: string,
  heart: HeartModel,
  thorax: ThoraxModel,
  ribClearanceCm: number,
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
        p: heartToTorso(heart.frame, l.p),
      })),
    ribClearanceCm,
  };
}

function buildRepositionedModel(
  cached: CachedCase,
  caseDef: CaseDefinition,
  patient: PatientState,
) {
  const key = patientCacheKey(patient);
  const existing = cached.modelsByPatient.get(key);
  if (existing) return existing;
  const thorax = createThoraxModel(
    caseDef.bodyHabitus,
    caseDef.acousticWindow,
    patient,
    caseDef.anatomy.ivc.collapsePct,
    caseDef.anatomy.pericardium.effusionCm,
    caseDef.anatomy.la.apDiameterCm,
  );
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
  const model = buildNavigatorModel(cached.caseId, heart, thorax, cached.ribClearanceCm);
  const entry = { model, heart };
  cached.modelsByPatient.set(key, entry);
  return entry;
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

  async function buildAllPhases({ caseDef, patient, stepCm, phases, anatomy }: MeshRequest): Promise<void> {
    const myToken = ++buildToken;
    cached = null;
    activeCaseId = caseDef.id;
    activeAnatomy = anatomy;
    pendingPatient = null;
    const caseId = caseDef.id;
    const { heart, thorax, tables } = buildCaseModels(caseDef, patient);
    const edPose = computeHeartPose(heart, cycleStateAt(tables, 0));
    const sysPose = computeHeartPose(heart, cycleStateAt(tables, 0.28));
    const ribClearanceCm = navigatorRibClearanceCm(
      heart,
      thorax,
      [edPose, sysPose],
      createThoraxModel(
        caseDef.bodyHabitus,
        caseDef.acousticWindow,
        REST_PATIENT,
        caseDef.anatomy.ivc.collapsePct,
        caseDef.anatomy.pericardium.effusionCm,
        caseDef.anatomy.la.apDiameterCm,
      ).heartOffset,
    );
    const initialModel = buildNavigatorModel(caseId, heart, thorax, ribClearanceCm);
    const modelsByPatient = new Map([[patientCacheKey(patient), { model: initialModel, heart }]]);
    cached = { caseId, anatomy, heart, caseDef, stepCm, ribClearanceCm, modelsByPatient };
    const latest = pendingPatient;
    pendingPatient = null;
    const model = latest ? buildRepositionedModel(cached, caseDef, latest).model : initialModel;
    post(model);
    for (let i = 0; i < phases.length; i++) {
      if (i > 0) await new Promise<void>((r) => setTimeout(r, 0));
      if (myToken !== buildToken) return;
      const phase = phases[i]!;
      const t0 = performance.now();
      const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
      // Thoracic aorta moves minimally across the beat: extract once on phase 0 and reuse across phases
      const groups = buildHeartMeshes(heart, pose, {
        stepCm,
        thorax,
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
      sendMesh(reply);
    }
  }

  function sendMesh(reply: MeshReply): void {
    const transfer: Transferable[] = [];
    for (const g of reply.groups) {
      transfer.push(g.positions.buffer, g.normals.buffer, g.indices.buffer);
      if (g.ao) transfer.push(g.ao.buffer);
      if (g.groove) transfer.push(g.groove.buffer);
      if (g.segments) transfer.push(g.segments.buffer);
    }
    post(reply, transfer);
  }

  function buildFrozen(req: FrozenMeshRequest): void {
    if (!cached || cached.caseId !== req.caseId) throw new Error('No matching navigator model');
    const t0 = performance.now();
    const patient = req.patient.respiration === 'free-breathing'
      ? { ...req.patient, respiration: 'expiration' as const }
      : req.patient;
    const { model, heart } = buildRepositionedModel(cached, cached.caseDef, patient);
    const pose = computeHeartPose(heart, req.state, req.beatIndex);
    const thorax = thoraxAtTime(model.thorax, req.patient.respiration, req.timeS);
    const frame = thorax === model.thorax
      ? { heart, heartPose: pose }
      : breathingHeart(heart, pose, model.thorax, thorax);
    const groups = buildHeartMeshes(frame.heart, frame.heartPose, { stepCm: cached.stepCm, thorax });
    sendMesh({
      caseId: req.caseId, frozenFrameId: req.frameId, phase: req.state.phase,
      index: 0, total: 1, groups, ms: performance.now() - t0,
    });
  }

  function updatePatient({ caseDef, patient, anatomy }: UpdatePatientRequest): void {
    if (cached && cached.caseId === caseDef.id && cached.anatomy === anatomy) {
      post(buildRepositionedModel(cached, caseDef, patient).model);
      return;
    }
    if (caseDef.id === activeCaseId && anatomy === activeAnatomy) {
      pendingPatient = patient;
    }
  }

  return async (req: HeartMeshWorkerRequest): Promise<void> => {
    try {
      if (req.kind === 'frozen') {
        buildFrozen(req);
      } else if (req.kind === 'updatePatient') {
        updatePatient(req);
      } else {
        await buildAllPhases(req);
      }
    } catch (e) {
      const reply: MeshError = {
        caseId: req.kind === 'frozen' ? req.caseId : req.caseDef.id,
        frozenFrameId: req.kind === 'frozen' ? req.frameId : undefined,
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
