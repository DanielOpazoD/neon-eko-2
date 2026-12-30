import { loadCaseById } from '@/cases';
import { aha17Info } from '@/clinical/segmentation/catalog';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import { getFinding } from '@/education/impression';
import { examSummaryOf } from '../examSummary';
import { examClosed, modePolicy, screenInMode } from '../modePolicy';
import { drawExamCase, freshSession } from './helpers';
import { useSegmentHover, useStructureHover } from './uiSlice';
import type { EducationSlice, SimSliceCreator } from './types';
import { captureMeasurementEvidence, keepsEvidence } from '../measurementEvidence';
import { mergeAutoMeasurement } from '../measurementDedup';

/**
 * Upper bound on stored JPEG thumbnails per study so session memory stays bounded. A full study keeps its first images:
 * the next store is refused («Estudio lleno»), never the first image silently dropped.
 */
export const MAX_STUDY_CAPTURES = 30;

export const createEducationSlice: SimSliceCreator<EducationSlice> = (set, get) => ({
  caseId: 'normal-excellent-window',
  sessionEpoch: 0,
  mode: 'sandbox',
  targetViewId: null,
  truth: null,
  measurements: [],
  wallMotionReadings: [],
  aiReport: null,
  captures: [],
  activeTool: 'none',
  activeMeasurementId: null,
  impressionSelection: [],
  impressionChecked: false,
  viewProgress: {},
  examFinished: false,
  examResult: null,

  setMode: (m, examCaseId) =>
    set((s) => {
      const policy = modePolicy(m);
      // the exam draws its case: chosen by the learner, the case whose name the exam hides was known beforehand
      const caseId = policy.assignsCase ? loadCaseById(examCaseId ?? drawExamCase()).id : s.caseId;
      // an exam starts from scratch, as a case load does: the pose, the impression, the preset and the artifact lab left
      // behind by the practice would otherwise be scored as the learner's (A4C scored 97 the instant the exam began)
      if (m === 'exam') {
        useStructureHover.setState({ id: null, source: null, bone: 0 });
        useSegmentHover.setState({ id: null, source: null });
      }
      const fresh = m === 'exam' ? freshSession(s) : null;
      const baseUi = fresh ? fresh.ui : s.ui;
      return {
        mode: m,
        caseId,
        pisaTarget: null, pisaPrepared: false,
        // another case's truth waits for its own core's `ready`: until then the previous case's would be read as its
        ...(caseId !== s.caseId ? { truth: null } : {}),
        examFinished: false,
        examResult: null,
        ...(m === 'exam' ? { aiReport: null, anatomy: 'analytic' as const } : {}),
        ...(fresh ?? {}),
        ui: {
          ...baseUi,
          ...(m === 'exam' ? { measureSection: 'medir' as const } : {}),
          screen: screenInMode(baseUi.screen, m),
          showHints: policy.hintsEnabled,
          showPhysics: policy.devToolsAllowed ? baseUi.showPhysics : false,
          devPanel: policy.devToolsAllowed ? baseUi.devPanel : false,
          reviewMode: policy.devToolsAllowed ? baseUi.reviewMode : false,
        },
      };
    }),
  setTargetView: (id) => set({ targetViewId: id }),
  setTruth: (t) => set({ truth: t }),
  caseReady: (r) => {
    // the store's case is the learner's choice: a core built for a case picked and then left while it loaded is not the
    // one on screen, and its truth, phase marks and opening view are not this case's
    if (r.caseId !== get().caseId) return;
    get().setTruth(r.truth);
    get().setCycleInfo(r.phaseMarks, r.lvLengthCm);
    get().setWorkerMode(r.workerMode);
    // free practice opens on the canonical PLAX once the case's models exist (decision 343)
    get().openOnStartView();
  },
  addMeasurement: (m) => {
    const current = get();
    if (examClosed(current)) return;
    const isAfib = loadCaseById(current.caseId).rhythm.type === 'atrial-fibrillation';
    const preview = mergeAutoMeasurement(current.measurements, m, isAfib);
    const incoming = preview.record;
    const evidence = !incoming.evidence && keepsEvidence(incoming) ? captureMeasurementEvidence(incoming) : null;
    set((s) => {
      const merged = mergeAutoMeasurement(s.measurements, incoming, isAfib);
      return { measurements: merged.measurements };
    });
    void evidence?.then(image => {
      if (!image) return;
      set(s => {
        if (!s.measurements.some(row => row.id === incoming.id && row.acquisition === incoming.acquisition)) return s;
        return { measurements: s.measurements.map(row => row.id === incoming.id ? { ...row, evidence: image } : row) };
      });
    }).catch(error => console.warn('No se pudo conservar la imagen de la medición', error));
  },
  updateMeasurement: (id, patch, linkedPeak) =>
    set((s) => {
      if (examClosed(s)) return s;
      let changed = false;
      const measurements = s.measurements.map((m) => {
        // A linked CW peak and its contour must reach the worksheet together.
        // A manual caliper, another acquisition or a verified TR series never follows.
        if (linkedPeak && m.autoVtiId === id && m.userAssisted &&
            (m.measurementId === 'av-vmax' || m.measurementId === 'mr-vmax')) {
          return { ...m, ...linkedPeak };
        }
        if (m.id !== id) return m;
        changed = true;
        return { ...m, ...patch };
      });
      return changed ? { measurements } : s;
    }),
  removeMeasurement: (id) =>
    set((s) =>
      examClosed(s) ? s : { measurements: s.measurements.filter((m) => m.id !== id) },
    ),
  clearMeasurements: () => set((s) => (examClosed(s) ? s : { measurements: [] })),
  saveAiResult: (snapshot) =>
    set((s) => {
      // Layer 3 & 4 exam lockdown: strictly reject in exam mode, stale sessionEpoch, or cross-anatomy mismatch
      if (s.mode === 'exam') return s;
      if (snapshot.sessionEpoch !== s.sessionEpoch) return s;
      const expectedStudyKey = `${s.caseId}|${s.sessionEpoch}|${s.anatomy}`;
      if (snapshot.studyKey !== expectedStudyKey) {
        return s;
      }
      const base =
        s.aiReport && s.aiReport.studyKey === snapshot.studyKey
          ? s.aiReport
          : { studyKey: snapshot.studyKey };
      if (snapshot.kind === 'strain') {
        return { aiReport: { ...base, strain: { ...snapshot, viewsAcquired: [...snapshot.viewsAcquired], segments: { ...snapshot.segments } } } };
      }
      if (snapshot.kind === 'plax') {
        return { aiReport: { ...base, plax: { ...snapshot } } };
      }
      return { aiReport: { ...base, chambers: { ...snapshot } } };
    }),
  removeAiResult: (kind) =>
    set((s) => {
      if (s.mode === 'exam' || !s.aiReport) return s;
      if (!kind) return { aiReport: null };
      const next = { ...s.aiReport };
      delete next[kind];
      const hasAny = Boolean(next.strain || next.plax || next.chambers);
      return { aiReport: hasAny ? next : null };
    }),
  saveWallMotionReading: (r) => set(s => {
    if (examClosed(s) || r.beat.caseId !== s.caseId || r.beat.sessionEpoch !== s.sessionEpoch ||
        !aha17Info(r.segmentId)?.canonicalViews.includes(r.viewId)) return s;
    const others = s.wallMotionReadings.filter(e => e.viewId !== r.viewId || e.segmentId !== r.segmentId);
    return { wallMotionReadings: [...others, r] };
  }),
  removeWallMotionReading: (viewId, segmentId) => set(s => examClosed(s) ? s : ({
    wallMotionReadings: s.wallMotionReadings.filter(r => r.viewId !== viewId || r.segmentId !== segmentId),
  })),
  addCapture: (c) =>
    set((s) => {
      if (examClosed(s) || s.captures.length >= MAX_STUDY_CAPTURES) return s;
      return { captures: [...s.captures, c] };
    }),
  removeCapture: (id) =>
    set((s) => (examClosed(s) ? s : { captures: s.captures.filter((c) => c.id !== id) })),
  clearCaptures: () => set((s) => (examClosed(s) ? s : { captures: [] })),
  setActiveTool: (t) =>
    set((s) =>
      t !== 'none' && examClosed(s)
        ? s
        : {
            activeTool: t,
            activeMeasurementId: null,
            ...(t !== 'none' ? { cinePlaying: false, teachingPointerOn: false } : {}),
          },
    ),
  setActiveMeasurement: (id) => {
    if (!id) return set({ activeMeasurementId: null, activeTool: 'none' });
    const spec = getMeasurementSpec(id);
    if (!spec || examClosed(get())) return set({ activeMeasurementId: null, activeTool: 'none' });
    set({
      activeMeasurementId: id,
      activeTool: spec.tool,
      cinePlaying: false,
      teachingPointerOn: false,
    });
  },
  toggleFinding: (id) =>
    set((s) => {
      // Only a finished exam closes the answer sheet definitively (decision 236); in practice the learner can
      // adjust findings after «Corregir», clearing `impressionChecked` so they can re-check without losing selection.
      if (examClosed(s)) return s;
      const f = getFinding(id);
      let sel = s.impressionSelection.filter((x) => x !== id);
      if (!s.impressionSelection.includes(id)) {
        // exclusive groups: selecting one deselects the others of the group
        if (f?.exclusive) sel = sel.filter((x) => getFinding(x)?.exclusive !== f.exclusive);
        sel.push(id);
      }
      return {
        impressionSelection: sel,
        ...(s.impressionChecked ? { impressionChecked: false } : {}),
      };
    }),
  checkImpression: () =>
    set((s) => {
      if (s.mode === 'exam' || !s.impressionSelection.length || s.impressionChecked) return s;
      return { impressionChecked: true };
    }),
  redoImpression: () =>
    set((s) => (s.mode === 'exam' ? s : { impressionSelection: [], impressionChecked: false })),
  recordViewScore: (viewId, score) =>
    set((s) => {
      // the same state when nothing changes: a new one, even empty, notifies every subscriber (decision 173)
      if ((s.viewProgress[viewId] ?? 0) >= score) return s;
      return { viewProgress: { ...s.viewProgress, [viewId]: score } };
    }),
  finishExam: () =>
    set((s) => {
      // the summary the report shows, not a second computation of it (decision 236)
      const summary = examSummaryOf(s);
      // closed from here on (`examClosed`): the image stays frozen and no tool stays armed over it
      return {
        examFinished: true,
        examResult: summary,
        frozen: true,
        activeTool: 'none',
        activeMeasurementId: null,
        teachingPointerOn: false,
        teachingArrows: [],
        ui: { ...s.ui, screen: 'report' },
      };
    }),
  loadCase: (id) =>
    set((s) => {
      // the case the simulator draws: an unknown id loads the normal case (`loadCaseById`), and the store says so
      const caseId = loadCaseById(id).id;
      const fresh = freshSession(s);
      return {
        caseId,
        ...fresh,
        ui: { ...fresh.ui, measureSection: 'medir' as const },
        // another case's truth waits for its own core's `ready`
        ...(caseId !== s.caseId ? { truth: null } : {}),
      };
    }),
});
