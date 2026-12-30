import { LVOT_GATE_LENGTH_CM } from '@/simulator/doppler/lvotConstants';

import { loadCaseById } from '@/cases';
import { displayedUltrasound } from '@/app/measurementEvidence';
import { frameOfSession } from '@/app/store/helpers';
import { patientModelKey, probeKey } from '@/simulator/core/acquisitionKeys';
import { sameAcquisitionPose, sameCineProbePosition } from '@/simulator/measurements/acquisitionPose';
import { matchesRvLongAxis } from '@/simulator/measurements/rvContour';
import { lvReferenceLengthCm } from '@/simulator/measurements/simpson';
import { OBLIQUE_A2C } from '@/simulator/measurements/simpsonPlane';
import { compareLvotCuts, type LvotCut } from '@/simulator/measurements/lvotSweep';
import type { FrameAcquisition } from '@/simulator/core/protocol';
import { circularArea } from '@/clinical/formulas';
import { evaluateTechnique } from '@/education/technique';
import { frameBus } from '@/app/frameBus';
import { evaluateCapture, phaseFlowAngleDeg, specFor } from '@/app/measurementCapture';
import { useHudStore, useSimStore } from '@/app/store';
import { autoVtiGeometry } from './autoVti';
import { examClosed, modePolicy } from '@/app/modePolicy';
import type { AutoTraceBeatFailure, AutoTraceBeatResult } from '@/simulator/core/strip/autoTrace';
import type {
  AutoStripMeasureResult,
  AutoStripMeasureTarget,
} from '@/simulator/core/strip/autoMeasureStrip';
import type {
  AutoDopplerTargetResult,
  DopplerTargetId,
} from '@/simulator/measurements/autoDopplerTarget';
import type { AutoIvcResult, AutoIvcSuccess } from '@/simulator/measurements/autoIvc';
import type {
  AutoLaVolumeResult,
  AutoLaVolumeSuccess,
  AutoRaAreaResult,
} from '@/simulator/measurements/autoLaVolume';
import type { AutoLvotGateResult } from '@/simulator/measurements/autoLvotGate';
import type { AutoPlaxResult, AutoPlaxSuccess } from '@/simulator/measurements/autoPlax';
import type {
  AutoChamberFrameSnapshot,
  AutoChamberVolumeResult,
  AutoChamberVolumeSuccess,
  ChamberId,
  ChamberView,
} from '@/simulator/measurements/autoVolume';
import type { Measurement } from '@/simulator/measurements/types';
import { isSpectralModality } from '@/simulator/renderer/modality';
import {
  computeDecelerationTime,
  envelopePeakIndex,
  OBLIQUE_BLIND_MESSAGE,
  stripYForValue,
} from './measurementGeometry';

/** The worker and throttled HUD may take several animation frames to acknowledge freezing. */
async function freezeAndAwaitStripSync(st: ReturnType<typeof useSimStore.getState>): Promise<void> {
  if (!st.frozen) st.toggleFreeze();
  const settled = () => {
    const h = useHudStore.getState().hud;
    return h?.frozen && h.acquisition?.caseId === st.caseId && h.acquisition.sessionEpoch === st.sessionEpoch &&
      h.strip.kind && h.acquisition.stripAcquisitionId === h.strip.acquisitionId;
  };
  if (settled()) return;
  await new Promise<void>(resolve => {
    const done = () => { unsubscribe(); clearTimeout(deadline); resolve(); };
    const unsubscribe = useHudStore.subscribe(() => { if (settled()) done(); });
    const deadline = setTimeout(done, 3000);
  });
}

/**
 * Commit an automatic ED + ES LV or RV volume measurement pair to the store, freezing on the ED
 * traced frame so the endocardial contour is immediately visible for visual inspection.
 */
export function commitAutoChamberVolume(res: AutoChamberVolumeSuccess): void {
  const st = useSimStore.getState();
  const isLv = res.chamber === 'lv';
  if (isLv && (st.error === OBLIQUE_A2C.message || st.error === OBLIQUE_BLIND_MESSAGE)) st.setError(null);
  const edSpec = specFor(isLv ? 'lv-edv-simpson' : 'rv-edv');
  const esSpec = specFor(isLv ? 'lv-esv-simpson' : 'rv-esv');
  const now = new Date().toISOString();
  const baseId = Date.now().toString(36);
  // Both phases come from one beat of one cine run: the link lets the report pair exactly these two traces.
  const jointCaptureId = `${res.chamber}-${baseId}-${res.ed.frameId}-${res.es.frameId}`;

  const buildRecord = (
    snap: AutoChamberFrameSnapshot,
    spec: ReturnType<typeof specFor>,
    phaseTag: 'ed' | 'es',
  ): Measurement => {
    const acquiredMode = snap.acquisition.modality;
    const modality = acquiredMode === 'color' ? '2d' : acquiredMode;
    const trueL = isLv ? lvReferenceLengthCm(st.lvLengthCm, st.truth?.lv.mapseCm, phaseTag) : undefined;
    const technique = spec
      ? evaluateTechnique(spec, {
          modality: acquiredMode,
          viewId: snap.viewId,
          viewScore: snap.viewScore,
          phase: snap.phase,
          phaseMarks: snap.acquisition.phaseMarks ?? st.phaseMarks,
          gate: null,
          segmentStructures: snap.interiorStructures,
          cutByDepth: snap.cutByDepth,
          longAxisCm: snap.longAxisCm,
          trueLongAxisCm: trueL,
          userAssisted: true,
        })
      : null;

    return {
      id: `m${baseId}${phaseTag}${Math.floor(Math.random() * 1e3)}`,
      kind: 'volume',
      measurementId: spec ? spec.id : null,
      technique,
      label: spec ? spec.label : isLv ? 'Volumen VI auto' : 'Volumen VD auto',
      value: snap.volumeMl,
      units: 'mL',
      modality,
      sourceViewId: snap.viewId,
      viewScore: snap.viewScore,
      frameId: snap.frameId,
      phase: snap.phase,
      timeS: snap.timeS,
      geometry: snap.contourPx,
      captureSector: { ...snap.sector },
      acquisition: snap.acquisition,
      beatIndex: snap.beatIndex,
      rrS: res.rrS,
      jointCaptureId,
      derived: {
        areaCm2: snap.areaCm2,
        longAxisCm: snap.longAxisCm,
        ...(isLv ? { efPct: res.efPct } : { facPct: res.facPct }),
      },
      imageQualityScore: snap.gainScore,
      userAssisted: true,
      referenceGuidelineIds: spec ? spec.referenceIds : ['ase-eacvi-chamber-2015'],
      createdAt: now,
    };
  };

  if (!st.frozen) st.toggleFreeze();
  st.addMeasurement(buildRecord(res.ed, edSpec, 'ed'));
  st.addMeasurement(buildRecord(res.es, esSpec, 'es'));
  // Record each available RV dimension on the same ED acquisition as the volume.
  if (!isLv) for (const [id, caliper] of [
    ['rv-basal', res.rvBasal], ['rv-mid', res.rvMid], ['rv-long', res.rvLong],
  ] as const) {
    const spec = specFor(id);
    if (!caliper || !spec) continue;
    const acquiredMode = res.ed.acquisition.modality;
    const modality = acquiredMode === 'color' ? '2d' : acquiredMode;
    const technique = evaluateTechnique(spec, {
      modality: acquiredMode,
      viewId: res.ed.viewId,
      viewScore: res.ed.viewScore,
      phase: res.ed.phase,
      phaseMarks: res.ed.acquisition.phaseMarks ?? st.phaseMarks,
      gate: null,
      segmentStructures: caliper.segmentStructures,
      segmentEndsOutside: caliper.segmentEndsOutside,
      rvLongEndpoints: id === 'rv-long'
        ? matchesRvLongAxis(res.ed.contourPx, caliper.aPx, caliper.bPx, res.ed.sector.pxPerCm)
        : undefined,
      userAssisted: true,
    });
    st.addMeasurement({
      id: `m${baseId}${id}${Math.floor(Math.random() * 1e3)}`,
      kind: 'linear',
      measurementId: id,
      technique,
      label: spec.label,
      value: caliper.valueCm,
      units: 'cm',
      modality,
      sourceViewId: res.ed.viewId,
      viewScore: res.ed.viewScore,
      frameId: res.ed.frameId,
      phase: res.ed.phase,
      timeS: res.ed.timeS,
      geometry: [caliper.aPx, caliper.bPx],
      captureSector: { ...res.ed.sector },
      acquisition: res.ed.acquisition,
      beatIndex: res.ed.beatIndex,
      rrS: res.rrS,
      imageQualityScore: res.ed.gainScore,
      userAssisted: true,
      referenceGuidelineIds: spec.referenceIds,
      createdAt: now,
    });
  }
  // Jump strictly by ED frameId so the overlaid contour stays aligned even if live frames elapsed during the RPC.
  useSimStore.getState().jumpCinePhase('ed', res.ed.frameId, true);
}

function frameStillCurrent(a: FrameAcquisition, current: () => boolean) {
  const st = useSimStore.getState();
  const live = !st.frozen;
  return current() && (a.sessionEpoch === undefined || a.sessionEpoch === st.sessionEpoch) &&
    (a.caseId === undefined || a.caseId === st.caseId) &&
    (a.anatomy === undefined || a.anatomy === st.anatomy) &&
    (!live || (sameAcquisitionPose(a, st) && a.settings.zoom === st.settings.zoom));
}

/** Request automatic 2D LV or RV volume & ejection fraction calculation over the current cine loop. */
export async function runAutoChamberVolume(chamber: ChamberId, current = () => true, expectedView?: ChamberView): Promise<AutoChamberVolumeResult> {
  const res = await frameBus.request({ kind: 'autoChamberVolume', chamber, expectedView });
  if (!res || res.kind !== 'autoChamberVolume') {
    return {
      ok: false,
      chamber,
      reason: 'no-frame',
      message: 'El simulador no respondió a la solicitud de volumen automático.',
    };
  }
  if (res.result.ok) {
    if (!frameStillCurrent(res.result.ed.acquisition, current)) return { ok: false, chamber, reason: 'incomplete-cycle', message: 'La adquisición cambió. Repite la medición sobre el nuevo cine.' };
    commitAutoChamberVolume(res.result);
  }
  return res.result;
}

/**
 * Commit an automatic end-systolic LA Simpson volume measurement to the store and freeze on the
 * ES frame so the traced atrial contour is immediately visible and drag-editable.
 */
function commitAtrialTrace(res: AutoLaVolumeSuccess | Extract<AutoRaAreaResult, { ok: true }>): void {
  const isVolume = 'volumeMl' in res;
  const id = isVolume ? 'la-volume' : 'ra-area';
  const st = useSimStore.getState();
  const spec = specFor(id)!;
  const acquiredMode = res.acquisition.modality;
  const modality = acquiredMode === 'color' ? '2d' : acquiredMode;
  const technique = spec
    ? evaluateTechnique(spec, {
        modality: acquiredMode,
        viewId: res.viewId,
        viewScore: res.viewScore,
        phase: res.phase,
        phaseMarks: res.acquisition.phaseMarks ?? st.phaseMarks,
        gate: null,
        segmentStructures: res.interiorStructures,
        cutByDepth: res.cutByDepth,
        userAssisted: true,
      })
    : null;

  if (!st.frozen) st.toggleFreeze();
  st.addMeasurement({
    id: `m${Date.now().toString(36)}${id}${Math.floor(Math.random() * 1e3)}`,
    kind: spec.kind,
    measurementId: id,
    technique,
    label: spec.label,
    value: isVolume ? res.volumeMl : res.areaCm2,
    units: spec.units,
    modality,
    sourceViewId: res.viewId,
    viewScore: res.viewScore,
    frameId: res.frameId,
    phase: res.phase,
    timeS: res.timeS,
    geometry: res.contourPx,
    captureSector: { ...res.sector },
    acquisition: res.acquisition,
    beatIndex: res.beatIndex,
    rrS: res.rrS,
    derived: {
      ...(isVolume ? { areaCm2: res.areaCm2 } : {}),
      longAxisCm: res.longAxisCm,
    },
    imageQualityScore: res.gainScore,
    userAssisted: true,
    referenceGuidelineIds: spec ? spec.referenceIds : ['ase-eacvi-chamber-2015'],
    createdAt: new Date().toISOString(),
  });
  useSimStore.getState().jumpCinePhase('es', res.frameId, true);
}

export function commitAutoLaVolume(res: AutoLaVolumeSuccess): void {
  commitAtrialTrace(res);
}

export async function runAutoRaArea(current = () => true): Promise<AutoRaAreaResult> {
  const reply = await frameBus.request({ kind: 'autoRaArea' });
  if (reply?.kind !== 'autoRaArea') return { ok: false, reason: 'no-frame', message: 'Adquiere un cine de la AD.' };
  const res = reply.result;
  if (res.ok) {
    if (!frameStillCurrent(res.acquisition, current)) return { ok: false, reason: 'incomplete-cycle', message: 'La adquisición cambió. Repite la medición.' };
    commitAtrialTrace(res);
  }
  return res;
}

/** Request automatic 2D end-systolic LA volume tracing (A4C / A2C) over the current cine loop. */
export async function runAutoLaVolume(current = () => true): Promise<AutoLaVolumeResult> {
  const res = await frameBus.request({ kind: 'autoLaVolume' });
  if (!res || res.kind !== 'autoLaVolume') {
    return {
      ok: false,
      reason: 'no-frame',
      message: 'El simulador no respondió al cálculo automático del volumen de AI.',
    };
  }
  if (res.result.ok) {
    if (!frameStillCurrent(res.result.acquisition, current)) return { ok: false, reason: 'incomplete-cycle', message: 'La adquisición cambió. Repite la medición sobre el nuevo cine.' };
    commitAutoLaVolume(res.result);
  }
  return res.result;
}

/**
 * Commit the automatic PLAX linear caliper batch (ED: IVSd/LVEDD/LVPWd/Ao root, mid-systole: LVOT,
 * ES: LVESD/LA AP) and freeze on the ED frame so the calipers are immediately visible and editable.
 */
export function commitAutoPlax(res: AutoPlaxSuccess): void {
  const st = useSimStore.getState();
  const now = new Date().toISOString();
  const baseId = Date.now().toString(36);

  if (!st.frozen) st.toggleFreeze();
  res.calipers.forEach((c, idx) => {
    const spec = specFor(c.measurementId);
    const acquiredMode = c.acquisition.modality;
    const modality = acquiredMode === 'color' ? '2d' : acquiredMode;
    const technique = spec
      ? evaluateTechnique(spec, {
          modality: acquiredMode,
          viewId: c.viewId,
          viewScore: c.viewScore,
          phase: c.phase,
          phaseMarks: c.acquisition.phaseMarks ?? st.phaseMarks,
          gate: null,
          segmentStructures: c.segmentStructures,
          segmentEndsOutside: c.segmentEndsOutside,
          userAssisted: true,
        })
      : null;

    st.addMeasurement({
      id: `m${baseId}p${idx}${Math.floor(Math.random() * 1e3)}`,
      kind: 'linear',
      measurementId: spec ? spec.id : c.measurementId,
      technique,
      label: spec ? spec.label : c.measurementId,
      value: c.valueCm,
      units: 'cm',
      modality,
      sourceViewId: c.viewId,
      viewScore: c.viewScore,
      frameId: c.frameId,
      phase: c.phase,
      timeS: c.timeS,
      geometry: [c.aPx, c.bPx],
      captureSector: { ...c.sector },
      acquisition: c.acquisition,
      beatIndex: c.beatIndex,
      rrS: c.rrS,
      ...(c.measurementId === 'lvot-diameter'
        ? { derived: { areaCm2: circularArea(c.valueCm) },
          ...(res.lvotSweep && res.lvotSweep.status !== 'eccentric' ? { lvotDiameterPlane: res.lvotSweep.status } : {}) }
        : {}),
      imageQualityScore: c.gainScore,
      userAssisted: true,
      referenceGuidelineIds: spec ? spec.referenceIds : ['ase-eacvi-chamber-2015'],
      createdAt: now,
    });
  });

  useSimStore.getState().jumpCinePhase('ed', res.edFrameId);
}

/** Request automatic 2D PLAX linear dimensions across ED, mid-systole, and ES over the cine loop. */
export async function runAutoPlax(current = () => true, save: boolean | 'preview' | { peers: LvotCut[] } = false): Promise<AutoPlaxResult> {
  const res = await frameBus.request({ kind: 'autoPlax' });
  if (!res || res.kind !== 'autoPlax') {
    return {
      ok: false,
      reason: 'no-frame',
      message: 'El simulador no respondió a las mediciones automáticas en PLAX.',
    };
  }
  if (res.result.ok) {
    if (!current() || res.result.calipers.some(c => !frameStillCurrent(c.acquisition, current) ||
      (c.acquisition.anatomy !== undefined && c.acquisition.anatomy !== useSimStore.getState().anatomy))) {
      return { ok: false, reason: 'incomplete-cycle', message: 'La adquisición PLAX cambió. Repite la medición sobre el cine actual.' };
    }
    if (save === 'preview' || (save === true && res.result.aorticRootClipped)) return res.result;
    let result = res.result;
    if (typeof save === 'object' && result.lvotSweep && result.calipers.some(c => c.measurementId === 'lvot-diameter')) {
      const sweep = compareLvotCuts(result.lvotSweep, save.peers);
      result = { ...result, lvotSweep: sweep };
      if (sweep.status === 'eccentric') {
        result = { ...result, lvotLimit: 'eccentric', midSysFrameId: null,
          calipers: result.calipers.filter(c => c.measurementId !== 'lvot-diameter') };
        if (!result.calipers.length) return {ok:false, reason:'no-calipers', message:'Reencuadra el TSVI en el plano más amplio del barrido.'};
      }
    }
    commitAutoPlax(result);
    return result;
  }
  return res.result;
}

/**
 * Commit an automatic 2D subcostal IVC lumen caliper (`ivc-diameter` or `ivc-diameter-inspiration`)
 * and freeze on the measured frame so the endpoints are immediately visible and drag-editable.
 */
export function commitAutoIvc(res: AutoIvcSuccess): void {
  const st = useSimStore.getState();
  const spec = specFor(res.measurementId);
  const acquiredMode = res.acquisition.modality;
  const modality = acquiredMode === 'color' ? '2d' : acquiredMode;
  const technique = spec
    ? evaluateTechnique(spec, {
        modality: acquiredMode,
        viewId: res.viewId,
        viewScore: res.viewScore,
        phase: res.phase,
        phaseMarks: res.acquisition.phaseMarks ?? st.phaseMarks,
        gate: null,
        segmentStructures: res.segmentStructures,
        segmentEndsOutside: res.segmentEndsOutside,
        userAssisted: true,
      })
    : null;

  if (!st.frozen) st.toggleFreeze();
  st.addMeasurement({
    id: `m${Date.now().toString(36)}ivc${Math.floor(Math.random() * 1e3)}`,
    kind: 'linear',
    measurementId: spec ? spec.id : res.measurementId,
    technique,
    label: spec ? spec.label : 'Diámetro de la VCI',
    value: res.valueCm,
    units: 'cm',
    modality,
    sourceViewId: res.viewId,
    viewScore: res.viewScore,
    frameId: res.frameId,
    phase: res.phase,
    timeS: res.timeS,
    geometry: [res.aPx, res.bPx],
    captureSector: { ...res.sector },
    acquisition: res.acquisition,
    beatIndex: res.beatIndex,
    rrS: res.rrS,
    imageQualityScore: res.gainScore,
    userAssisted: true,
    referenceGuidelineIds: spec ? spec.referenceIds : ['ase-right-heart-2025'],
    createdAt: new Date().toISOString(),
  });
  useSimStore.getState().jumpCinePhase('ed', res.frameId);
}

/** Request automatic 2D subcostal IVC lumen measurement from the displayed frame. */
export async function runAutoIvc(respiratoryCine = false, current = () => true): Promise<AutoIvcResult> {
  const res = await frameBus.request({ kind: 'autoIvc', respiratoryCine });
  if (!res || res.kind !== 'autoIvc') {
    return {
      ok: false,
      reason: 'no-frame',
      message: 'El simulador no respondió a la medición automática de la VCI.',
    };
  }
  if (res.result.ok) {
    const acquisition = res.result.acquisition;
    const st = useSimStore.getState();
    if (!frameStillCurrent(acquisition, current) ||
        (!st.frozen && acquisition.patient.respiration !== st.patient.respiration)) {
      return { ok: false, reason: 'no-frame', message: 'La adquisición de la cava cambió. Repite la medición.' };
    }
    commitAutoIvc(res.result);
  }
  return res.result;
}

/**
 * Locate the LVOT PW sample volume from the rendered 2D polar frame (~0.5 cm proximal to the AV),
 * snap the cursor/gate there, and switch to live PW Doppler so the LVOT spectrum sweeps immediately.
 */
export async function runAutoLvotGate(
  ejectionCine = false,
  upstream = false,
  selected?: Extract<AutoLvotGateResult, { ok: true }>,
  current = () => true,
  signal?: AbortSignal,
): Promise<AutoLvotGateResult> {
  const start = useSimStore.getState();
  const res = selected
    ? { kind: 'autoLvotGate' as const, result: selected }
    : await frameBus.request({ kind: 'autoLvotGate', ejectionCine, upstream }, signal);
  if (!res || res.kind !== 'autoLvotGate') {
    return {
      ok: false,
      reason: 'no-frame',
      message: 'El simulador no respondió al intento de colocar el gate en el TSVI.',
    };
  }
  if (res.result.ok) {
    const st = useSimStore.getState();
    if (!current() || signal?.aborted || !sameTargetFrame(start, !!signal))
      return { ok: false, reason: 'no-frame', message: 'La adquisición cambió durante el posicionamiento del cursor.' };
    st.setModality('pw', {
      cursorThetaRad: res.result.thetaRad, gateDepthCm: res.result.rCm,
      spectral: ejectionCine ? { gateLengthCm: LVOT_GATE_LENGTH_CM, hprf: false } : undefined,
    });
    // Shift the PW velocity window downward (`baselineShiftMps = -0.25`, raising the zero line)
    // so negative apical LVOT ejection (~1.0–1.2 m/s away from probe) clears Nyquist without aliasing.
    // Mirror the shift direction when the spectrum is inverted so headroom stays on the ejection side.
    const after = useSimStore.getState();
    const maxShift = Math.round(after.spectral.scaleMps * 80) / 100;
    const sign = after.spectral.invert ? -1 : 1;
    const shift = Math.max(-maxShift, Math.min(maxShift, sign * -0.25));
    if (
      sign > 0
        ? after.spectral.baselineShiftMps > shift + 0.02
        : after.spectral.baselineShiftMps < shift - 0.02
    ) {
      after.setSpectral({ baselineShiftMps: shift });
    }
  }
  return res.result;
}

/** A polar coordinate computed on another plane or before a sector change is no longer usable. */
function sameTargetFrame(start: ReturnType<typeof useSimStore.getState>, guided: boolean): boolean {
  const s = useSimStore.getState();
  if (guided) {
    const a = useHudStore.getState().hud?.acquisition;
    if (!a || !frameOfSession(a, start) || a.modality !== start.modality ||
        probeKey(a.probe) !== probeKey(start.probe) || patientModelKey(a) !== patientModelKey(start) ||
        a.settings.depthCm !== start.settings.depthCm || a.settings.sectorDeg !== start.settings.sectorDeg)
      return false;
  }
  return s.mode !== 'exam' && s.mode === start.mode && s.sessionEpoch === start.sessionEpoch &&
    s.caseId === start.caseId && s.anatomy === start.anatomy && patientModelKey(s) === patientModelKey(start) &&
    s.modality === start.modality && s.frozen === start.frozen && s.cineOffset === start.cineOffset &&
    !s.presetAnim && probeKey(s.probe) === probeKey(start.probe) &&
    s.settings.sectorDeg === start.settings.sectorDeg && s.settings.depthCm === start.settings.depthCm;
}

/**
 * Wait for any active probe preset glide animation to finish and for the HUD's acquired frame to
 * reflect the settled probe pose (bounded timeout), preventing mid-glide stale-frame targeting.
 * Returns `false` if the study context changes (`caseId`, `sessionEpoch`, `mode`) or the user
 * freezes mid-glide so the caller can abort cleanly without requesting or mutating state.
 */
async function awaitPresetAnimAndProbeSync(initial: {
  caseId: string;
  sessionEpoch: number;
  mode: string;
  frozen: boolean;
}, signal?: AbortSignal): Promise<boolean> {
  const initialAnim = useSimStore.getState().presetAnim;
  if (initialAnim === null) return true;
  const aborted = () => {
    const s = useSimStore.getState();
    return (
      signal?.aborted || s.caseId !== initial.caseId ||
      s.sessionEpoch !== initial.sessionEpoch ||
      s.mode !== initial.mode ||
      (!initial.frozen && s.frozen)
    );
  };
  const settled = () => {
    const s = useSimStore.getState();
    if (s.presetAnim !== null) return false;
    const h = useHudStore.getState().hud;
    if (!h?.acquisition) return false;
    return (
      h.acquisition.caseId === s.caseId &&
      h.acquisition.sessionEpoch === s.sessionEpoch &&
      sameCineProbePosition(h.acquisition.probe, s.probe)
    );
  };
  if (aborted()) return false;
  if (settled()) return true;
  const rawDur = initialAnim.durationMs;
  const safeDur = Number.isFinite(rawDur) && rawDur >= 0 ? rawDur : 1200;
  const timeoutMs = Math.min(6000, Math.max(1500, safeDur + 1500));
  return await new Promise<boolean>((resolve) => {
    let finished = false;
    const done = (ok: boolean) => {
      if (finished) return;
      finished = true;
      unsubSim();
      unsubHud();
      signal?.removeEventListener('abort', check);
      clearTimeout(deadline);
      resolve(ok);
    };
    const check = () => {
      if (aborted()) done(false);
      else if (settled()) done(true);
    };
    const unsubSim = useSimStore.subscribe(check);
    const unsubHud = useHudStore.subscribe(check);
    const deadline = setTimeout(() => done(!aborted() && settled()), timeoutMs);
    signal?.addEventListener('abort', check, { once: true });
    check();
  });
}

/**
 * Pure-2D guided placement for clinical Doppler and M-mode targets (LVOT PW, Mitral E/A PW,
 * TDI septal/lateral e′, TAPSE M-mode, TR CW): snaps cursor/gate from the rendered 2D polar frame,
 * activates the target modality live, and sets a sensible baseline shift for aliasing headroom.
 */
export async function runAutoDopplerTarget(
  target: DopplerTargetId,
  ejectionCine = false,
  forAr = false,
  current = () => true,
  signal?: AbortSignal,
): Promise<AutoDopplerTargetResult> {
  const s0 = useSimStore.getState();
  const snap = {
    caseId: s0.caseId,
    sessionEpoch: s0.sessionEpoch,
    mode: s0.mode,
    frozen: s0.frozen,
  };
  const contextValid = () => {
    const cur = useSimStore.getState();
    return (
      current() && !signal?.aborted && cur.caseId === snap.caseId &&
      cur.sessionEpoch === snap.sessionEpoch &&
      cur.mode === snap.mode &&
      (snap.frozen || !cur.frozen)
    );
  };
  if (s0.presetAnim !== null) {
    const ready = await awaitPresetAnimAndProbeSync(snap, signal);
    if (!ready || !contextValid()) {
      return {
        ok: false,
        target,
        reason: 'no-frame',
        message: 'La adquisición cambió durante la transición de vista.',
      };
    }
  }
  const start = useSimStore.getState();
  const res = await frameBus.request({ kind: 'autoDopplerTarget', target, ejectionCine, forAr }, signal);
  if (!contextValid() || !sameTargetFrame(start, !!signal)) {
    return {
      ok: false,
      target,
      reason: 'no-frame',
      message: 'La adquisición cambió durante el posicionamiento del cursor.',
    };
  }
  if (!res || res.kind !== 'autoDopplerTarget') {
    return {
      ok: false,
      target,
      reason: 'no-frame',
      message: 'El simulador no respondió al intento de posicionar el cursor.',
    };
  }
  if (res.result.ok) {
    const r = res.result;
    const st = useSimStore.getState();
    st.setModality(r.modality, {
      cursorThetaRad: r.thetaRad, gateDepthCm: r.rCm,
      ...(r.probe && { probe: r.probe }),
      ...(r.gateLengthCm !== undefined && { spectral: { gateLengthCm: r.gateLengthCm } }),
    });
    if (r.recommendedBaselineShiftMps !== undefined && isSpectralModality(r.modality)) {
      const after = useSimStore.getState();
      const maxShift = Math.round(after.spectral.scaleMps * 80) / 100;
      const sign = after.spectral.invert ? -1 : 1;
      const shift = Math.max(-maxShift, Math.min(maxShift, sign * r.recommendedBaselineShiftMps)) || 0;
      after.setSpectral({ baselineShiftMps: shift });
    }
  }
  return res.result;
}

export function outflowWarning(failure: AutoTraceBeatFailure, exam: boolean) {
  return exam ? 'La tira no permite medir la envolvente.' : failure.message;
}

/**
 * Freeze the current spectral strip and automatically trace the newest complete systolic beat
 * envelope (LVOT in PW, AV or MR in CW), committing a full protocol measurement.
 */
export async function runAutoSpectralVti(
  measurementId: 'lvot-vti' | 'av-vti' | 'mr-vti' = 'lvot-vti',
  current = () => true,
): Promise<AutoTraceBeatResult> {
  const st = useSimStore.getState();
  const initialHud = useHudStore.getState().hud;
  const acquiredMod = initialHud?.acquisition?.modality ?? st.modality;
  const expectedMod = measurementId === 'lvot-vti' ? 'pw' : 'cw';
  if (acquiredMod !== expectedMod) {
    return {
      ok: false,
      reason: 'wrong-modality',
      message: st.mode === 'exam' ? 'La tira no permite medir la envolvente.' :
        measurementId === 'lvot-vti'
          ? 'Activa Doppler pulsado (PW) sobre el TSVI para calcular el VTI automático.'
          : measurementId === 'mr-vti'
            ? 'Activa Doppler continuo (CW) para medir el VTI y la Vmáx de IM.'
            : 'Activa Doppler continuo (CW) sobre la válvula aórtica para calcular el VTI/Vmáx automático.',
    };
  }
  await freezeAndAwaitStripSync(st);
  const capture = displayedUltrasound()?.frame ?? useHudStore.getState().hud;
  if (!capture?.frozen || capture.acquisition?.modality !== expectedMod ||
      capture.acquisition.caseId !== st.caseId || capture.acquisition.sessionEpoch !== st.sessionEpoch) {
    return { ok: false, reason: 'incomplete-beat', message: 'Espera a que se congele la tira y repite el trazado.' };
  }
  const spec = specFor(measurementId);
  if (measurementId === 'mr-vti' && spec?.maxAngleDeg !== undefined) {
    const angle = phaseFlowAngleDeg(spec, 'cw', capture.gate) ?? capture.gate?.flowAngleDeg;
    if (angle != null && angle > spec.maxAngleDeg) {
      return { ok: false, reason: 'unconfirmed-mitral-regurgitation',
        message: st.mode === 'exam' ? 'Revisa la adquisición y repite la medición.' :
          'El haz está fuera de eje. Realinea el CW con el chorro mitral y repite la adquisición.' };
    }
  }
  const res = await frameBus.request({
    kind: 'autoTraceBeat',
    outflow: measurementId === 'mr-vti' ? 'mitral-regurgitation' : measurementId === 'av-vti' ? 'aortic' : 'lvot',
  });
  if (!res || res.kind !== 'autoTraceBeat') {
    return {
      ok: false,
      reason: 'incomplete-beat',
      message: 'El simulador no respondió al cálculo automático de VTI.',
    };
  }
  const live = useSimStore.getState();
  const hud = displayedUltrasound()?.frame ?? useHudStore.getState().hud;
  if (
    !current() ||
    live.sessionEpoch !== st.sessionEpoch ||
    live.caseId !== st.caseId ||
    live.mode !== st.mode || examClosed(live) ||
    !live.frozen ||
    !hud?.frozen || capture.frameId !== hud.frameId || capture.strip.acquisitionId !== hud.strip.acquisitionId ||
    capture.strip.headTimeS !== hud.strip.headTimeS || capture.strip.width !== hud.strip.width
  ) {
    return {
      ok: false,
      reason: 'incomplete-beat',
      message: 'La adquisición cambió durante el trazado. Repite la medición en la tira actual.',
    };
  }
  if (measurementId === 'lvot-vti' && hud.gate?.pwEjection?.samSite === 'accelerating') {
    return { ok: false, reason: 'accelerating-lvot',
      message: st.mode === 'exam' ? 'La tira no permite medir la envolvente.' :
        'La muestra incluye aceleración subaórtica. Retírala hacia el VI hasta obtener una envolvente de flujo laminar.' };
  }
  if (!res.result.ok) return { ...res.result, message: outflowWarning(res.result, st.mode === 'exam') };
  const traced = res.result;
  const view = res.pwEjectionView ?? hud.view;

  if (hud.strip.kind !== 'spectral') {
    return {
      ok: false,
      reason: 'wrong-modality',
      message: 'No hay una tira espectral visible para registrar el VTI.',
    };
  }
  const strip = hud.strip;
  const modeNow = hud.acquisition?.modality ?? useSimStore.getState().modality;
  const trace = autoVtiGeometry(traced, strip);
  if (!trace) return { ok: false, reason: 'no-flow', message: 'Sin señal medible.' };
  const { geometry } = trace;
  const stateNow = useSimStore.getState();
  const baseId = Date.now().toString(36);
  const nowIso = new Date().toISOString();
  const autoVtiId = `m${baseId}${Math.floor(Math.random() * 1e4)}`;
  stateNow.addMeasurement({
    id: autoVtiId,
    kind: 'vti',
    label: spec ? spec.label : 'VTI auto',
    measurementId: spec ? spec.id : null,
    technique: evaluateCapture(
      spec,
      res.pwEjectionView ? { ...hud, view } : hud,
      modeNow,
      hud.acquisition?.phaseMarks ?? stateNow.phaseMarks,
      { userAssisted: true },
    ),
    value: traced.vtiCm,
    units: 'cm',
    modality: modeNow,
    ...trace,
    captureStrip: { ...strip },
    acquisition: hud.acquisition,
    beatIndex: traced.beatIndex,
    rrS: hud.rrS,
    derived: {
      vmaxMps: traced.vmaxMps,
      meanGradientMmHg: traced.meanGradientMmHg,
      peakGradientMmHg: traced.peakGradientMmHg,
    },
    frameId: hud.frameId,
    phase: hud.phase,
    timeS: hud.timeS,
    sourceViewId: view?.bestViewId ?? null,
    viewScore: view?.score ?? null,
    imageQualityScore: hud.view ? Math.round(hud.view.components.gain * 100) : null,
    userAssisted: true,
    referenceGuidelineIds: spec ? spec.referenceIds : ['ase-tte-2019'],
    createdAt: nowIso,
  });

  // Keep the editable CW peak on the exact beat and envelope used for VTI.
  if (modeNow === 'cw' && geometry.length > 0) {
    const peakPt = geometry[envelopePeakIndex(traced.velocitiesMps)]!;
    const vmaxSpec = specFor(measurementId === 'mr-vti' ? 'mr-vmax' : 'av-vmax')!;
    stateNow.addMeasurement({
      id: `m${baseId}v${Math.floor(Math.random() * 1e3)}`,
      kind: 'velocity',
      label: vmaxSpec.label,
      measurementId: vmaxSpec.id,
      technique: evaluateCapture(
        vmaxSpec,
        hud,
        modeNow,
        hud.acquisition?.phaseMarks ?? stateNow.phaseMarks,
        { userAssisted: true },
      ),
      value: traced.vmaxMps,
      units: 'm/s',
      modality: modeNow,
      autoVtiId,
      geometry: [peakPt],
      captureStrip: { ...strip },
      acquisition: hud.acquisition,
      beatIndex: traced.beatIndex,
      rrS: hud.rrS,
      derived: { gradientMmHg: traced.peakGradientMmHg },
      frameId: hud.frameId,
      phase: hud.phase,
      timeS: hud.timeS,
      sourceViewId: hud.view?.bestViewId ?? null,
      viewScore: hud.view?.score ?? null,
      imageQualityScore: hud.view ? Math.round(hud.view.components.gain * 100) : null,
      userAssisted: true,
      referenceGuidelineIds: vmaxSpec.referenceIds,
      createdAt: nowIso,
    });
  }
  return traced;
}

/**
 * Freeze the active Doppler or M-mode strip and automatically measure Mitral E/A/TD, TDI e′,
 * TR Vmax, or M-mode TAPSE purely from the rendered strip signal, committing drag-editable
 * protocol measurements with full technique evaluation.
 */
export async function runAutoStripMeasure(
  target: AutoStripMeasureTarget,
  opts?: { tdiSite?: 'septal' | 'lateral'; trComparison?: Measurement['trComparison']; lvotSurvey?: Measurement['lvotSurvey']; current?: () => boolean },
): Promise<AutoStripMeasureResult> {
  const st = useSimStore.getState();
  const initialHud = useHudStore.getState().hud;
  const acquiredMod = initialHud?.acquisition?.modality ?? st.modality;
  const modOk =
    target === 'tapse'
      ? acquiredMod === 'm-mode' || acquiredMod === 'cmm'
      : target === 'tdi-e-prime' || target === 'rv-s-prime'
        ? acquiredMod === 'tdi'
        : target === 'mitral-mean-gradient' || target === 'tr-vmax' || target === 'ar-pht' || target === 'lvot-peak-velocity'
          ? acquiredMod === 'cw'
          : target === 'rvot-at'
            ? acquiredMod === 'pw'
            : acquiredMod === 'pw' || acquiredMod === 'cw';
  if (!modOk) {
    return {
      ok: false,
      target,
      reason: 'wrong-modality',
      message:
        target === 'tapse'
          ? 'Activa Modo M sobre el anillo tricuspídeo lateral para medir TAPSE automáticamente.'
          : target === 'tdi-e-prime'
            ? 'Activa Doppler tisular (TDI) sobre el anillo mitral para medir e′ automáticamente.'
            : target === 'rv-s-prime'
              ? 'Activa Doppler tisular (TDI) sobre el anillo tricuspídeo lateral para medir S′ VD.'
              : target === 'mitral-mean-gradient' ? 'Adquiere el llenado mitral en CW.'
              : target === 'lvot-peak-velocity' ? 'Activa CW y alinea el haz con el TSVI en A5C o A3C.'
              : target === 'tr-vmax'
                ? 'Activa Doppler continuo (CW) sobre la válvula tricúspide para medir Vmax IT.'
                : target === 'ar-pht'
                  ? 'Activa Doppler continuo (CW) sobre el chorro de IAo (A5C/A3C) para medir Vmax y PHT.'
                  : target === 'mitral-pht'
                    ? 'Activa Doppler continuo (CW) sobre el llenado mitral para medir PHT y gradiente medio.'
                    : target === 'rvot-at'
                      ? 'Activa Doppler pulsado (PW) en el TSVD / válvula pulmonar para medir el TAc pulmonar.'
                      : 'Activa Doppler pulsado (PW) sobre las puntas mitrales para medir E / A / TD.',
    };
  }

  const blindExam = !modePolicy(st.mode).showViewFeedback;
  if (
    !blindExam &&
    target === 'lvot-peak-velocity' &&
    !opts?.lvotSurvey &&
    !['a5c', 'a3c'].includes(initialHud?.view?.bestViewId ?? '')
  ) {
    return {
      ok: false,
      target,
      reason: 'no-signal',
      message: 'Gradiente del TSVI no estimable. Adquiere un CW subaórtico desde A5C o A3C.',
    };
  }

  await freezeAndAwaitStripSync(st);

  const capture = useHudStore.getState().hud;
  if (!capture?.frozen || !useSimStore.getState().frozen || capture.acquisition?.modality !== acquiredMod ||
      capture.acquisition.caseId !== st.caseId || capture.acquisition.sessionEpoch !== st.sessionEpoch ||
      capture.acquisition.stripAcquisitionId !== capture.strip.acquisitionId || (opts?.current && !opts.current()))
    return { ok: false, target, reason: 'incomplete-beat', message: 'La adquisición cambió al congelar la tira.' };
  const res = await frameBus.request({ kind: 'autoMeasureStrip', target, checkScale:true });
  if (!res || res.kind !== 'autoMeasureStrip') {
    return {
      ok: false,
      target,
      reason: 'incomplete-beat',
      message: 'El simulador no respondió a la medición automática de la tira.',
    };
  }
  if (!res.result.ok) {
    if (blindExam && target === 'mitral-mean-gradient') return { ...res.result, message: 'La tira no permite medir la envolvente.' };
    if (blindExam && res.result.reason === 'aortic-regurgitation') {
      return {
        ...res.result,
        message: 'Señal diastólica interferida por otro flujo; recoloca el volumen de muestra y repite.',
      };
    }
    if (blindExam && res.result.reason === 'mixed-lvot') {
      return {
        ...res.result,
        message: 'Señal sistólica interferida por otro flujo; revisa la alineación del haz y repite.',
      };
    }
    return res.result;
  }
  const hud = useHudStore.getState().hud;
  const live = useSimStore.getState();
  if (live.sessionEpoch !== st.sessionEpoch || live.caseId !== st.caseId || live.mode !== st.mode || examClosed(live) ||
      !live.frozen || !hud?.frozen || hud.frameId !== capture.frameId ||
      hud.strip.acquisitionId !== capture.strip.acquisitionId || hud.strip.headTimeS !== capture.strip.headTimeS ||
      (opts?.current && !opts.current()) ||
      (initialHud?.acquisition && hud.acquisition?.stripAcquisitionId !== initialHud.acquisition.stripAcquisitionId)) {
    return {ok:false, target, reason:'incomplete-beat', message:'La adquisición cambió durante la medición.'};
  }

  const expectedKind = target === 'tapse' ? 'm-mode' : 'spectral';
  if (!hud || hud.strip.kind !== expectedKind) {
    return {
      ok: false,
      target,
      reason: 'wrong-modality',
      message: 'No hay una tira compatible visible para registrar la medición.',
    };
  }

  const strip = hud.strip;
  const stateNow = useSimStore.getState();
  const modeNow = hud.acquisition?.modality ?? stateNow.modality;
  const pm = hud.acquisition?.phaseMarks ?? stateNow.phaseMarks;
  const baseId = Date.now().toString(36);
  const nowIso = new Date().toISOString();

  const pushRecord = (
    suffix: string,
    specId: string,
    kind: Measurement['kind'],
    value: number,
    units: string,
    geometry: { x: number; y: number }[],
    beatIndex: number,
    derived?: Record<string, number>,
    trace?: Pick<Measurement, 'editKnots' | 'originalEnvelope'>,
  ) => {
    const spec = specFor(specId);
    stateNow.addMeasurement({
      id: `m${baseId}${suffix}${Math.floor(Math.random() * 1e3)}`,
      kind,
      label: spec ? spec.label : specId,
      measurementId: spec ? spec.id : specId,
      technique: evaluateCapture(spec, hud, modeNow, pm, { userAssisted: true, verifiedTrEnvelope: target === 'tr-vmax', verifiedMitralEnvelope: target === 'mitral-mean-gradient', verifiedLvotEnvelope: target === 'lvot-peak-velocity', lvotView: opts?.lvotSurvey?.view }),
      value,
      units,
      modality: modeNow,
      geometry,
      ...trace,
      captureStrip: { ...strip },
      acquisition: hud.acquisition,
      beatIndex,
      rrS: out.target === 'mitral-mean-gradient' ? out.rrS : hud.rrS,
      ...(out.target === 'mitral-mean-gradient' ? { mitralCwRhythm: loadCaseById(stateNow.caseId).rhythm.type } : {}),
      ...(derived ? { derived } : {}),
      ...(target === 'lvot-peak-velocity' && opts?.lvotSurvey ? {lvotSurvey:opts.lvotSurvey} : {}),
      ...(target === 'tr-vmax' && opts?.trComparison ? {trComparison:opts.trComparison} : {}),
      frameId: hud.frameId,
      phase: hud.phase,
      timeS: hud.timeS,
      sourceViewId: opts?.lvotSurvey?.view ?? hud.view?.bestViewId ?? null,
      viewScore: hud.view?.score ?? null,
      imageQualityScore: hud.view ? Math.round(hud.view.components.gain * 100) : null,
      userAssisted: true,
      referenceGuidelineIds: spec ? spec.referenceIds : ['ase-tte-2019'],
      createdAt: nowIso,
    });
  };

  const out = res.result;
  if (out.target === 'mitral-inflow') {
    const ePt = { x: strip.x + out.e.xPx, y: stripYForValue(out.e.velocityMps, strip) };
    const eAbs = Math.abs(out.e.velocityMps);
    pushRecord('e', 'mitral-e', 'velocity', eAbs, 'm/s', [ePt], out.beatIndex, {
      gradientMmHg: 4 * eAbs * eAbs,
    });
    if (out.a) {
      const aPt = { x: strip.x + out.a.xPx, y: stripYForValue(out.a.velocityMps, strip) };
      const aAbs = Math.abs(out.a.velocityMps);
      pushRecord('a', 'mitral-a', 'velocity', aAbs, 'm/s', [aPt], out.beatIndex, {
        gradientMmHg: 4 * aAbs * aAbs,
      });
    }
    if (out.dt) {
      const p0 = { x: strip.x + out.dt.peakXPx, y: stripYForValue(out.dt.peakVelocityMps, strip) };
      const p1 = { x: strip.x + out.dt.slopeXPx, y: stripYForValue(out.dt.slopeVelocityMps, strip) };
      const dtCalc = computeDecelerationTime(p0, p1, strip);
      if (dtCalc) {
        pushRecord(
          'dt',
          'mitral-dt',
          'time',
          dtCalc.dtMs,
          'ms',
          [p0, p1, dtCalc.intercept],
          out.beatIndex,
          { peakMps: dtCalc.peakMps },
        );
      }
    }
    return out;
  }

  if (out.target === 'tdi-e-prime') {
    const site = opts?.tdiSite ?? 'septal';
    const specId = site === 'lateral' ? 'e-prime-lateral' : 'e-prime-septal';
    const pt = { x: strip.x + out.ePrime.xPx, y: stripYForValue(out.ePrime.velocityMps, strip) };
    const vMps = Math.abs(out.ePrime.velocityMps);
    pushRecord('ep', specId, 'velocity', vMps * 100, 'cm/s', [pt], out.beatIndex);
    return out;
  }

  if (out.target === 'rv-s-prime') {
    const pt = { x: strip.x + out.sPrime.xPx, y: stripYForValue(out.sPrime.velocityMps, strip) };
    const vMps = Math.abs(out.sPrime.velocityMps);
    pushRecord('sp', 'rv-s-prime', 'velocity', vMps * 100, 'cm/s', [pt], out.beatIndex);
    return out;
  }

  if (out.target === 'rvot-at') {
    const yPeak = stripYForValue(out.peakVelocityMps, strip);
    const yBase = stripYForValue(0, strip);
    const p0 = { x: strip.x + out.onsetXPx, y: yBase };
    const p1 = { x: strip.x + out.peakXPx, y: yPeak };
    pushRecord('at', 'rvot-acceleration-time', 'time', out.atMs, 'ms', [p0, p1], out.beatIndex, {
      vmaxMps: Math.abs(out.peakVelocityMps),
      vtiCm: out.vtiCm,
    });
    return out;
  }

  if (out.target === 'lvot-peak-velocity') {
    const pt = { x: strip.x + out.vmax.xPx, y: stripYForValue(out.vmax.velocityMps, strip) };
    pushRecord(
      'lvot',
      out.target,
      'velocity',
      Math.abs(out.vmax.velocityMps),
      'm/s',
      [pt],
      out.beatIndex,
      {
        peakGradientMmHg: out.vmax.peakGradientMmHg,
        peakEjectionFraction: out.peakFraction,
      },
    );
    return out;
  }

  if (out.target === 'tr-vmax') {
    const pt = { x: strip.x + out.vmax.xPx, y: stripYForValue(out.vmax.velocityMps, strip) };
    const vMps = Math.abs(out.vmax.velocityMps);
    pushRecord('tr', 'tr-vmax', 'velocity', vMps, 'm/s', [pt], out.beatIndex, {
      gradientMmHg: out.vmax.peakGradientMmHg,
    });
    return out;
  }

  if (out.target === 'ar-pht') {
    const vPt = { x: strip.x + out.vmax.xPx, y: stripYForValue(out.vmax.velocityMps, strip) };
    const vMps = Math.abs(out.vmax.velocityMps);
    pushRecord('arv', 'ar-vmax', 'velocity', vMps, 'm/s', [vPt], out.beatIndex, {
      gradientMmHg: out.vmax.peakGradientMmHg,
    });
    if (out.pht) {
      const p0 = { x: strip.x + out.pht.peakXPx, y: stripYForValue(out.pht.peakVelocityMps, strip) };
      const p1 = { x: strip.x + out.pht.slopeXPx, y: stripYForValue(out.pht.slopeVelocityMps, strip) };
      const dtCalc = computeDecelerationTime(p0, p1, strip);
      if (dtCalc) {
        pushRecord(
          'arp',
          'ar-pht',
          'time',
          out.pht.phtMs,
          'ms',
          [p0, p1, dtCalc.intercept],
          out.beatIndex,
          { dtMs: dtCalc.dtMs, peakMps: dtCalc.peakMps },
        );
      }
    }
    return out;
  }

  if (out.target === 'mitral-mean-gradient') {
    const trace = autoVtiGeometry(out, strip, true);
    if (!trace) return { ok: false, target, reason: 'no-signal', message: 'Sin señal medible.' };
    const vmaxMps = Math.abs(out.velocitiesMps[envelopePeakIndex(out.velocitiesMps)]!);
    pushRecord('mv', 'mitral-vti', 'vti', out.vtiCm, 'cm', trace.geometry, out.beatIndex,
      {meanGradientMmHg: out.meanGradientMmHg, fillingTimeS: out.fillingTimeS, vmaxMps,
        peakGradientMmHg: 4 * vmaxMps ** 2}, trace);
    return out;
  }

  if (out.target === 'mitral-pht') {
    const line = out.pht && {
      p0: { x: strip.x + out.pht.peakXPx, y: stripYForValue(out.pht.peakVelocityMps, strip) },
      p1: { x: strip.x + out.pht.slopeXPx, y: stripYForValue(out.pht.slopeVelocityMps, strip) },
    };
    const dtCalc = line && computeDecelerationTime(line.p0, line.p1, strip);
    const phtMs = dtCalc ? dtCalc.dtMs * 0.29 : 0;
    // Hatle's 220/PHT describes a stenotic orifice only. On CW the MS case read PHT 193-202 ms and a mean gradient of
    // 10.1 mmHg; a normal valve 47-52 ms and 0.7 mmHg, HFrEF 65-68 ms and 1.4 mmHg (AVM 3.2-4.7 cm², meaningless).
    // The learner's own measurements decide, never the model's.
    if (phtMs < 100 && !((out.meanGradientMmHg ?? 0) >= 5))
      return { ok: false, target, reason: 'no-signal', message: 'Sin estenosis mitral: el PHT no se aplica.' };
    // E is an A4C measurement; from A3C the same diastole gives only the PHT. The exam does not name the view, so there
    // E is always recorded and its view is judged at «Corregir», like any capture there
    if (!modePolicy(useSimStore.getState().mode).showViewFeedback || hud.view?.bestViewId === 'a4c') {
      const eAbs = Math.abs(out.e.velocityMps);
      const ePt = { x: strip.x + out.e.xPx, y: stripYForValue(out.e.velocityMps, strip) };
      pushRecord('e', 'mitral-e', 'velocity', eAbs, 'm/s', [ePt], out.beatIndex, { gradientMmHg: 4 * eAbs * eAbs });
    }
    if (line && dtCalc) {
      // When the editable trace owns this beat's gradient, don't cache a
      // second copy on its PHT slope that could disagree after a knot edit.
      const hasTrace = stateNow.measurements.some(m => m.measurementId === 'mitral-vti' &&
        m.editKnots && m.beatIndex === out.beatIndex && m.captureStrip?.acquisitionId === strip.acquisitionId &&
        m.frameId === hud.frameId);
      pushRecord(
        'mp',
        'mitral-pht',
        'time',
        phtMs,
        'ms',
        [line.p0, line.p1, dtCalc.intercept],
        out.beatIndex,
        {
          dtMs: dtCalc.dtMs,
          mvaCm2: 220 / Math.max(1, phtMs),
          ...(!hasTrace && out.meanGradientMmHg !== undefined ? {meanGradientMmHg: out.meanGradientMmHg} : {}),
        },
      );
    }
    return out;
  }

  // target === 'tapse'
  const edPt = { x: strip.x + out.ed.xPx, y: stripYForValue(out.ed.depthCm, strip) };
  const esPt = { x: strip.x + out.es.xPx, y: stripYForValue(out.es.depthCm, strip) };
  pushRecord('tp', 'tapse', 'linear', out.tapseCm, 'cm', [edPt, esPt], out.beatIndex);
  return out;
}
