import { examClosed, modePolicy } from '@/app/modePolicy';
import { useHudStore, useSimStore } from '@/app/store';
import { fractionalAreaChange, fractionalShorteningPct } from '@/clinical/formulas';
import { measuredRightAtrialPressure } from '@/education/report';
import { rvVolumeStudy } from '@/education/rvVolumeStudy';
import { lvSimpsonStudy } from '@/education/simpsonStudy';
import type { SimOutput } from '@/simulator/core/protocol';
import { inPhaseWindow, type PhaseMarks } from '@/simulator/measurements/phaseWindow';
import type { MeasurementSpec } from '@/simulator/measurements/protocol';
import { sameAcquisitionStudy } from '@/simulator/measurements/acquisitionPose';
import type { Measurement } from '@/simulator/measurements/types';
import { useEffect, useState } from 'react';
import { useShallow } from 'zustand/shallow';
import { isTimeInCineWindow } from './console/measureContext';
import { runGuidedAutoMeasure, useAutoMeasureProgress } from './display/autoMeasureOrchestrator';

export interface ActiveChamberPhasePair {
  chamber: 'lv' | 'rv';
  missingPlane?: 'a2c' | 'a4c';
  viewLabel: string | null;
  ed: Measurement;
  es: Measurement;
  edLabel: string;
  esLabel: string;
  kpiLabel: string;
  activePhase: 'ed' | 'es' | null;
}

export interface FrozenPhaseStop {
  key: 'ed' | 'mid' | 'es' | 'la' | 'exp' | 'insp';
  label: string;
  valueLabel: string;
  frameId: number;
  jumpTarget: 'ed' | 'es';
  tip: string;
  active: boolean;
  measurementIds: string[];
}

export interface ActiveFrozenPhaseGroup {
  kind: 'lv' | 'rv' | 'plax' | 'ivc';
  missingPlane?: 'a2c' | 'a4c';
  title: string;
  stops: FrozenPhaseStop[];
  kpiLabel: string;
  allMeasurementIds: string[];
  latestCreatedAt: string;
}

const PLAX_ED_IDS = new Set(['ivsd', 'lv-edd', 'lvpwd', 'aortic-root']);
const PLAX_MID_IDS = new Set(['lvot-diameter']);
const PLAX_ES_IDS = new Set(['lv-esd', 'la-ap']);
const RV_ED_DIMENSIONS = new Set(['rv-basal', 'rv-mid', 'rv-long']);

function isMeasurementInCurrentCine(m: Measurement, hud: SimOutput): boolean {
  return (
    Boolean(m.captureSector) &&
    m.frameId > 0 &&
    sameAcquisitionStudy(m.acquisition, hud.acquisition) &&
    (hud.frameId === m.frameId || isTimeInCineWindow(m.timeS, hud.cineWindow))
  );
}

/** Graded in a window of their own (the frames before a valve opens), not the one TD/TS jumps into. */
const OWN_PHASE_WINDOW = new Set(['la-volume', 'la-ap', 'ra-area']);

/**
 * The cine button (TD or TS) whose jump brings the frozen frame into the phase the armed measurement is graded in, while
 * the frame is outside it: a static cue, the learner still chooses to go there. Null once inside, for a spec with no TD/TS
 * phase, on a strip (M-mode is measured by column), while the cine plays (it would flash once a beat) and in the exam,
 * which grades no technique on screen.
 */
export function phaseButtonCue(
  spec: Pick<MeasurementSpec, 'id' | 'phase'> | undefined,
  frame: { phase: number; modality: string; marks: PhaseMarks | null | undefined; playing?: boolean },
  showViewFeedback: boolean,
): 'ed' | 'es' | null {
  if (!showViewFeedback || frame.playing || !spec || !frame.marks || OWN_PHASE_WINDOW.has(spec.id)) return null;
  if (spec.phase !== 'ed' && spec.phase !== 'es') return null;
  if (frame.modality !== '2d' && frame.modality !== 'color') return null;
  return inPhaseWindow(spec.phase, frame.phase, frame.marks) === false ? spec.phase : null;
}

/**
 * Pure selector that identifies an ED + ES chamber trace pair (LV Simpson A4C/A2C or RV 2D)
 * whose frames live inside the currently frozen 2D/Color cine window so the user can toggle
 * between end-diastole (TD) and end-systole (TS) in 1 click directly on the frozen image.
 */
export function activeChamberPhasePair(
  measurements: readonly Measurement[],
  hud: SimOutput | null,
  showViewFeedback: boolean,
): ActiveChamberPhasePair | null {
  if (!hud || !hud.frozen || hud.cineLength < 2) return null;
  const mod = hud.acquisition?.modality;
  if (mod !== '2d' && mod !== 'color') return null;

  const candidates: ActiveChamberPhasePair[] = [];
  const studyMeasurements = measurements.filter((m) =>
    sameAcquisitionStudy(m.acquisition, hud.acquisition),
  );

  const lv = lvSimpsonStudy(studyMeasurements);
  for (const view of ['a4c', 'a2c'] as const) {
    const plane = lv[view];
    if (!plane) continue;
    if (!isMeasurementInCurrentCine(plane.ed, hud) || !isMeasurementInCurrentCine(plane.es, hud)) {
      continue;
    }
    const onPlaneFrame = hud.frameId === plane.ed.frameId || hud.frameId === plane.es.frameId;
    if (!onPlaneFrame && hud.view?.bestViewId && hud.view.bestViewId !== view) continue;
    const otherView = view === 'a4c' ? 'a2c' : 'a4c';
    candidates.push({
      chamber: 'lv',
      missingPlane: showViewFeedback && !lv[otherView] ? otherView : undefined,
      viewLabel: showViewFeedback ? `Simpson ${view.toUpperCase()}` : 'Simpson VI',
      ed: plane.ed,
      es: plane.es,
      edLabel: `VTD ${plane.ed.value.toFixed(0)} mL`,
      esLabel: `VTS ${plane.es.value.toFixed(0)} mL`,
      kpiLabel: `FEVI ${plane.efPct.toFixed(0)}%`,
      activePhase:
        hud.frameId === plane.ed.frameId
          ? 'ed'
          : hud.frameId === plane.es.frameId
            ? 'es'
            : null,
    });
  }

  const rv = rvVolumeStudy(studyMeasurements);
  if (
    rv.pair &&
    isMeasurementInCurrentCine(rv.pair.ed, hud) &&
    isMeasurementInCurrentCine(rv.pair.es, hud)
  ) {
    const { ed, es } = rv.pair;
    const onRvFrame = hud.frameId === ed.frameId || hud.frameId === es.frameId;
    const rvViewOk =
      !hud.view?.bestViewId ||
      hud.view.bestViewId === 'rv-focused' ||
      hud.view.bestViewId === 'a4c';
    if (onRvFrame || rvViewOk) {
      const edArea = ed.derived?.areaCm2;
      const esArea = es.derived?.areaCm2;
      const fac =
        edArea !== undefined && esArea !== undefined && edArea > 0
          ? fractionalAreaChange(edArea, esArea)
          : null;
      const ef = ed.value > 0 ? ((ed.value - es.value) / ed.value) * 100 : null;
      candidates.push({
        chamber: 'rv',
        viewLabel: 'VD 2D',
        ed,
        es,
        edLabel: edArea !== undefined ? `${edArea.toFixed(1)} cm²` : `${ed.value.toFixed(0)} mL`,
        esLabel: esArea !== undefined ? `${esArea.toFixed(1)} cm²` : `${es.value.toFixed(0)} mL`,
        kpiLabel:
          fac !== null
            ? `CAF ${fac.toFixed(0)}%`
            : ef !== null
              ? `FEVD ${ef.toFixed(0)}%`
              : '',
        activePhase:
          hud.frameId === ed.frameId ? 'ed' : hud.frameId === es.frameId ? 'es' : null,
      });
    }
  }

  if (candidates.length === 0) return null;
  const onFrame = candidates.find((c) => c.activePhase !== null);
  if (onFrame) return onFrame;
  return candidates.sort((a, b) => (a.ed.createdAt < b.ed.createdAt ? 1 : -1))[0]!;
}

/**
 * Unified pure selector for any multi-phase measurement group living in the currently frozen
 * 2D/Color cine loop: LV Simpson (TD/TS), RV 2D (TD/TS), PLAX 2D (TD/TSVI/TS), and IVC (Esp/Insp).
 */
export function activeFrozenPhaseGroup(
  measurements: readonly Measurement[],
  hud: SimOutput | null,
  showViewFeedback: boolean,
): ActiveFrozenPhaseGroup | null {
  if (!hud || !hud.frozen || hud.cineLength < 2) return null;
  const mod = hud.acquisition?.modality;
  if (mod !== '2d' && mod !== 'color') return null;

  const groups: ActiveFrozenPhaseGroup[] = [];

  // 1. LV Simpson & RV 2D
  const chamberPair = activeChamberPhasePair(measurements, hud, showViewFeedback);
  if (chamberPair) {
    const rvDimensionIds =
      chamberPair.chamber === 'rv'
        ? measurements
            .filter(
              (m) =>
                m.measurementId && RV_ED_DIMENSIONS.has(m.measurementId) &&
                m.frameId === chamberPair.ed.frameId &&
                isMeasurementInCurrentCine(m, hud),
            )
            .map((m) => m.id)
        : [];
    const edMeasurementIds = [chamberPair.ed.id, ...rvDimensionIds];
    groups.push({
      kind: chamberPair.chamber,
      missingPlane: chamberPair.missingPlane,
      title: chamberPair.viewLabel ?? (chamberPair.chamber === 'lv' ? 'Simpson VI' : 'VD 2D'),
      stops: [
        {
          key: 'ed',
          label: 'Telediástole',
          valueLabel: chamberPair.edLabel,
          frameId: chamberPair.ed.frameId,
          jumpTarget: 'ed',
          tip: 'Mostrar contorno y medida telediastólica (TD)',
          active: chamberPair.activePhase === 'ed',
          measurementIds: edMeasurementIds,
        },
        {
          key: 'es',
          label: 'Telesístole',
          valueLabel: chamberPair.esLabel,
          frameId: chamberPair.es.frameId,
          jumpTarget: 'es',
          tip: 'Mostrar contorno y medida telesistólica (TS)',
          active: chamberPair.activePhase === 'es',
          measurementIds: [chamberPair.es.id],
        },
      ],
      kpiLabel: chamberPair.kpiLabel,
      allMeasurementIds: [...edMeasurementIds, chamberPair.es.id],
      latestCreatedAt:
        chamberPair.es.createdAt > chamberPair.ed.createdAt
          ? chamberPair.es.createdAt
          : chamberPair.ed.createdAt,
    });
  }

  // 2. PLAX 2D (TD · TSVI · TS)
  const inCinePlax = measurements.filter(
    (m) =>
      m.measurementId &&
      (PLAX_ED_IDS.has(m.measurementId) ||
        PLAX_MID_IDS.has(m.measurementId) ||
        PLAX_ES_IDS.has(m.measurementId)) &&
      isMeasurementInCurrentCine(m, hud),
  );
  if (inCinePlax.length > 0) {
    const latestOf = (id: string) => {
      for (let i = inCinePlax.length - 1; i >= 0; i--) {
        if (inCinePlax[i]!.measurementId === id) return inCinePlax[i]!;
      }
      return undefined;
    };
    const edRows = inCinePlax.filter((m) => m.measurementId && PLAX_ED_IDS.has(m.measurementId));
    const midRows = inCinePlax.filter((m) => m.measurementId && PLAX_MID_IDS.has(m.measurementId));
    const esRows = inCinePlax.filter((m) => m.measurementId && PLAX_ES_IDS.has(m.measurementId));

    const lvedd = latestOf('lv-edd');
    const ivsd = latestOf('ivsd');
    const lvot = latestOf('lvot-diameter');
    const lvesd = latestOf('lv-esd');
    const laAp = latestOf('la-ap');

    const stops: FrozenPhaseStop[] = [];
    const edAnchor = lvedd ?? edRows[edRows.length - 1];
    if (edAnchor) {
      const edFrameRows = edRows.filter((m) => m.frameId === edAnchor.frameId);
      stops.push({
        key: 'ed',
        label: 'TD',
        valueLabel: lvedd
          ? `DTD ${lvedd.value.toFixed(1)} cm`
          : ivsd
            ? `SIV ${ivsd.value.toFixed(2)} cm`
            : `${edAnchor.value.toFixed(1)} cm`,
        frameId: edAnchor.frameId,
        jumpTarget: 'ed',
        tip: 'Mostrar calibres telediastólicos (SIVd, DTDVI, PPd, Ao)',
        active: hud.frameId === edAnchor.frameId,
        measurementIds: edFrameRows.map((m) => m.id),
      });
    }
    const midAnchor = lvot ?? midRows[midRows.length - 1];
    if (midAnchor) {
      const midFrameRows = midRows.filter((m) => m.frameId === midAnchor.frameId);
      stops.push({
        key: 'mid',
        label: 'TSVI',
        valueLabel: `${midAnchor.value.toFixed(2)} cm`,
        frameId: midAnchor.frameId,
        jumpTarget: 'ed',
        tip: 'Mostrar diámetro del TSVI en mesosístole',
        active: hud.frameId === midAnchor.frameId,
        measurementIds: midFrameRows.map((m) => m.id),
      });
    }
    const esAnchor = lvesd ?? laAp ?? esRows[esRows.length - 1];
    const separateLa = laAp && lvesd && laAp.frameId !== lvesd.frameId;
    if (esAnchor) {
      const esFrameRows = esRows.filter((m) => m.frameId === esAnchor.frameId);
      stops.push({
        key: 'es',
        label: 'TS',
        valueLabel: lvesd
          ? `DTS ${lvesd.value.toFixed(1)} cm`
          : laAp
            ? `AI ${laAp.value.toFixed(1)} cm`
            : `${esAnchor.value.toFixed(1)} cm`,
        frameId: esAnchor.frameId,
        jumpTarget: 'es',
        tip: separateLa ? 'Mostrar DTSVI en la cavidad mínima' : 'Mostrar calibres telesistólicos',
        active: hud.frameId === esAnchor.frameId,
        measurementIds: esFrameRows.map((m) => m.id),
      });
    }

    if (separateLa) {
      stops.push({
        key: 'la',
        label: 'AI',
        valueLabel: `${laAp.value.toFixed(1)} cm`,
        frameId: laAp.frameId,
        jumpTarget: 'es',
        tip: 'Mostrar diámetro de la AI justo antes de la apertura mitral',
        active: hud.frameId === laAp.frameId,
        measurementIds: [laAp.id],
      });
    }

    const distinctFrames = new Set(stops.map((st) => st.frameId));
    const onPlaxFrame = stops.some((st) => st.active);
    const plaxViewOk = !hud.view?.bestViewId || hud.view.bestViewId === 'plax';
    if (distinctFrames.size >= 2 && (onPlaxFrame || plaxViewOk)) {
      const fs =
        lvedd && lvesd && lvedd.value > 0
          ? fractionalShorteningPct(lvedd.value, lvesd.value)
          : null;
      const latestCreatedAt = inCinePlax.reduce(
        (acc, m) => (m.createdAt > acc ? m.createdAt : acc),
        '',
      );
      groups.push({
        kind: 'plax',
        title: showViewFeedback ? 'PLAX' : 'Dimensiones VI',
        stops,
        kpiLabel: fs !== null ? `FA ${fs.toFixed(0)}%` : '',
        allMeasurementIds: inCinePlax.map((m) => m.id),
        latestCreatedAt,
      });
    }
  }

  // 3. IVC 2D (Espiración · Inspiración)
  let ivcExp: Measurement | undefined;
  let ivcInsp: Measurement | undefined;
  for (let i = measurements.length - 1; i >= 0; i--) {
    const m = measurements[i]!;
    if (!ivcExp && m.measurementId === 'ivc-diameter' && isMeasurementInCurrentCine(m, hud)) {
      ivcExp = m;
    } else if (
      !ivcInsp &&
      m.measurementId === 'ivc-diameter-inspiration' &&
      isMeasurementInCurrentCine(m, hud)
    ) {
      ivcInsp = m;
    }
    if (ivcExp && ivcInsp) break;
  }
  if (ivcExp && ivcInsp) {
    const onIvcFrame = hud.frameId === ivcExp.frameId || hud.frameId === ivcInsp.frameId;
    const ivcViewOk =
      !hud.view?.bestViewId ||
      hud.view.bestViewId === 'subcostal-ivc' ||
      hud.view.bestViewId === 'subcostal-4c';
    if (onIvcFrame || ivcViewOk) {
      const collapsePct =
        ivcExp.value > 0 ? Math.max(0, ((ivcExp.value - ivcInsp.value) / ivcExp.value) * 100) : null;
      const rap = measuredRightAtrialPressure(measurements, ivcExp.acquisition);
      const kpiParts = [
        collapsePct !== null ? `Colapso ${collapsePct.toFixed(0)}%` : null,
        rap ? `PAD ${rap.rapMmHg} mmHg` : null,
      ].filter(Boolean);
      groups.push({
        kind: 'ivc',
        title: showViewFeedback ? 'VCI' : 'Vena cava',
        stops: [
          {
            key: 'exp',
            label: 'Esp',
            valueLabel: `${ivcExp.value.toFixed(2)} cm`,
            frameId: ivcExp.frameId,
            jumpTarget: 'ed',
            tip: 'Mostrar diámetro de la VCI en espiración',
            active: hud.frameId === ivcExp.frameId,
            measurementIds: [ivcExp.id],
          },
          {
            key: 'insp',
            label: 'Insp',
            valueLabel: `${ivcInsp.value.toFixed(2)} cm`,
            frameId: ivcInsp.frameId,
            jumpTarget: 'ed',
            tip: 'Mostrar diámetro de la VCI en inspiración',
            active: hud.frameId === ivcInsp.frameId,
            measurementIds: [ivcInsp.id],
          },
        ],
        kpiLabel: kpiParts.join(' · '),
        allMeasurementIds: [ivcExp.id, ivcInsp.id],
        latestCreatedAt:
          ivcInsp.createdAt > ivcExp.createdAt ? ivcInsp.createdAt : ivcExp.createdAt,
      });
    }
  }

  if (groups.length === 0) return null;
  const activeGroup = groups.find((g) => g.stops.some((st) => st.active));
  if (activeGroup) return activeGroup;
  return groups.sort((a, b) => (a.latestCreatedAt < b.latestCreatedAt ? 1 : -1))[0]!;
}

/**
 * Contextual always-visible phase switcher floating over a frozen 2D image whenever a multi-phase
 * study (LV Simpson A4C/A2C, RV 2D, PLAX TD/TSVI/TS, or IVC Esp/Insp) lives in the active cine,
 * letting the user inspect each phase in 1 click or discard the active group directly on-canvas.
 */
export function ChamberPhaseBar() {
  const s = useSimStore(
    useShallow((st) => ({
      frozen: st.frozen,
      activeTool: st.activeTool,
      modality: st.modality,
      mode: st.mode,
      sessionEpoch: st.sessionEpoch,
      closed: examClosed(st),
      measurements: st.measurements,
      jumpCinePhase: st.jumpCinePhase,
      removeMeasurement: st.removeMeasurement,
    })),
  );
  const hud = useHudStore((h) => (s.frozen ? h.hud : null));
  const progress = useAutoMeasureProgress();
  const [error, setError] = useState<string | null>(null);
  useEffect(() => setError(null), [s.sessionEpoch, s.mode, s.frozen, s.activeTool]);
  const policy = modePolicy(s.mode);

  // The second acquisition can fail before a phase pair exists on the new plane.
  if (error && !progress && policy.presetsEnabled) {
    return (
      <div className="frozen-auto-notice err" role="status">
        <span>{error}</span>
        <button
          type="button"
          className="frozen-auto-notice-close"
          aria-label="Cerrar aviso"
          onClick={() => setError(null)}
        >
          ×
        </button>
      </div>
    );
  }

  if (!s.frozen || s.activeTool !== 'none' || (s.modality !== '2d' && s.modality !== 'color')) {
    return null;
  }

  const group = activeFrozenPhaseGroup(s.measurements, hud, policy.showViewFeedback);
  if (!group) return null;
  const nextPlane = s.mode !== 'exam' && policy.presetsEnabled ? group.missingPlane : undefined;

  return (
    <div
      className="chamber-phase-bar"
      role="group"
      aria-label={`Cambiar fase (${group.title})`}
      data-testid="chamber-phase-bar"
      data-phase-kind={group.kind}
    >
      <span className="chamber-phase-title">{group.title}</span>
      {group.stops.map((stop) => (
        <button
          key={stop.key}
          type="button"
          className={`chamber-phase-btn${stop.active ? ' active' : ''}`}
          aria-pressed={stop.active}
          disabled={s.closed}
          onClick={() => s.jumpCinePhase(stop.jumpTarget, stop.frameId, true)}
          data-tip={stop.tip}
        >
          <span>{stop.label}</span>
          <strong>{stop.valueLabel}</strong>
        </button>
      ))}
      {group.kpiLabel && <span className="chamber-phase-kpi">{group.kpiLabel}</span>}
      {nextPlane && (
        <button
          type="button"
          className="chamber-phase-btn"
          disabled={progress !== null}
          data-auto-next={`lv-${nextPlane}`}
          aria-label={`Medir Simpson en ${nextPlane.toUpperCase()} para completar FEVI biplana`}
          data-tip={`Completar Simpson con ${nextPlane.toUpperCase()}`}
          onClick={async () => {
            if (!modePolicy(useSimStore.getState().mode).presetsEnabled) return;
            const result = await runGuidedAutoMeasure(`lv-${nextPlane}`);
            if (!result.ok && !result.cancelled) setError(result.message);
          }}
        >
          → {nextPlane.toUpperCase()}
        </button>
      )}
      {!s.closed && (
        <button
          type="button"
          className="chamber-phase-del"
          aria-label={`Eliminar mediciones de ${group.title}`}
          data-tip={`Eliminar estas mediciones (${group.title})`}
          onClick={() => {
            for (const id of group.allMeasurementIds) s.removeMeasurement(id);
          }}
        >
          ×
        </button>
      )}
    </div>
  );
}
