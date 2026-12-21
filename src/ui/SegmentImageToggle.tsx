import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { imageAiSegOn, imageAnatomyLabelsOn, imageSegmentsOn, imageStrainOn, useSimStore } from '@/app/store';
import { modePolicy } from '@/app/modePolicy';
import { getLiveAiSnapshots, subscribeLiveAiSnapshots } from './aiLiveSnapshots';
import { IconAiContours, IconAnatomyTag, IconStrain } from './icons';
import type { SegmentModelChoice } from './segmentMap';

/**
 * On-image teaching overlay toggles under the case title: live 2D anatomical structure labels,
 * LV 17/16 segments (decision 153), pixel-only clinical AI contours (MobileEchoUNet v4.2 + EchoNavNet v7),
 * pixel-only 2D speckle-tracking Auto-Strain GLS (EchoFlowNet v2), and a discrete contextual 1-click
 * "+ Informe" bridge when a valid AI/Strain reading is ready.
 * Strictly hidden in exam mode, where all layers are forced off regardless of persisted preferences.
 */
export function SegmentImageToggle() {
  const mode = useSimStore((s) => s.mode);
  const caseId = useSimStore((s) => s.caseId);
  const sessionEpoch = useSimStore((s) => s.sessionEpoch);
  const anatomy = useSimStore((s) => s.anatomy);
  const segOn = useSimStore(imageSegmentsOn);
  const anatomyOn = useSimStore(imageAnatomyLabelsOn);
  const aiOn = useSimStore(imageAiSegOn);
  const strainOn = useSimStore(imageStrainOn);
  const model = useSimStore((s) => s.ui.segmentModel);
  const setUi = useSimStore((s) => s.setUi);
  const saveAiResult = useSimStore((s) => s.saveAiResult);
  const liveSnaps = useSyncExternalStore(subscribeLiveAiSnapshots, getLiveAiSnapshots, getLiveAiSnapshots);
  const [savedFeedback, setSavedFeedback] = useState(false);
  const savedTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (savedTimerRef.current !== null) window.clearTimeout(savedTimerRef.current);
    };
  }, []);

  useEffect(() => {
    setSavedFeedback(false);
  }, [caseId, sessionEpoch, anatomy]);

  if (!modePolicy(mode).hintsEnabled || mode === 'exam') return null;

  const studyKey = `${caseId}|${sessionEpoch}|${anatomy}`;
  const validStrain = strainOn && liveSnaps.strain?.studyKey === studyKey ? liveSnaps.strain : null;
  const validPlax = aiOn && liveSnaps.plax?.studyKey === studyKey ? liveSnaps.plax : null;
  const validChambers = aiOn && liveSnaps.chambers?.studyKey === studyKey ? liveSnaps.chambers : null;
  const canSendToReport = Boolean(validStrain || validPlax || validChambers);

  const sendToReport = () => {
    if (!canSendToReport) return;
    if (validStrain) saveAiResult(validStrain);
    if (validPlax) saveAiResult(validPlax);
    if (validChambers) saveAiResult(validChambers);
    setSavedFeedback(true);
    if (savedTimerRef.current !== null) window.clearTimeout(savedTimerRef.current);
    savedTimerRef.current = window.setTimeout(() => setSavedFeedback(false), 1800);
  };

  const pick = (m: SegmentModelChoice) =>
    setUi({
      segmentModel: m,
      selectedSegment:
        m === 'LV_16' && useSimStore.getState().ui.selectedSegment === 17
          ? null
          : useSimStore.getState().ui.selectedSegment,
    });
  return (
    <div className={segOn || anatomyOn || aiOn || strainOn ? 'img-seg on' : 'img-seg'}>
      <button
        type="button"
        className={anatomyOn ? 'img-seg-toggle on' : 'img-seg-toggle'}
        aria-pressed={anatomyOn}
        onClick={() => setUi({ imageAnatomyLabels: !anatomyOn })}
        data-tip="Muestra etiquetas anatómicas (VI, AI, VD, Ao, VM, Ao desc…) directamente sobre la imagen 2D"
        data-tip-key="L"
      >
        <IconAnatomyTag size={13} />
        Anatomía
      </button>
      <button
        type="button"
        className={segOn ? 'img-seg-toggle on' : 'img-seg-toggle'}
        aria-pressed={segOn}
        onClick={() => setUi({ imageSegments: !segOn })}
        data-tip="Colorea en la imagen los segmentos del VI del tejido que corta el plano; pasar el ratón: nombre del segmento"
      >
        <i className="img-seg-icon" aria-hidden="true" />
        Segmentos VI
      </button>
      <button
        type="button"
        className={aiOn ? 'img-seg-toggle on' : 'img-seg-toggle'}
        aria-pressed={aiOn}
        onClick={() => setUi({ imageAiSeg: !aiOn })}
        data-tip="IA clínica local (MobileEchoUNet v4.2 + EchoNavNet v7): reconoce 13 vistas, segmenta 5 cavidades, mide PLAX en TD/MS, calcula FEbi/LAVI y guía la sonda en Analítica y TC 4D solo desde píxeles 2D"
      >
        <IconAiContours size={13} />
        IA
      </button>
      <button
        type="button"
        className={strainOn ? 'img-seg-toggle on' : 'img-seg-toggle'}
        aria-pressed={strainOn}
        onClick={() => setUi({ imageStrain: !strainOn })}
        data-tip="Auto-Strain GLS local (EchoFlowNet v2 Int8): rastreo de moteado 2D en WebWorker solo desde píxeles en vistas apicales con curvas de 6 segmentos y ojo de buey AHA 17"
      >
        <IconStrain size={13} />
        Strain
      </button>
      {canSendToReport && (
        <button
          type="button"
          className={savedFeedback ? 'img-seg-toggle img-seg-report saved' : 'img-seg-toggle img-seg-report'}
          onClick={sendToReport}
          data-tip="Registra la lectura IA/Strain actual en la sección asistida del informe sin salir de la adquisición"
        >
          {savedFeedback ? '✓ Añadido al informe' : '+ Informe'}
        </button>
      )}
      {segOn && (
        <div
          className="img-seg-model"
          role="group"
          aria-label="Modelo de segmentación de la imagen"
        >
          <button
            type="button"
            className={model === 'LV_AHA17' ? 'active' : ''}
            aria-pressed={model === 'LV_AHA17'}
            onClick={() => pick('LV_AHA17')}
            data-tip="AHA 17: el 17 es el casquete apical, sin cavidad"
          >
            17
          </button>
          <button
            type="button"
            className={model === 'LV_16' ? 'active' : ''}
            aria-pressed={model === 'LV_16'}
            onClick={() => pick('LV_16')}
            data-tip="Motilidad: 16 segmentos, los apicales cubren todo el ápex"
          >
            16
          </button>
        </div>
      )}
    </div>
  );
}
