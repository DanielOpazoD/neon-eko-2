import { imageAiSegOn, imageAnatomyLabelsOn, imageSegmentsOn, imageStrainOn, useSimStore } from '@/app/store';
import { modePolicy } from '@/app/modePolicy';
import { IconAiContours, IconAnatomyTag, IconStrain } from './icons';
import type { SegmentModelChoice } from './segmentMap';

/**
 * On-image teaching overlay toggles under the case title: live 2D anatomical structure labels,
 * LV 17/16 segments (decision 153), pixel-only clinical AI contours (MobileEchoUNet), and
 * pixel-only 2D speckle-tracking Auto-Strain GLS (EchoFlowNet).
 * Strictly hidden in exam mode, where all layers are forced off regardless of persisted preferences.
 */
export function SegmentImageToggle() {
  const mode = useSimStore((s) => s.mode);
  const segOn = useSimStore(imageSegmentsOn);
  const anatomyOn = useSimStore(imageAnatomyLabelsOn);
  const aiOn = useSimStore(imageAiSegOn);
  const strainOn = useSimStore(imageStrainOn);
  const model = useSimStore((s) => s.ui.segmentModel);
  const setUi = useSimStore((s) => s.setUi);
  if (!modePolicy(mode).hintsEnabled) return null;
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
        data-tip="IA clínica local (MobileEchoUNet v4, 128×128): reconoce 13 vistas, segmenta 5 cavidades + miocardio, mide calibres ASE en PLAX (SIV/VI/PP/TSVI/Ao) y calcula FEbi/LAVI solo desde píxeles 2D"
      >
        <IconAiContours size={13} />
        IA
      </button>
      <button
        type="button"
        className={strainOn ? 'img-seg-toggle on' : 'img-seg-toggle'}
        aria-pressed={strainOn}
        onClick={() => setUi({ imageStrain: !strainOn })}
        data-tip="Auto-Strain GLS local (EchoFlowNet Int8): rastreo de moteado 2D solo desde píxeles en vistas apicales con curvas de 6 segmentos y ojo de buey AHA 17"
      >
        <IconStrain size={13} />
        Strain
      </button>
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
