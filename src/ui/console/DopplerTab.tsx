import { PISA, PISA_TARGETS, pisaEligible, pisaTargetFor, type PisaTarget } from '@/clinical/pisa';
import { useEffect, useState } from 'react';
import { examClosed, modePolicy } from '@/app/modePolicy';
import { useHudStore, useSimStore, type SimStore } from '@/app/store';
import { autoOptimizeSpectralScale } from './spectralAutoOpt';
import {
  AMM_MAX_LENGTH_CM,
  AMM_MIN_LENGTH_CM,
  AMM_MIN_PIVOT_Y_CM,
  AMM_PIVOT_THETA_FRAC,
} from '@/simulator/core/anatomicalMmode';
import { acquisitionLimits } from '@/simulator/core/acquisitionInput';
import {
  adaptSpectralWallFilterMps,
  PW_HPRF_MAX_SCALE_MPS,
  SPECTRAL_SCALE_RANGE,
  type SpectralModality,
} from '@/simulator/doppler/spectral/spectralSettings';
import {
  COLOR_PALETTE_DEFAULT,
  COLOR_PALETTE_OPTIONS,
  type ColorPaletteId,
} from '@/simulator/renderer/postprocess/colorMap';
import {
  STRIP_TINT_DEFAULT,
  STRIP_TINT_OPTIONS,
  type StripTintMapChoice,
} from '@/simulator/renderer/postprocess/tintMap';
import {
  hasGate,
  isSpectralModality,
  MODALITIES,
} from '@/simulator/renderer/modality';
import { useShallow } from 'zustand/shallow';
import { Section, Segmented, Slider, Toggle } from '../controls';
import { SWEEP_SPEED_STEPS } from '../imageQuickBarModel';
import { useTip } from './useTip';
import { wallFilterControl, wallFilterRequestFor, wallFilterText } from './wallFilterControl';
import { unlockSharedAudioContext } from '@/simulator/doppler/audio/audioGestureUnlock';

/**
 * Formats the PW/HPRF PRF status notice shown under the spectral scale slider.
 * Handles HPRF active both with visible ghost gates (>= 1.2 cm) and with proximal
 * range ambiguity (< 1.2 cm, where `ghostDepthsCm` is empty).
 */
export function spectralPrfStatusText(
  prfLimited: boolean,
  limits: { maxScaleMps: number; hprfActive: boolean; ghostDepthsCm: readonly number[] },
): string | null {
  const maxCmps = Math.round(limits.maxScaleMps * 100);
  const nGhosts = limits.ghostDepthsCm.length;
  if (prfLimited) {
    if (!limits.hprfActive) {
      return `Límite PRF por profundidad (vN máx ±${maxCmps} cm/s)`;
    }
    const ghostNote =
      nGhosts > 0
        ? ` (${nGhosts} gate${nGhosts > 1 ? 's' : ''} fantasma)`
        : ' (ambigüedad proximal < 1,2 cm)';
    return `HPRF activo · vN máx ±${maxCmps} cm/s${ghostNote}`;
  }
  if (limits.hprfActive) {
    return nGhosts > 0
      ? `HPRF activo · ambigüedad de rango a ${limits.ghostDepthsCm.map((d) => `${d.toFixed(1)} cm`).join(', ')}`
      : 'HPRF activo · ambigüedad proximal (< 1,2 cm)';
  }
  return null;
}

/** The colour wall filter's slider (`wallFilterControl`): shows the effective cutoff and sets the request. */
function WallFilterSlider(props: {
  requestMps: number;
  scaleMps: number;
  onChange: (v: number) => void;
  title?: string;
  disabled?: boolean;
}) {
  const c = wallFilterControl(props.requestMps, props.scaleMps);
  return (
    <>
      <Slider
        label="Filtro de pared"
        value={c.cutMps}
        min={c.min}
        max={c.max}
        step={c.step}
        format={wallFilterText}
        disabled={props.disabled}
        onChange={(v) => props.onChange(wallFilterRequestFor(v, props.requestMps, props.scaleMps))}
        title={props.title}
      />
      {c.limited && (
        <p className="small" aria-live="polite">
          Límite de escala: {wallFilterText(c.cutMps)}
        </p>
      )}
    </>
  );
}

/** The strip sweep speed row (25 / 50 / 100 mm/s), up front in every strip mode as on the quick bar. */
function SweepRow(props: { value: number; onChange: (mmPerS: number) => void; disabled?: boolean }) {
  return (
    <div className="row row-inline">
      <label>Barrido</label>
      <Segmented
        ariaLabel="Velocidad de barrido"
        value={String(props.value)}
        disabled={props.disabled}
        onChange={(v) => props.onChange(Number(v))}
        options={SWEEP_SPEED_STEPS.map((n) => ({ id: String(n), label: String(n) }))}
      />
    </div>
  );
}

/** Live Color only. Frozen preparation belongs to the current frame's measurement controls. */
export function showsDopplerTabPreparePisa(opts: {
  mode: SimStore['mode'];
  modality: SimStore['modality'];
  frozen: boolean;
  viewId: string | null;
  target?: PisaTarget;
}): boolean {
  if (!modePolicy(opts.mode).showViewFeedback) return false;
  if (opts.modality !== 'color' || opts.frozen) return false;
  return opts.target ? pisaEligible(opts.target, opts.viewId) : PISA_TARGETS.some(t => pisaEligible(t, opts.viewId));
}

/**
 * Streamlined contextual Doppler & M-mode controls rendered inside «Ajustes» whenever modality !== '2d'.
 * Keeps only the 3–5 clinical knobs used during acquisition up front; everything secondary lives in «Avanzado».
 */
export function DopplerTab() {
  const s = useSimStore(
    useShallow((st) => ({
      anatomicalMmode: st.anatomicalMmode,
      color: st.color,
      colorBoxCustom: st.colorBoxCustom,
      cursorThetaRad: st.cursorThetaRad,
      frozen: st.frozen,
      gateDepthCm: st.gateDepthCm,
      modality: st.modality,
      mode: st.mode,
      preparePisa: st.preparePisa,
      activeMeasurementId: st.activeMeasurementId,
      pisaTarget: st.pisaTarget,
      presetAnim: st.presetAnim,
      resetAnatomicalMmode: st.resetAnatomicalMmode,
      resetColorBox: st.resetColorBox,
      sessionEpoch: st.sessionEpoch,
      setAnatomicalMmode: st.setAnatomicalMmode,
      setColor: st.setColor,
      setCursor: st.setCursor,
      setModality: st.setModality,
      setSettings: st.setSettings,
      setSpectral: st.setSpectral,
      settings: st.settings,
      spectral: st.spectral,
      targetViewId: st.targetViewId,
      closed: examClosed(st),
    })),
  );
  const showViewFeedback = modePolicy(s.mode).showViewFeedback;
  const hudViewId = useHudStore((h) => (showViewFeedback ? (h.hud?.view?.bestViewId ?? null) : null));
  const effectiveViewId = showViewFeedback
    ? ((!s.presetAnim ? hudViewId : null) ?? s.targetViewId ?? null)
    : null;
  const [autoScaleNote, setAutoScaleNote] = useState<string | null>(null);
  useEffect(() => {
    setAutoScaleNote(null);
  }, [s.modality, s.sessionEpoch, s.frozen]);
  const tip = useTip();
  const mod = s.modality;
  const limits = acquisitionLimits(s);
  const setSweep = (v: number) => s.setSpectral({ sweepSpeedMmPerS: v });
  const prfLimitedSpectral =
    isSpectralModality(mod) &&
    mod !== 'cw' &&
    s.spectral.scaleMps >= limits.spectral.maxScaleMps - 0.015;

  const autoOptimizeSpectral = async () => {
    const before = useSimStore.getState();
    if (before.frozen || examClosed(before)) return;
    setAutoScaleNote(null);
    const applied = await autoOptimizeSpectralScale();
    const after = useSimStore.getState();
    if (
      !applied &&
      !after.frozen &&
      !examClosed(after) &&
      after.modality === before.modality &&
      after.sessionEpoch === before.sessionEpoch
    ) {
      setAutoScaleNote('Adquiere al menos un latido con flujo para auto-optimizar.');
    }
  };

  if (mod === 'color') {
    const armed = pisaTargetFor(s.activeMeasurementId);
    const targets = PISA_TARGETS.filter(target => (!armed || armed === target) &&
      showsDopplerTabPreparePisa({ mode: s.mode, modality: mod, frozen: s.frozen, viewId: effectiveViewId, target }));
    return (
      <Section
        title="Color Doppler"
        tip={tip('Arrastra la caja para moverla; Shift+arrastrar la redimensiona.')}
        actions={
          s.colorBoxCustom ? (
            <button
              type="button"
              className="tgc-btn"
              onClick={() => s.resetColorBox()}
              disabled={s.closed || s.frozen}
            >
              Centrar caja
            </button>
          ) : undefined
        }
      >
        <Slider
          label="Escala (Nyquist)"
          value={s.color.scaleMps}
          min={0.15}
          max={Math.min(1.2, limits.color.maxScaleMps)}
          step={0.01}
          unit=" m/s"
          format={(v) => `${v.toFixed(2)} m/s`}
          disabled={s.closed || s.frozen}
          onChange={(v) => {
            const maxShift = Math.round(v * 80) / 100;
            const clampedBase = Math.max(-maxShift, Math.min(maxShift, s.color.baselineShiftMps));
            s.setColor({ scaleMps: v, baselineShiftMps: clampedBase });
          }}
        />
        <Slider
          label="Línea base"
          value={s.color.baselineShiftMps}
          min={-Math.round(s.color.scaleMps * 80) / 100}
          max={Math.round(s.color.scaleMps * 80) / 100}
          step={0.02}
          unit=" m/s"
          format={(v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)} m/s`}
          disabled={s.closed}
          onChange={(v) => s.setColor({ baselineShiftMps: v })}
          title={tip('Desplaza la línea base en dirección del chorro (maniobra PISA).')}
        />
        {targets.length > 0 && (
          <div className="row end">
            {targets.map(target => (
              <button
                key={target}
                type="button"
                className="ghost"
                disabled={s.closed}
                aria-pressed={s.pisaTarget === target}
                aria-label={`Ajustar PISA ${PISA[target].label}`}
                onClick={() => s.preparePisa(useHudStore.getState().hud, target)}
                data-tip={`PISA ${PISA[target].label} · Ajustar la línea base a Va ≈ ${Math.round(100 * PISA[target].va)} cm/s`}
              >
                {target === 'mr' ? 'Preparar PISA' : `PISA ${PISA[target].label}`}
              </button>
            ))}
          </div>
        )}
        <Slider
          label="Ganancia color"
          value={s.color.gainDb}
          min={-20}
          max={20}
          unit=" dB"
          disabled={s.closed || s.frozen}
          onChange={(v) => s.setColor({ gainDb: v })}
        />
        <Slider
          label="Ganancia 2D"
          value={s.settings.gainDb}
          min={-30}
          max={30}
          unit=" dB"
          disabled={s.closed}
          onChange={(v) => s.setSettings({ gainDb: v })}
          title={tip('Si el 2D está sobreganado, el tejido tapa el color: bájala.')}
        />
        <Toggle
          label="Invertir mapa"
          value={s.color.invert}
          disabled={s.closed}
          onChange={(v) => s.setColor({ invert: v })}
        />
        <details className="adv">
          <summary>Avanzado</summary>
          <Toggle
            label="Recepción paralela de color"
            value={s.color.parallelReceive === true}
            disabled={s.closed || s.frozen}
            onChange={(v) => s.setColor({ parallelReceive: v })}
            title={tip('Recibe dos líneas por cada paquete de ocho pulsos para adquirir más cuadros por latido.')}
          />
          <div className="row">
            <label>Paleta</label>
            <Segmented
              ariaLabel="Paleta Doppler color"
              value={s.color.palette ?? COLOR_PALETTE_DEFAULT}
              disabled={s.closed}
              onChange={(v) => s.setColor({ palette: v as ColorPaletteId })}
              options={COLOR_PALETTE_OPTIONS.map((o) => ({ id: o.id, label: o.label }))}
            />
          </div>
          <Toggle
            label="Mapa de varianza"
            value={s.color.showVariance}
            disabled={s.closed}
            onChange={(v) => s.setColor({ showVariance: v })}
          />
          <Slider
            label="Persistencia"
            value={s.color.persistence}
            min={0}
            max={0.9}
            step={0.05}
            disabled={s.closed || s.frozen}
            onChange={(v) => s.setColor({ persistence: v })}
          />
          <Slider
            label="Suavizado"
            value={s.color.smoothing}
            min={0}
            max={1}
            step={0.05}
            format={(v) => `${Math.round(v * 100)}%`}
            disabled={s.closed || s.frozen}
            onChange={(v) => s.setColor({ smoothing: v })}
          />
          <WallFilterSlider
            requestMps={s.color.wallFilterMps}
            scaleMps={limits.color.scaleMps}
            disabled={s.closed || s.frozen}
            onChange={(v) => s.setColor({ wallFilterMps: v })}
          />
          <div className="row end">
            <button
              type="button"
              className="ghost"
              disabled={s.closed}
              onClick={() => s.setModality('cmm')}
              data-tip="Abrir Modo M Color (CMM) para velocidad de propagación (Vp)"
            >
              Abrir Modo M Color
            </button>
          </div>
        </details>
      </Section>
    );
  }

  if (isSpectralModality(mod)) {
    const prfStatus = spectralPrfStatusText(prfLimitedSpectral, limits.spectral);
    return (
      <Section
        title={MODALITIES[mod].name}
        tip={tip(`Clic o arrastrar sobre la imagen 2D mueve el cursor${mod !== 'cw' ? ' y el gate' : ''}.`)}
        actions={
          <button
            type="button"
            className="tgc-btn tgc-btn-primary"
            disabled={s.frozen || s.closed}
            onClick={() => void autoOptimizeSpectral()}
            data-tip={
              s.frozen && !s.closed
                ? 'Reanuda la imagen (Espacio) para auto-optimizar la escala Doppler'
                : 'Ajusta automáticamente la escala, la línea base y la ganancia al espectro visible'
            }
          >
            Auto-escala
          </button>
        }
      >
        <Slider
          label="Escala"
          value={s.spectral.scaleMps}
          min={
            mod === 'cw'
              ? SPECTRAL_SCALE_RANGE.cw.min
              : Math.min(
                  SPECTRAL_SCALE_RANGE[mod as SpectralModality].min,
                  limits.spectral.maxScaleMps,
                )
          }
          max={
            mod === 'cw'
              ? SPECTRAL_SCALE_RANGE.cw.max
              : Math.min(
                  mod === 'pw' && s.spectral.hprf
                    ? PW_HPRF_MAX_SCALE_MPS
                    : SPECTRAL_SCALE_RANGE[mod as SpectralModality].max,
                  limits.spectral.maxScaleMps,
                )
          }
          step={mod === 'tdi' ? 0.02 : 0.05}
          format={(v) => (mod === 'cw' ? `±${v.toFixed(2)} m/s` : `±${Math.round(v * 100)} cm/s`)}
          disabled={s.closed || s.frozen}
          onChange={(v) => {
            const maxShift = Math.round(v * 80) / 100;
            const clampedBase = Math.max(
              -maxShift,
              Math.min(maxShift, s.spectral.baselineShiftMps),
            );
            const wf = adaptSpectralWallFilterMps(
              mod as SpectralModality,
              v,
              s.spectral.wallFilterMps,
              s.spectral.scaleMps,
            );
            s.setSpectral({
              scaleMps: v,
              baselineShiftMps: clampedBase,
              ...(wf !== s.spectral.wallFilterMps ? { wallFilterMps: wf } : {}),
            });
          }}
        />
        {prfStatus && (
          <p className="small" role="status">
            {prfStatus}
          </p>
        )}
        <Slider
          label="Línea base"
          value={s.spectral.baselineShiftMps}
          min={-Math.max(0.02, Math.round(s.spectral.scaleMps * 80) / 100)}
          max={Math.max(0.02, Math.round(s.spectral.scaleMps * 80) / 100)}
          step={mod === 'tdi' ? 0.01 : mod === 'pw' ? 0.05 : 0.1}
          format={(v) => (mod === 'cw' ? `${v.toFixed(2)} m/s` : `${Math.round(v * 100)} cm/s`)}
          disabled={s.closed || s.frozen}
          onChange={(v) => s.setSpectral({ baselineShiftMps: v })}
        />
        {autoScaleNote && (
          <p className="small" role="status">
            {autoScaleNote}
          </p>
        )}
        <Slider
          label="Ganancia"
          value={s.spectral.gainDb}
          min={-20}
          max={20}
          unit=" dB"
          disabled={s.closed}
          onChange={(v) => s.setSpectral({ gainDb: v })}
        />
        <SweepRow value={s.spectral.sweepSpeedMmPerS} disabled={s.closed || s.frozen} onChange={setSweep} />
        <Toggle
          label="Invertir espectro"
          value={s.spectral.invert}
          disabled={s.closed || s.frozen}
          onChange={(v) =>
            s.setSpectral({
              invert: v,
              baselineShiftMps: -s.spectral.baselineShiftMps || 0,
            })
          }
        />
        <Toggle
          label="Audio Doppler"
          value={s.spectral.audioOn}
          disabled={s.closed}
          onChange={(v) => {
            if (v) unlockSharedAudioContext();
            s.setSpectral({ audioOn: v });
          }}
        />
        {s.spectral.audioOn && (
          <Slider
            label="Volumen"
            value={s.spectral.volume}
            min={0}
            max={1}
            step={0.05}
            disabled={s.closed}
            onChange={(v) => s.setSpectral({ volume: v })}
          />
        )}
        <details className="adv">
          <summary>
            {(s.spectral.reject ?? 0) > 0
              ? `Avanzado · Rechazo ${Math.round((s.spectral.reject ?? 0) * 100)}%`
              : 'Avanzado'}
          </summary>
          <Slider
            label="Rechazo"
            value={s.spectral.reject ?? 0}
            min={0}
            max={0.5}
            step={0.02}
            format={(v) => `${Math.round(v * 100)}%`}
            disabled={s.closed}
            onChange={(v) => s.setSpectral({ reject: v })}
          />
          {hasGate(mod) && (
            <>
              <Slider
                label="Tamaño de gate"
                value={s.spectral.gateLengthCm}
                min={0.1}
                max={1.5}
                step={0.05}
                format={(v) => `${Number((v * 10).toFixed(1))} mm`}
                disabled={s.closed || s.frozen}
                onChange={(v) => s.setSpectral({ gateLengthCm: v })}
              />
              <Slider
                label="Profundidad gate"
                value={s.gateDepthCm}
                min={1}
                max={s.settings.depthCm}
                step={0.1}
                format={(v) => `${v.toFixed(1)} cm`}
                disabled={s.closed || s.frozen}
                onChange={(v) => s.setCursor(s.cursorThetaRad, v)}
              />
              {mod === 'pw' && (
                <Toggle
                  label="Alta PRF (HPRF)"
                  value={Boolean(s.spectral.hprf)}
                  disabled={s.closed || s.frozen}
                  onChange={(v) => s.setSpectral({ hprf: v })}
                />
              )}
            </>
          )}
          <Slider
            label="Ángulo del cursor"
            value={(s.cursorThetaRad * 180) / Math.PI}
            min={-s.settings.sectorDeg / 2}
            max={s.settings.sectorDeg / 2}
            unit="°"
            disabled={s.closed || s.frozen}
            onChange={(v) => s.setCursor((v * Math.PI) / 180)}
          />
          <Slider
            label="Filtro de pared"
            value={s.spectral.wallFilterMps}
            min={0}
            max={0.4}
            step={0.01}
            format={(v) => `${Math.round(v * 100)} cm/s`}
            disabled={s.closed || s.frozen}
            onChange={(v) => s.setSpectral({ wallFilterMps: v })}
          />
          <div className="row">
            <label>Tinte de tira</label>
            <Segmented
              ariaLabel="Tinte independiente de la tira espectral"
              value={s.spectral.stripTintMap ?? STRIP_TINT_DEFAULT}
              disabled={s.closed}
              onChange={(v) => s.setSpectral({ stripTintMap: v as StripTintMapChoice })}
              options={STRIP_TINT_OPTIONS.map((o) => ({ id: o.id, label: o.label }))}
            />
          </div>
        </details>
      </Section>
    );
  }

  if (mod === 'm-mode') {
    const amm = s.anatomicalMmode;
    const halfRad = ((s.settings.sectorDeg * Math.PI) / 180) * 0.5 * AMM_PIVOT_THETA_FRAC;
    const latMax = Math.max(
      1,
      Math.round(Math.max(2, amm.yCm) * Math.tan(halfRad) * 10) / 10,
    );
    const depthMax = Math.max(AMM_MIN_PIVOT_Y_CM + 0.5, s.settings.depthCm - 1);
    return (
      <Section
        title="Modo M"
        tip={
          amm.enabled
            ? tip('Arrastra los extremos para rotar la línea anatómica o el centro para trasladarla.')
            : undefined
        }
        actions={
          amm.enabled ? (
            <button
              type="button"
              className="tgc-btn"
              disabled={s.closed || s.frozen}
              onClick={() => s.resetAnatomicalMmode()}
            >
              Centrar línea
            </button>
          ) : undefined
        }
      >
        <div className="row row-inline">
          <label>Cursor</label>
          <Segmented
            ariaLabel="Tipo de cursor Modo M"
            value={amm.enabled ? 'amm' : 'standard'}
            disabled={s.closed || s.frozen}
            onChange={(v) => s.setAnatomicalMmode({ enabled: v === 'amm' })}
            options={[
              { id: 'standard', label: 'Estándar' },
              { id: 'amm', label: 'Anatómico' },
            ]}
          />
        </div>
        <SweepRow value={s.spectral.sweepSpeedMmPerS} disabled={s.closed || s.frozen} onChange={setSweep} />
        {amm.enabled ? (
          <>
            <Slider
              label="Ángulo"
              value={amm.angleDeg}
              min={-90}
              max={90}
              step={1}
              format={(v) => `${Math.round(v) > 0 ? '+' : ''}${Math.round(v)}°`}
              disabled={s.closed || s.frozen}
              onChange={(v) => s.setAnatomicalMmode({ angleDeg: v })}
            />
            <details className="adv">
              <summary>Posición y longitud</summary>
              <Slider
                label="Posición lateral"
                value={amm.xCm}
                min={-latMax}
                max={latMax}
                step={0.2}
                format={(v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)} cm`}
                disabled={s.closed || s.frozen}
                onChange={(v) => s.setAnatomicalMmode({ xCm: v })}
              />
              <Slider
                label="Profundidad"
                value={amm.yCm}
                min={AMM_MIN_PIVOT_Y_CM}
                max={depthMax}
                step={0.2}
                format={(v) => `${v.toFixed(1)} cm`}
                disabled={s.closed || s.frozen}
                onChange={(v) => s.setAnatomicalMmode({ yCm: v })}
              />
              <Slider
                label="Longitud"
                value={amm.lengthCm}
                min={AMM_MIN_LENGTH_CM}
                max={AMM_MAX_LENGTH_CM}
                step={0.5}
                format={(v) => `${v.toFixed(1)} cm`}
                disabled={s.closed || s.frozen}
                onChange={(v) => s.setAnatomicalMmode({ lengthCm: v })}
              />
            </details>
          </>
        ) : (
          <Slider
            label="Ángulo del cursor"
            value={(s.cursorThetaRad * 180) / Math.PI}
            min={-s.settings.sectorDeg / 2}
            max={s.settings.sectorDeg / 2}
            unit="°"
            disabled={s.closed || s.frozen}
            onChange={(v) => s.setCursor((v * Math.PI) / 180)}
          />
        )}
        <details className="adv">
          <summary>Avanzado</summary>
          <div className="row end">
            <button
              type="button"
              className="ghost"
              disabled={s.closed}
              onClick={() => s.setModality('cmm')}
              data-tip="Activar Modo M Color (CMM) para velocidad de propagación (Vp)"
            >
              Abrir Modo M Color (CMM)
            </button>
          </div>
          <div className="row">
            <label>Tinte de tira</label>
            <Segmented
              ariaLabel="Tinte independiente de la tira Modo M"
              value={s.spectral.stripTintMap ?? STRIP_TINT_DEFAULT}
              disabled={s.closed}
              onChange={(v) => s.setSpectral({ stripTintMap: v as StripTintMapChoice })}
              options={STRIP_TINT_OPTIONS.map((o) => ({ id: o.id, label: o.label }))}
            />
          </div>
        </details>
      </Section>
    );
  }

  if (mod === 'cmm') {
    return (
      <Section
        title="Modo M Color"
        tip={tip('Baja la escala o desplaza la línea base hasta ver el borde de aliasing del llenado mitral; mide su pendiente (Vp) en Medir.')}
      >
        <Slider
          label="Escala (Nyquist)"
          value={s.color.scaleMps}
          min={0.15}
          max={Math.min(1.2, limits.color.maxScaleMps)}
          step={0.01}
          unit=" m/s"
          format={(v) => `${v.toFixed(2)} m/s`}
          disabled={s.closed || s.frozen}
          onChange={(v) => {
            const maxShift = Math.round(v * 80) / 100;
            const clampedBase = Math.max(-maxShift, Math.min(maxShift, s.color.baselineShiftMps));
            s.setColor({ scaleMps: v, baselineShiftMps: clampedBase });
          }}
        />
        <Slider
          label="Línea base"
          value={s.color.baselineShiftMps}
          min={-Math.round(s.color.scaleMps * 80) / 100}
          max={Math.round(s.color.scaleMps * 80) / 100}
          step={0.02}
          unit=" m/s"
          format={(v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)} m/s`}
          disabled={s.closed}
          onChange={(v) => s.setColor({ baselineShiftMps: v })}
        />
        <Slider
          label="Ganancia color"
          value={s.color.gainDb}
          min={-20}
          max={20}
          unit=" dB"
          disabled={s.closed || s.frozen}
          onChange={(v) => s.setColor({ gainDb: v })}
        />
        <SweepRow value={s.spectral.sweepSpeedMmPerS} disabled={s.closed || s.frozen} onChange={setSweep} />
        {showViewFeedback && !s.frozen && s.spectral.sweepSpeedMmPerS < 100 && (
          <p className="small" role="note" data-testid="cmm-sweep-hint">
            100 mm/s rec. para Vp
          </p>
        )}
        <details className="adv">
          <summary>Avanzado</summary>
          <Slider
            label="Ángulo del cursor"
            value={(s.cursorThetaRad * 180) / Math.PI}
            min={-s.settings.sectorDeg / 2}
            max={s.settings.sectorDeg / 2}
            unit="°"
            disabled={s.closed || s.frozen}
            onChange={(v) => s.setCursor((v * Math.PI) / 180)}
          />
          <div className="row">
            <label>Paleta</label>
            <Segmented
              ariaLabel="Paleta Modo M Color"
              value={s.color.palette ?? COLOR_PALETTE_DEFAULT}
              disabled={s.closed}
              onChange={(v) => s.setColor({ palette: v as ColorPaletteId })}
              options={COLOR_PALETTE_OPTIONS.map((o) => ({ id: o.id, label: o.label }))}
            />
          </div>
          <div className="row">
            <label>Tinte de tira</label>
            <Segmented
              ariaLabel="Tinte independiente de la tira Modo M Color"
              value={s.spectral.stripTintMap ?? STRIP_TINT_DEFAULT}
              disabled={s.closed}
              onChange={(v) => s.setSpectral({ stripTintMap: v as StripTintMapChoice })}
              options={STRIP_TINT_OPTIONS.map((o) => ({ id: o.id, label: o.label }))}
            />
          </div>
          <Toggle
            label="Mapa de varianza"
            value={s.color.showVariance}
            disabled={s.closed}
            onChange={(v) => s.setColor({ showVariance: v })}
          />
          <Toggle
            label="Invertir mapa"
            value={s.color.invert}
            disabled={s.closed}
            onChange={(v) => s.setColor({ invert: v })}
          />
          <WallFilterSlider
            requestMps={s.color.wallFilterMps}
            scaleMps={limits.color.scaleMps}
            disabled={s.closed || s.frozen}
            onChange={(v) => s.setColor({ wallFilterMps: v })}
          />
        </details>
      </Section>
    );
  }

  return null;
}
