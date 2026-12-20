import type { ReactNode } from 'react';
import { examClosed } from '@/app/modePolicy';
import { useSimStore } from '@/app/store';
import { acquisitionLimits } from '@/simulator/core/acquisitionInput';
import { adaptSpectralWallFilterMps, type SpectralModality } from '@/simulator/doppler/spectral/spectrum';
import { useShallow } from 'zustand/shallow';
import { autoOptimizeSpectralScale } from './console/spectralAutoOpt';
import { IconMinus, IconPlus, IconVolume, IconVolumeOff } from './icons';
import {
  cycleSweepSpeed,
  nudgeActiveGain,
  quickBarGroupFor,
  quickBarHasSweep,
  stepColorBaseline,
  stepColorScale,
  stepSpectralBaseline,
  stepSpectralScale,
  toggleHdZoom,
} from './imageQuickBarModel';

type ImageQuickBarState = Pick<
  ReturnType<typeof useSimStore.getState>,
  | 'anatomicalMmode'
  | 'autoOptimize'
  | 'color'
  | 'cursorThetaRad'
  | 'frozen'
  | 'gateDepthCm'
  | 'modality'
  | 'setAnatomicalMmode'
  | 'setColor'
  | 'setSettings'
  | 'setSpectral'
  | 'settings'
  | 'spectral'
>;

/**
 * Contextual 1-click acquisition knobs for the active modality — docked inline in `ModeBar`
 * during live scanning so they stay always visible without covering the ultrasound sector:
 * - 2D / M-mode: Depth, Gain, Auto-Opt, Zoom 2× (+ AMM toggle & sweep in M-mode)
 * - Color / CMM: Nyquist Scale, Baseline, Gain, Zoom 2× (+ sweep in CMM)
 * - PW / CW / TDI: Scale, Baseline, Gain, Auto-Escala, Invert, Audio, Sweep
 */
export function ImageQuickBar({ docked = false }: { docked?: boolean } = {}) {
  const s = useSimStore(
    useShallow((st) => ({
      anatomicalMmode: st.anatomicalMmode,
      autoOptimize: st.autoOptimize,
      closed: examClosed(st),
      color: st.color,
      cursorThetaRad: st.cursorThetaRad,
      frozen: st.frozen,
      gateDepthCm: st.gateDepthCm,
      modality: st.modality,
      setAnatomicalMmode: st.setAnatomicalMmode,
      setColor: st.setColor,
      setSettings: st.setSettings,
      setSpectral: st.setSpectral,
      settings: st.settings,
      spectral: st.spectral,
    })),
  );
  if (s.frozen || s.closed) return null;
  return <ImageQuickBarView s={s} docked={docked} />;
}

/** Pure presenter for `ImageQuickBar` (exported so unit tests can inspect and invoke button handlers directly). */
export function ImageQuickBarView({ s, docked = false }: { s: ImageQuickBarState; docked?: boolean }) {
  const group = quickBarGroupFor(s.modality);
  const limits = acquisitionLimits(s);
  const barClass = docked ? 'quick-bar docked' : 'quick-bar';
  const sweep = quickBarHasSweep(s.modality) && (
    <SweepButton
      mmPerS={s.spectral.sweepSpeedMmPerS}
      docked={docked}
      onChange={(v) => s.setSpectral({ sweepSpeedMmPerS: v })}
    />
  );

  if (group === 'color') {
    const base = s.color.baselineShiftMps;
    return (
      <div className={barClass} role="group" aria-label="Ajustes rápidos de Doppler color">
        <Stepper
          label="Escala"
          value={`±${s.color.scaleMps.toFixed(2)}`}
          less="Bajar escala color (Nyquist)"
          more="Subir escala color (Nyquist)"
          onLess={() =>
            s.setColor(stepColorScale(s.color.scaleMps, base, limits.color.maxScaleMps, -1))
          }
          onMore={() =>
            s.setColor(stepColorScale(s.color.scaleMps, base, limits.color.maxScaleMps, 1))
          }
        />
        <i className="quick-sep" aria-hidden="true" />
        {/* Positive baselineShiftMps lowers the zero line on screen (more positive velocity range); negative raises it. */}
        <Stepper
          label="Base"
          value={`${base >= 0 ? '+' : '−'}${Math.abs(base).toFixed(2)}`}
          less="Bajar línea base color (más rango positivo)"
          more="Subir línea base color (más rango negativo)"
          lessIcon={<span aria-hidden="true">↓</span>}
          moreIcon={<span aria-hidden="true">↑</span>}
          onLess={() =>
            s.setColor({ baselineShiftMps: stepColorBaseline(s.color.scaleMps, base, 1) })
          }
          onMore={() =>
            s.setColor({ baselineShiftMps: stepColorBaseline(s.color.scaleMps, base, -1) })
          }
        />
        <i className="quick-sep" aria-hidden="true" />
        <Stepper
          label="Gan."
          value={`${s.color.gainDb > 0 ? '+' : ''}${s.color.gainDb} dB`}
          less="Menos ganancia color"
          more="Más ganancia color"
          onLess={() => nudgeActiveGain(s, -1)}
          onMore={() => nudgeActiveGain(s, 1)}
        />
        <i className="quick-sep" aria-hidden="true" />
        <button
          type="button"
          className={`quick-auto${s.settings.zoom > 1.05 ? ' on' : ''}`}
          aria-pressed={s.settings.zoom > 1.05}
          data-tip="Zoom HD 2×"
          onClick={() => s.setSettings({ zoom: toggleHdZoom(s.settings.zoom) })}
        >
          {s.settings.zoom > 1.05 ? `${s.settings.zoom.toFixed(1)}×` : docked ? '2×' : 'Zoom 2×'}
        </button>
        {sweep}
      </div>
    );
  }

  if (group === 'spectral') {
    const mod = s.modality as SpectralModality;
    const isCw = mod === 'cw';
    const base = s.spectral.baselineShiftMps;
    const scaleText = isCw
      ? `±${s.spectral.scaleMps.toFixed(1)}${docked ? '' : ' m/s'}`
      : `±${Math.round(s.spectral.scaleMps * 100)}`;
    const baseText = isCw
      ? `${base >= 0 ? '+' : '−'}${Math.abs(base).toFixed(1)}`
      : `${base >= 0 ? '+' : '−'}${Math.round(Math.abs(base) * 100)}`;
    return (
      <div className={barClass} role="group" aria-label="Ajustes rápidos de Doppler espectral">
        <Stepper
          label="Escala"
          value={scaleText}
          less="Bajar escala espectral"
          more="Subir escala espectral"
          onLess={() => {
            const next = stepSpectralScale(
              mod,
              s.spectral.scaleMps,
              base,
              limits.spectral.maxScaleMps,
              -1,
              Boolean(s.spectral.hprf),
            );
            const wf = adaptSpectralWallFilterMps(
              mod,
              next.scaleMps,
              s.spectral.wallFilterMps,
              s.spectral.scaleMps,
            );
            s.setSpectral(wf !== s.spectral.wallFilterMps ? { ...next, wallFilterMps: wf } : next);
          }}
          onMore={() => {
            const next = stepSpectralScale(
              mod,
              s.spectral.scaleMps,
              base,
              limits.spectral.maxScaleMps,
              1,
              Boolean(s.spectral.hprf),
            );
            const wf = adaptSpectralWallFilterMps(
              mod,
              next.scaleMps,
              s.spectral.wallFilterMps,
              s.spectral.scaleMps,
            );
            s.setSpectral(wf !== s.spectral.wallFilterMps ? { ...next, wallFilterMps: wf } : next);
          }}
        />
        <i className="quick-sep" aria-hidden="true" />
        {/* Positive baselineShiftMps lowers the zero baseline on screen (more positive range); negative raises it. */}
        <Stepper
          label="Base"
          value={baseText}
          less="Bajar línea base espectral (más rango positivo)"
          more="Subir línea base espectral (más rango negativo)"
          lessIcon={<span aria-hidden="true">↓</span>}
          moreIcon={<span aria-hidden="true">↑</span>}
          onLess={() =>
            s.setSpectral({
              baselineShiftMps: stepSpectralBaseline(mod, s.spectral.scaleMps, base, 1),
            })
          }
          onMore={() =>
            s.setSpectral({
              baselineShiftMps: stepSpectralBaseline(mod, s.spectral.scaleMps, base, -1),
            })
          }
        />
        <i className="quick-sep" aria-hidden="true" />
        <Stepper
          label="Gan."
          value={`${s.spectral.gainDb > 0 ? '+' : ''}${s.spectral.gainDb} dB`}
          less="Menos ganancia espectral"
          more="Más ganancia espectral"
          onLess={() => nudgeActiveGain(s, -1)}
          onMore={() => nudgeActiveGain(s, 1)}
        />
        <i className="quick-sep" aria-hidden="true" />
        <button
          type="button"
          className="quick-auto"
          aria-label="Auto-optimizar escala, línea base y ganancia espectral"
          data-tip="Auto-Escala: ajusta escala, línea base y ganancia al espectro visible"
          data-tip-key="O"
          onClick={() => void autoOptimizeSpectralScale()}
        >
          {docked ? 'Auto' : 'Auto-Escala'}
        </button>
        <button
          type="button"
          className={`quick-auto${s.spectral.invert ? ' on' : ''}`}
          aria-pressed={s.spectral.invert}
          data-tip="Invertir polaridad del espectro"
          onClick={() =>
            s.setSpectral({
              invert: !s.spectral.invert,
              baselineShiftMps: -s.spectral.baselineShiftMps || 0,
            })
          }
        >
          Inv
        </button>
        <button
          type="button"
          className={`quick-auto quick-icon${s.spectral.audioOn ? ' on' : ''}`}
          aria-pressed={s.spectral.audioOn}
          aria-label={s.spectral.audioOn ? 'Silenciar audio Doppler' : 'Activar audio Doppler'}
          data-tip={s.spectral.audioOn ? 'Silenciar audio Doppler' : 'Activar sonido Doppler'}
          onClick={() => s.setSpectral({ audioOn: !s.spectral.audioOn })}
        >
          {s.spectral.audioOn ? <IconVolume size={13} /> : <IconVolumeOff size={13} />}
        </button>
        {sweep}
      </div>
    );
  }

  return (
    <div className={barClass} role="group" aria-label="Profundidad, ganancia y adquisición rápida">
      <Stepper
        label="Prof."
        value={`${s.settings.depthCm} cm`}
        less="Menos profundidad"
        more="Más profundidad"
        onLess={() => s.setSettings({ depthCm: s.settings.depthCm - 1 })}
        onMore={() => s.setSettings({ depthCm: s.settings.depthCm + 1 })}
      />
      <i className="quick-sep" aria-hidden="true" />
      <Stepper
        label="Gan."
        value={`${s.settings.gainDb > 0 ? '+' : ''}${s.settings.gainDb} dB`}
        less="Menos ganancia"
        more="Más ganancia"
        onLess={() => nudgeActiveGain(s, -1)}
        onMore={() => nudgeActiveGain(s, 1)}
      />
      <i className="quick-sep" aria-hidden="true" />
      <button
        type="button"
        className="quick-auto"
        aria-label="Auto-optimizar ganancia y TGC"
        data-tip="Auto-Opt (iScan)"
        data-tip-key="O"
        onClick={() => s.autoOptimize()}
      >
        {docked ? 'Auto' : 'Auto-Opt'}
      </button>
      <button
        type="button"
        className={`quick-auto${s.settings.zoom > 1.05 ? ' on' : ''}`}
        aria-pressed={s.settings.zoom > 1.05}
        data-tip="Zoom HD 2×"
        onClick={() => s.setSettings({ zoom: toggleHdZoom(s.settings.zoom) })}
      >
        {s.settings.zoom > 1.05 ? `${s.settings.zoom.toFixed(1)}×` : docked ? '2×' : 'Zoom 2×'}
      </button>
      {s.modality === 'm-mode' && (
        <>
          <i className="quick-sep" aria-hidden="true" />
          <button
            type="button"
            className={`quick-auto${s.anatomicalMmode.enabled ? ' on' : ''}`}
            aria-pressed={s.anatomicalMmode.enabled}
            data-tip="Modo M Anatómico ajustable (AMM)"
            onClick={() => s.setAnatomicalMmode({ enabled: !s.anatomicalMmode.enabled })}
          >
            {docked ? 'AMM' : 'Anatómico'}
          </button>
          {s.anatomicalMmode.enabled && (
            <Stepper
              label="Áng."
              value={`${Math.round(s.anatomicalMmode.angleDeg) > 0 ? '+' : ''}${Math.round(s.anatomicalMmode.angleDeg)}°`}
              less="Rotar AMM −5°"
              more="Rotar AMM +5°"
              onLess={() =>
                s.setAnatomicalMmode({
                  angleDeg: Math.max(-90, Math.round(s.anatomicalMmode.angleDeg) - 5),
                })
              }
              onMore={() =>
                s.setAnatomicalMmode({
                  angleDeg: Math.min(90, Math.round(s.anatomicalMmode.angleDeg) + 5),
                })
              }
            />
          )}
        </>
      )}
      {sweep}
    </div>
  );
}

/** Strip sweep speed chip: one click cycles 25 → 50 → 100 mm/s; lit when it is off the 50 mm/s default. */
function SweepButton(props: { mmPerS: number; docked?: boolean; onChange: (mmPerS: number) => void }) {
  const n = props.mmPerS;
  return (
    <>
      <i className="quick-sep" aria-hidden="true" />
      <button
        type="button"
        className={`quick-auto quick-mono${n !== 50 ? ' on' : ''}`}
        aria-label={`Velocidad de barrido ${n} mm/s`}
        data-tip="Barrido (25 / 50 / 100 mm/s)"
        onClick={() => props.onChange(cycleSweepSpeed(n))}
      >
        {props.docked ? `${n}` : `${n} mm/s`}
      </button>
    </>
  );
}

function Stepper(props: {
  label: string;
  value: string;
  less: string;
  more: string;
  onLess: () => void;
  onMore: () => void;
  lessIcon?: ReactNode;
  moreIcon?: ReactNode;
}) {
  return (
    <span className="quick-stepper">
      <span className="quick-label">{props.label}</span>
      <button
        type="button"
        className="icon-btn"
        aria-label={props.less}
        data-tip={props.less}
        onClick={props.onLess}
      >
        {props.lessIcon ?? <IconMinus size={13} />}
      </button>
      <span className="quick-value" aria-live="polite">
        {props.value}
      </span>
      <button
        type="button"
        className="icon-btn"
        aria-label={props.more}
        data-tip={props.more}
        onClick={props.onMore}
      >
        {props.moreIcon ?? <IconPlus size={13} />}
      </button>
    </span>
  );
}
