import { useEffect, useMemo, useState } from 'react';
import { useHudStore, useSegmentHover, useSegmentOrientation, useSimStore } from '@/app/store';
import { useShallow } from 'zustand/shallow';
import { SteadySegments } from '@/app/steadySegments';
import { loadCaseById } from '@/cases';
import { InfoTip } from './controls';
import { modePolicy } from '@/app/modePolicy';
import { aha17Info, LV_AHA17, type LvSegmentInfo } from '@/clinical/segmentation/catalog';
import { computeLvStrain, strainFillCss, strainTextColor } from '@/simulator/hemodynamics/lvStrain';
import type { SegmentCoverage } from '@/simulator/view-recognition/segmentCoverage';
import { getViewTarget } from '@/simulator/windows/viewDefinitions';
import { Segmented, Toggle } from './controls';
import { SEGMENT_RGB, segmentCss, segmentNames, type SegmentModelChoice } from './segmentMap';
import { coverageText, REASON_ES } from './segmentCoverage';
export { coverageText };

type BullseyeMode = 'anatomy' | 'strain';

/**
 * LV segment panel (decision 152): the polar map of the model the learner picks — anatomical AHA 17 with the apex cap
 * in the centre, or the 16-segment wall-motion model whose four apical segments reach the centre — coloured by what
 * the current plane shows of each segment, an inspector for the selected one, and the same selection as the cut map.
 * What the plane shows comes from the view analysis (`segmentCoverage`): the tissue the beam crosses, not the view's
 * name. The polar map follows the usual display convention: anterior up, septum left, lateral right, inferior down.
 * Decision 242: the panel says it in fewer words and less room — the colour key carries the segments of each state,
 * the explanations live in the tips, the map is drawn smaller.
 */
const LEVEL_ES: Record<LvSegmentInfo['level'], string> = {
  basal: 'basal',
  mid: 'medio',
  apical: 'apical',
  cap: 'casquete apical',
};
const TERRITORY_ES: Record<LvSegmentInfo['coronaryTerritoryHint'], string> = {
  LAD: 'descendente anterior',
  RCA: 'coronaria derecha',
  LCx: 'circunfleja',
  'LAD/variable': 'descendente anterior, variable',
};

const SIZE = 176;
const C = SIZE / 2;
const R = 72;

function polar(r: number, thetaDeg: number): [number, number] {
  const t = (thetaDeg * Math.PI) / 180;
  return [C - r * Math.sin(t), C - r * Math.cos(t)];
}

/** Annular wedge between radii ri < ro and display angles t0 < t1 (counter-clockwise, toward the septum). */
function wedgePath(ri: number, ro: number, t0: number, t1: number): string {
  const [x0, y0] = polar(ro, t0);
  const [x1, y1] = polar(ro, t1);
  const large = t1 - t0 > 180 ? 1 : 0;
  if (ri <= 0) return `M${C},${C} L${x0},${y0} A${ro},${ro} 0 ${large} 0 ${x1},${y1} Z`;
  const [x2, y2] = polar(ri, t1);
  const [x3, y3] = polar(ri, t0);
  return `M${x0},${y0} A${ro},${ro} 0 ${large} 0 ${x1},${y1} L${x2},${y2} A${ri},${ri} 0 ${large} 1 ${x3},${y3} Z`;
}

/** Ring radii (fractions of R) of each level in each model. */
function ringOf(level: LvSegmentInfo['level'], model: SegmentModelChoice): [number, number] {
  if (level === 'basal') return [0.72, 1];
  if (level === 'mid') return [0.45, 0.72];
  if (level === 'apical') return model === 'LV_16' ? [0, 0.45] : [0.2, 0.45];
  return [0, 0.2];
}

/**
 * The wall of the polar map nearest an angle of the map (degrees from anterior, counter-clockwise toward the septum),
 * read on the mid ring: where the top of a short-axis image falls on the map (decision 181).
 */
export function wallAtPolarAngle(deg: number): string {
  let best = 7,
    bestD = Infinity;
  for (let id = 7; id <= 12; id++) {
    const c = aha17Info(id)!.polarCentreDeg!;
    const d = Math.abs(((((deg - c + 180) % 360) + 360) % 360) - 180);
    if (d < bestD) {
      bestD = d;
      best = id;
    }
  }
  return aha17Info(best)!.wall;
}

const textOn = (id: number): string => {
  const c = SEGMENT_RGB[id] ?? [0, 0, 0];
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] > 140 ? '#0b0e12' : '#ffffff';
};

const formatStrainPct = (v: number): string => {
  const norm = Math.round(v * 10) / 10 || 0;
  const sign = norm > 0 ? '+' : norm < 0 ? '−' : '';
  return `${sign}${Math.abs(norm).toFixed(1).replace('.', ',')} %`;
};

const formatStrainCell = (v: number): string => {
  const r = Math.round(v) || 0;
  return r > 0 ? `+${r}` : r < 0 ? `−${Math.abs(r)}` : '0';
};

export function SegmentPanel() {
  const { view, timeS, rrS, frozenAcq } = useHudStore(
    useShallow((h) => ({
      view: h.hud?.view ?? null,
      timeS: h.hud?.timeS ?? 0,
      rrS: h.hud?.rrS ?? 1,
      frozenAcq: h.hud?.frozen ? (h.hud.acquisition ?? null) : null,
    })),
  );
  // the window's segments, steady over its beat (decision 342): a holder per mounted panel
  const [steady] = useState(() => new SteadySegments());
  // the window: what decides which segments the plane holds (the frame's own phase does not)
  const { caseId, probe, patient, settings, modality } = useSimStore(
    useShallow((s) => ({
      caseId: s.caseId,
      probe: s.probe,
      patient: s.patient,
      settings: s.settings,
      modality: s.modality,
    })),
  );
  const acqCaseId = frozenAcq?.caseId ?? caseId;
  const acqProbe = frozenAcq?.probe ?? probe;
  const acqPatient = frozenAcq?.patient ?? patient;
  const acqSettings = frozenAcq?.settings ?? settings;
  const acqModality = frozenAcq?.modality ?? modality;
  const windowKey = useMemo(
    () => JSON.stringify([acqCaseId, acqProbe, acqPatient, acqSettings, acqModality]),
    [acqCaseId, acqProbe, acqPatient, acqSettings, acqModality],
  );
  const mode = useSimStore((s) => s.mode);
  const model = useSimStore((s) => s.ui.segmentModel);
  const selected = useSimStore((s) => s.ui.selectedSegment);
  const navSegments = useSimStore((s) => s.ui.navSegments);
  const hovered = useSegmentHover((h) => h.id);
  const setHover = useSegmentHover((h) => h.setHover);
  const upDeg = useSegmentOrientation((o) => o.upDeg);
  const insertions = useSegmentOrientation((o) => o.insertions);
  const setUi = useSimStore((s) => s.setUi);
  const hintsEnabled = modePolicy(mode).hintsEnabled;
  const [bullseyeMode, setBullseyeMode] = useState<BullseyeMode>('anatomy');
  useEffect(() => {
    if (!hintsEnabled && bullseyeMode !== 'anatomy') setBullseyeMode('anatomy');
  }, [hintsEnabled, bullseyeMode]);
  const strainMap = useMemo(
    () => (hintsEnabled ? computeLvStrain(loadCaseById(acqCaseId)) : null),
    [hintsEnabled, acqCaseId],
  );
  if (!hintsEnabled || !strainMap) return null;
  const held = view
    ? steady.push(windowKey, {
        aha17: view.segments.aha17,
        lv16: view.segments.lv16,
        timeS,
        rrS,
      })
    : null;
  const isStrain = bullseyeMode === 'strain';
  const activeModel: SegmentModelChoice = isStrain ? 'LV_AHA17' : model;
  const effectiveSelected = activeModel === 'LV_16' && selected === 17 ? null : selected;
  const coverage = held ? (activeModel === 'LV_AHA17' ? held.aha17 : held.lv16) : [];
  const covOf = (id: number) => coverage.find((c) => c.segmentId === id);
  const strainOf = (id: number) => strainMap.segments[id - 1];
  const segments = LV_AHA17.filter((s) => activeModel === 'LV_AHA17' || s.id !== 17);
  const select = (id: number | null) => setUi({ selectedSegment: id === effectiveSelected ? null : id });
  const switchBullseyeMode = (next: BullseyeMode) => {
    setBullseyeMode(next);
    if (next === 'strain' && model !== 'LV_AHA17') {
      // Keep 3D heart / cut-map segment model aligned with the 17-segment ASE Bull's-Eye
      setUi({ segmentModel: 'LV_AHA17' });
    } else if (next === 'anatomy' && model === 'LV_16' && selected === 17) {
      setUi({ selectedSegment: null });
    }
  };
  const assessable = coverage.filter((c) => c.assessable).map((c) => c.segmentId);
  const partial = coverage.filter((c) => c.inPlane && !c.assessable);
  const info = effectiveSelected ? aha17Info(effectiveSelected) : null;
  const names = effectiveSelected ? segmentNames(effectiveSelected, activeModel) : null;
  const cov = effectiveSelected ? covOf(effectiveSelected) : undefined;
  const selStrain = effectiveSelected ? strainOf(effectiveSelected) : undefined;
  return (
    <div className="segment-panel" aria-label="Segmentos del ventrículo izquierdo">
      <div className="segment-mode-row">
        <Segmented<BullseyeMode>
          ariaLabel="Modo del mapa polar"
          value={bullseyeMode}
          onChange={switchBullseyeMode}
          options={[
            {
              id: 'anatomy',
              label: 'Segmentos',
              title: 'Cobertura anatómica de segmentos del VI en el plano ecográfico actual',
            },
            {
              id: 'strain',
              label: 'Strain · GLS',
              title: 'Mapa polar ASE/EACVI de strain longitudinal pico sistólico (17 segmentos) y GLS del modelo biomecánico',
            },
          ]}
        />
      </div>
      {!isStrain && (
        <div className="segment-controls">
          <Segmented<SegmentModelChoice>
            ariaLabel="Modelo de segmentación"
            value={model}
            onChange={(m) =>
              setUi({
                segmentModel: m,
                selectedSegment: m === 'LV_16' && selected === 17 ? null : selected,
              })
            }
            options={[
              {
                id: 'LV_AHA17',
                label: '17 · anatómico',
                title:
                  'AHA 17 segmentos: identidad anatómica; el 17 es el casquete apical, sin cavidad',
              },
              {
                id: 'LV_16',
                label: '16 · motilidad',
                title:
                  'Modelo de 16 segmentos para la motilidad regional: los cuatro apicales cubren todo el ápex',
              },
            ]}
          />
          <Toggle
            label="Colorear"
            ariaLabel="Colorear segmentos en el corte y el corazón 3D"
            value={navSegments}
            onChange={(v) =>
              setUi({ navSegments: v, navSplit: v ? true : useSimStore.getState().ui.navSplit })
            }
            title="El mapa del corte y el corazón 3D colorean el miocardio del VI según el segmento de cada tejido; el corte además numera los que atraviesa el plano"
          />
        </div>
      )}
      <svg
        className={isStrain ? 'bullseye bullseye-strain' : 'bullseye'}
        viewBox={`0 0 ${SIZE} ${SIZE}`}
        width={SIZE}
        height={SIZE}
        role="group"
        aria-label={
          isStrain
            ? `Mapa polar de strain longitudinal (GLS ${formatStrainPct(strainMap.glsPct)}): anterior arriba, septo a la izquierda`
            : `Mapa polar, modelo de ${activeModel === 'LV_AHA17' ? '17' : '16'} segmentos: anterior arriba, septo a la izquierda`
        }
        onKeyDown={(e) => {
          if (e.key === 'Escape') setUi({ selectedSegment: null });
        }}
      >
        {segments.map((s) => {
          const c = covOf(s.id);
          const segStrain = strainOf(s.id);
          const state = isStrain
            ? 'ok'
            : !c
              ? 'unknown'
              : c.assessable
                ? 'ok'
                : c.inPlane
                  ? 'partial'
                  : 'out';
          const [fi, fo] = ringOf(s.level, activeModel);
          const isSel = effectiveSelected === s.id;
          const strainStr = segStrain ? formatStrainPct(segStrain.strainPct) : '—';
          const label = isStrain
            ? `Segmento ${s.id}, ${segmentNames(s.id, activeModel).es}: strain ${strainStr}${segStrain?.delayed ? ' (acortamiento postsistólico)' : ''}`
            : `Segmento ${s.id}, ${segmentNames(s.id, activeModel).es}: ${coverageText(c)}`;
          const [tx, ty] =
            s.polarCentreDeg === null ? [C, C] : polar(((fi + fo) / 2) * R, s.polarCentreDeg);
          const fill = isStrain && segStrain
            ? strainFillCss(segStrain.strainPct)
            : state === 'ok'
              ? segmentCss(s.id)
              : state === 'partial'
                ? segmentCss(s.id)
                : '#262c36';
          const fgText = isStrain && segStrain
            ? strainTextColor(segStrain.strainPct)
            : state === 'ok'
              ? textOn(s.id)
              : state === 'partial'
                ? '#ffffff'
                : '#8b95a5';
          const cellText = isStrain && segStrain ? formatStrainCell(segStrain.strainPct) : String(s.id);
          return (
            <g
              key={s.id}
              role="button"
              tabIndex={0}
              aria-pressed={isSel}
              aria-label={label}
              className={`bullseye-seg ${state}${isSel ? ' selected' : ''}${hovered === s.id ? ' hovered' : ''}`}
              onClick={() => select(s.id)}
              onMouseEnter={() => setHover(s.id, 'polar')}
              onMouseLeave={() => setHover(null, 'polar')}
              onFocus={() => setHover(s.id, 'polar')}
              onBlur={() => setHover(null, 'polar')}
              onKeyDown={(e) => {
                // Space is the freeze everywhere (decision 244): Enter selects
                if (e.key === 'Enter') {
                  e.preventDefault();
                  select(s.id);
                }
              }}
            >
              <title>{label}</title>
              {s.polarCentreDeg === null ? (
                <circle
                  cx={C}
                  cy={C}
                  r={fo * R}
                  fill={fill}
                  fillOpacity={!isStrain && state === 'partial' ? 0.35 : 1}
                />
              ) : (
                <path
                  d={wedgePath(
                    fi * R,
                    fo * R,
                    s.polarCentreDeg - s.polarWidthDeg! / 2,
                    s.polarCentreDeg + s.polarWidthDeg! / 2,
                  )}
                  fill={fill}
                  fillOpacity={!isStrain && state === 'partial' ? 0.35 : 1}
                />
              )}
              <text
                x={tx}
                y={ty}
                textAnchor="middle"
                dominantBaseline="central"
                fill={fgText}
              >
                {cellText}
              </text>
            </g>
          );
        })}
        {upDeg !== null && !isStrain && (
          <path
            className="bullseye-up"
            d={(() => {
              const [x0, y0] = polar(R + 2, upDeg);
              const [x1, y1] = polar(R + 12, upDeg - 5);
              const [x2, y2] = polar(R + 12, upDeg + 5);
              return `M${x0},${y0} L${x1},${y1} L${x2},${y2} Z`;
            })()}
            fill="#ffffff"
            stroke="#0b0e12"
            strokeWidth={1}
          >
            <title>Arriba en la imagen (hacia la sonda)</title>
          </path>
        )}
        <text x={C} y={10} className="bullseye-dir" textAnchor="middle">
          anterior
        </text>
        <text x={C} y={SIZE - 4} className="bullseye-dir" textAnchor="middle">
          inferior
        </text>
        <text
          x={11}
          y={C}
          className="bullseye-dir"
          textAnchor="middle"
          transform={`rotate(-90 11 ${C})`}
        >
          septo
        </text>
        <text
          x={SIZE - 11}
          y={C}
          className="bullseye-dir"
          textAnchor="middle"
          transform={`rotate(90 ${SIZE - 11} ${C})`}
        >
          lateral
        </text>
      </svg>
      {/* In Strain mode show ASE/EACVI GLS summary + diverging scale; otherwise anatomical plane coverage */}
      {isStrain ? (
        <div className="gls-summary" aria-live="polite">
          <div className="gls-kpi">
            <span className="gls-value">GLS {formatStrainPct(strainMap.glsPct)}</span>
            <span className={`gls-badge ${strainMap.category}`}>
              {strainMap.categoryLabelEs}
            </span>
            <InfoTip text="Strain longitudinal pico sistólico de 17 segmentos derivado de la biomecánica del modelo (ASE/EACVI: normal ≤ −18 %, limítrofe −16 a −18 %, reducido > −16 %)." />
          </div>
          <div className="gls-scale" aria-hidden="true">
            <div className="gls-bar-wrap">
              <i className="gls-bar" />
              <i className="gls-zero-tick" />
            </div>
            <div className="gls-ticks">
              <span>−20 %</span>
              <span className="gls-zero-lbl">0</span>
              <span>+10 %</span>
            </div>
          </div>
        </div>
      ) : (
        <ul className="bullseye-legend" aria-live="polite">
          {view ? (
            <>
              <li>
                <i className="sw ok" /> evaluables {assessable.length ? assessable.join(', ') : '—'}
              </li>
              {partial.length > 0 && (
                <li
                  data-tip={`En el plano, sin evaluar: ${partial
                    .map(
                      (p) =>
                        `${p.segmentId} (${(p.reason ? REASON_ES[p.reason] : '').replace(/^en el plano(?:,\s*|\s+)/, '')})`,
                    )
                    .join(', ')}`}
                >
                  <i className="sw partial" /> parciales {partial.map((p) => p.segmentId).join(', ')}
                </li>
              )}
              <li>
                <i className="sw out" /> fuera del plano
              </li>
            </>
          ) : (
            <li>Analizando el corte…</li>
          )}
        </ul>
      )}
      {upDeg !== null && !isStrain && (
        <div className="small segment-orientation">
          ▲ arriba: pared {wallAtPolarAngle(upDeg)}
          <InfoTip
            text={`El triángulo del mapa marca la pared que queda arriba en la imagen. En un eje corto la posición horaria depende de la ventana; los segmentos se reconocen por las inserciones del VD.${
              insertions
                ? ' Los triángulos ámbar de la imagen marcan esas inserciones: el tabique (2, 3, 8 y 9) queda entre ellas.'
                : ''
            }`}
          />
        </div>
      )}
      {info && names && (
        <div className="segment-inspector" aria-live="polite">
          <div className="segment-title">
            <span
              className="segment-chip"
              style={
                isStrain && selStrain
                  ? { background: strainFillCss(selStrain.strainPct), color: strainTextColor(selStrain.strainPct) }
                  : { background: segmentCss(info.id), color: textOn(info.id) }
              }
            >
              {info.id}
            </span>
            <b>{names.es}</b>
            <span className="small"> · {names.en}</span>
          </div>
          <dl>
            {isStrain && selStrain && (
              <>
                <dt>Strain pico</dt>
                <dd>
                  <b>{formatStrainPct(selStrain.strainPct)}</b>
                  {selStrain.delayed ? ' · acortamiento postsistólico' : ''}
                </dd>
              </>
            )}
            <dt>Nivel</dt>
            <dd>
              {LEVEL_ES[info.level]}
              {activeModel === 'LV_16' && info.level === 'apical'
                ? ' (con el casquete de su cuadrante)'
                : ''}
            </dd>
            <dt>Vistas</dt>
            <dd>
              {info.canonicalViews.length
                ? info.canonicalViews.map((v) => getViewTarget(v).name).join(', ')
                : 'ninguna propia: se ve en cortes apicales que alcanzan el ápex'}
            </dd>
            <dt>Corte</dt>
            <dd>
              {coverageText(cov)}
              {cov && cov.inPlane
                ? ` · ${cov.areaCm2.toFixed(1).replace('.', ',')} cm², ${cov.lengthCm.toFixed(1).replace('.', ',')} cm${
                    cov.borderContrast !== null
                      ? `, contraste del borde ${cov.borderContrast > 0 ? '+' : ''}${cov.borderContrast}`
                      : ''
                  }`
                : ''}
            </dd>
            <dt>Territorio</dt>
            <dd data-tip="Territorio coronario habitual: orientativo, la irrigación varía">
              {TERRITORY_ES[info.coronaryTerritoryHint]} (orientativo)
            </dd>
            {activeModel === 'LV_AHA17' && info.id === 17 && !isStrain && (
              <>
                <dt>Motilidad</dt>
                <dd>no se puntúa (en el de 16, el ápex va en 13–16)</dd>
              </>
            )}
          </dl>
        </div>
      )}
    </div>
  );
}
