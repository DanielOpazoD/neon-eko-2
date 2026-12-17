import { useSimStore } from '@/app/store';
import { modePolicy } from '@/app/modePolicy';
import { InfoTip } from './controls';

/** `level` names the PSAX level alongside «PSAX», so «PSAX» alone never stands for one view. */
export type Preset = {
  id: string;
  label: string;
  level?: string;
  sub: string;
  title: string;
  wide?: boolean;
};

export type ViewWindowGroup = {
  id: 'parasternal' | 'apical' | 'subcostal';
  label: string;
  views: readonly Preset[];
};

/**
 * All 13 canonical TTE views organized by real acoustic window (ASE/EACVI scan sequence),
 * with PLAX and all four PSAX short-axis levels (Ao, MV, pap., ápex) immediately visible as
 * first-class protagonists without folding standard views behind a «Más vistas» disclosure.
 */
export const VIEW_GROUPS: readonly ViewWindowGroup[] = [
  {
    id: 'parasternal',
    label: 'Paraesternal',
    views: [
      { id: 'plax', label: 'PLAX', sub: 'Eje largo', title: 'Paraesternal eje largo', wide: true },
      { id: 'psax-av', label: 'PSAX', level: 'Ao', sub: 'Válv. aórtica', title: 'Paraesternal eje corto, válvula aórtica' },
      { id: 'psax-mv', label: 'PSAX', level: 'MV', sub: 'Nivel mitral', title: 'Paraesternal eje corto, nivel mitral' },
      { id: 'psax-pm', label: 'PSAX', level: 'pap.', sub: 'M. papilares', title: 'Desde PLAX gira 90° en sentido horario hasta el eje corto papilar' },
      { id: 'psax-apex', label: 'PSAX', level: 'ápex', sub: 'Nivel apical', title: 'Paraesternal eje corto, nivel apical' },
    ],
  },
  {
    id: 'apical',
    label: 'Apical',
    views: [
      { id: 'a4c', label: 'A4C', sub: '4 cám.', title: 'Apical cuatro cámaras' },
      { id: 'a5c', label: 'A5C', sub: '5 cám.', title: 'A4C con tilt anterior hasta ver el TSVI y las cuatro cavidades' },
      { id: 'a2c', label: 'A2C', sub: '2 cám.', title: 'Apical dos cámaras' },
      { id: 'a3c', label: 'A3C', sub: '3 cám.', title: 'Apical tres cámaras (eje largo)' },
      { id: 'rv-focused', label: 'VD', sub: 'Enfocada en VD', title: 'Apical enfocada en ventrículo derecho', wide: true },
    ],
  },
  {
    id: 'subcostal',
    label: 'Subcostal y supraesternal',
    views: [
      { id: 'subcostal-4c', label: 'SC 4C', sub: '4 cámaras', title: 'Subcostal cuatro cámaras' },
      { id: 'subcostal-ivc', label: 'VCI', sub: 'Cava inf.', title: 'Subcostal vena cava inferior' },
      { id: 'suprasternal-arch', label: 'SSN', sub: 'Arco Ao', title: 'Supraesternal arco aórtico' },
    ],
  },
];

/** Flat list of all prominent canonical views (all 13 immediately visible). */
export const CORE_VIEWS: Preset[] = VIEW_GROUPS.flatMap((g) => [...g.views]);

/** Retained empty for callers/tests inspecting the legacy core+extra partition. */
export const EXTRA_VIEWS: Preset[] = [];

function PresetButton({ id, label, level, sub, title, wide, done }: Preset & { done: boolean }) {
  const disabled = useSimStore((s) => !modePolicy(s.mode).presetsEnabled);
  const active = useSimStore((s) => modePolicy(s.mode).presetsEnabled && s.targetViewId === id);
  const start = useSimStore((s) => s.startPresetView);
  const isPsax = Boolean(level);
  const fullLabel = level ? `${label} ${level}` : label;
  const classes = [
    active ? 'active' : '',
    done ? 'done' : '',
    wide ? 'preset-wide' : '',
    isPsax ? 'preset-psax' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <button
      type="button"
      className={classes}
      disabled={disabled}
      aria-label={`${fullLabel} — ${sub}`}
      data-tip={disabled ? undefined : done ? `${title} · adquirida` : title}
      onClick={() => start(id, { byLearner: true })}
      aria-pressed={active}
    >
      <span className="preset-label">
        {label}
        {level && <span className="preset-level"> {level}</span>}
      </span>
      <span className="preset-sub-label">{sub}</span>
      {done && (
        <span className="preset-done-mark" aria-hidden="true">
          ✓
        </span>
      )}
    </button>
  );
}

export function PresetViews() {
  const mode = useSimStore((s) => s.mode);
  const viewProgress = useSimStore((s) => s.viewProgress);
  const measurements = useSimStore((s) => s.measurements);
  const policy = modePolicy(mode);
  const disabled = !policy.presetsEnabled;
  const showProgress = policy.showViewFeedback && !disabled;

  const isViewDone = (id: string) =>
    showProgress &&
    ((viewProgress[id] ?? 0) >= 70 || measurements.some((m) => m.sourceViewId === id));

  return (
    <div className="section">
      <h4>
        Vistas
        {!disabled && (
          <InfoTip text="Mueve la sonda de forma continua hasta la ventana elegida; luego puedes afinarla manualmente." />
        )}
      </h4>
      {disabled && <div className="protocol-cap">No disponibles en modo examen</div>}
      <div className="view-groups">
        {VIEW_GROUPS.map((group) => (
          <div
            key={group.id}
            className="view-group"
            role="group"
            aria-labelledby={`view-group-${group.id}`}
          >
            <div id={`view-group-${group.id}`} className="view-group-cap">
              {group.label}
            </div>
            <div className={`preset-grid view-grid-${group.id}`}>
              {group.views.map((p) => (
                <PresetButton key={p.id} {...p} done={isViewDone(p.id)} />
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
