import { useSimStore } from '@/app/store';
import { modePolicy } from '@/app/modePolicy';
import { InfoTip } from './controls';

/** `level` names the PSAX level in a smaller, muted face on the label's line, so «PSAX» alone never stands for one view. */
type Preset = { id: string; label: string; level?: string; title: string };

/** The 8 core clinical windows arranged in a compact 4×2 grid. */
export const CORE_VIEWS: Preset[] = [
  { id: 'plax', label: 'PLAX', title: 'Paraesternal eje largo' },
  { id: 'psax-av', label: 'PSAX', level: 'Ao', title: 'Paraesternal eje corto, válvula aórtica' },
  { id: 'a4c', label: 'A4C', title: 'Apical cuatro cámaras' },
  { id: 'a5c', label: 'A5C', title: 'A4C con tilt anterior hasta ver el TSVI y las cuatro cavidades' },
  { id: 'a2c', label: 'A2C', title: 'Apical dos cámaras' },
  { id: 'a3c', label: 'A3C', title: 'Apical tres cámaras (eje largo)' },
  { id: 'rv-focused', label: 'VD', title: 'Apical enfocada en ventrículo derecho' },
  { id: 'subcostal-ivc', label: 'VCI', title: 'Subcostal vena cava inferior' },
];

/** Less-frequent complementary windows folded under «Más vistas». */
export const EXTRA_VIEWS: Preset[] = [
  { id: 'psax-mv', label: 'PSAX', level: 'MV', title: 'Paraesternal eje corto, nivel mitral' },
  { id: 'psax-pm', label: 'PSAX', level: 'pap.', title: 'Desde PLAX gira 90° en sentido horario hasta el eje corto papilar' },
  { id: 'psax-apex', label: 'PSAX', level: 'ápex', title: 'Paraesternal eje corto, nivel apical' },
  { id: 'subcostal-4c', label: 'SC 4C', title: 'Subcostal cuatro cámaras' },
  { id: 'suprasternal-arch', label: 'SSN', title: 'Supraesternal arco aórtico' },
];

const EXTRA_IDS = new Set(EXTRA_VIEWS.map((v) => v.id));

function PresetButton({ id, label, level, title, done }: Preset & { done: boolean }) {
  const disabled = useSimStore((s) => !modePolicy(s.mode).presetsEnabled);
  const active = useSimStore((s) => s.targetViewId === id);
  const start = useSimStore((s) => s.startPresetView);
  return (
    <button
      type="button"
      className={`${active ? 'active' : ''}${done ? ' done' : ''}`.trim()}
      disabled={disabled}
      data-tip={disabled ? undefined : done ? `${title} · adquirida` : title}
      onClick={() => start(id, { byLearner: true })}
      aria-pressed={active}
    >
      <span className="preset-label">
        {label}
        {level && <small className="preset-level"> {level}</small>}
      </span>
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
  const targetViewId = useSimStore((s) => s.targetViewId);
  const viewProgress = useSimStore((s) => s.viewProgress);
  const measurements = useSimStore((s) => s.measurements);
  const policy = modePolicy(mode);
  const disabled = !policy.presetsEnabled;
  const showProgress = policy.showViewFeedback && !disabled;
  const extraActive = targetViewId !== null && EXTRA_IDS.has(targetViewId);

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
      <div className="preset-grid core">
        {CORE_VIEWS.map((p) => (
          <PresetButton key={p.id} {...p} done={isViewDone(p.id)} />
        ))}
      </div>
      <details className="adv" open={extraActive || undefined}>
        <summary>Más vistas ({EXTRA_VIEWS.length})</summary>
        <div className="preset-grid secondary" style={{ marginTop: 6 }}>
          {EXTRA_VIEWS.map((p) => (
            <PresetButton key={p.id} {...p} done={isViewDone(p.id)} />
          ))}
        </div>
      </details>
    </div>
  );
}
