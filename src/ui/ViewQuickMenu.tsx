import { examClosed, modePolicy } from '@/app/modePolicy';
import { useSimStore } from '@/app/store';
import { useShallow } from 'zustand/shallow';
import { useQuickPicker } from './useQuickPicker';

export interface QuickViewOption {
  id: string;
  label: string;
  sub: string;
  title: string;
  wide?: boolean;
}

export interface QuickViewGroup {
  id: 'parasternal' | 'apical' | 'subcostal';
  label: string;
  views: readonly QuickViewOption[];
}

export const QUICK_VIEW_GROUPS: readonly QuickViewGroup[] = [
  {
    id: 'parasternal',
    label: 'Paraesternal',
    views: [
      { id: 'plax', label: 'PLAX', sub: 'eje largo', title: 'Paraesternal eje largo', wide: true },
      { id: 'psax-av', label: 'PSAX', sub: 'aórtica', title: 'Paraesternal eje corto (válvula aórtica)' },
      { id: 'psax-mv', label: 'PSAX', sub: 'mitral', title: 'Paraesternal eje corto (nivel mitral)' },
      { id: 'psax-pm', label: 'PSAX', sub: 'papilar', title: 'Paraesternal eje corto (músculos papilares)' },
      { id: 'psax-apex', label: 'PSAX', sub: 'ápex', title: 'Paraesternal eje corto (nivel apical)' },
    ],
  },
  {
    id: 'apical',
    label: 'Apical',
    views: [
      { id: 'a4c', label: 'A4C', sub: '4 cám.', title: 'Apical cuatro cámaras' },
      { id: 'a5c', label: 'A5C', sub: '5 cám.', title: 'A4C con tilt anterior hasta ver el TSVI y las cuatro cavidades' },
      { id: 'a2c', label: 'A2C', sub: '2 cám.', title: 'Apical dos cámaras' },
      { id: 'a3c', label: 'A3C', sub: '3 cám.', title: 'Apical tres cámaras' },
      { id: 'rv-focused', label: 'VD', sub: 'apical', title: 'Apical enfocada en VD', wide: true },
    ],
  },
  {
    id: 'subcostal',
    label: 'Subcostal y supraesternal',
    views: [
      { id: 'subcostal-4c', label: 'SC 4C', sub: 'subcostal', title: 'Subcostal cuatro cámaras' },
      { id: 'subcostal-ivc', label: 'SC VCI', sub: 'cava inf.', title: 'Subcostal vena cava inferior' },
      { id: 'suprasternal-arch', label: 'SSN', sub: 'arco Ao', title: 'Supraesternal arco aórtico' },
    ],
  },
];

export const QUICK_VIEW_OPTIONS: readonly QuickViewOption[] = QUICK_VIEW_GROUPS.flatMap((g) => g.views);

/**
 * Compact 1-click view switcher popover anchored to either the on-image HUD view chip or the
 * MeasureTab context strip so the operator switches windows without leaving Medir or Doppler.
 * Strictly disabled/non-interactive in exam mode (`!presetsEnabled`).
 */
export function ViewQuickMenu(props: {
  /** Trigger contents (e.g. "Vista PLAX 95" or "PLAX"). */
  children: React.ReactNode;
  /** Visual placement of the popover relative to the trigger. */
  placement: 'up-right' | 'down-left';
  /** Dark-glass styling when mounted on top of the black ultrasound display. */
  dark?: boolean;
  /** Currently recognized view id for highlighting the active tile. */
  currentViewId: string | null;
}) {
  const s = useSimStore(
    useShallow((st) => ({
      mode: st.mode,
      examFinished: st.examFinished,
      targetViewId: st.targetViewId,
      startPresetView: st.startPresetView,
    })),
  );
  const { open, wrap, trigger, toggle, close, onKeyDown } = useQuickPicker();
  const allowed = modePolicy(s.mode).presetsEnabled && !examClosed(s);

  if (!allowed) {
    return <span className="view-picker-static">{props.children}</span>;
  }

  const activeId = props.currentViewId ?? s.targetViewId;

  return (
    <div className={`view-picker${props.dark ? ' dark' : ''}`} ref={wrap} onKeyDown={onKeyDown}>
      <button
        type="button"
        className={`view-picker-trigger${open ? ' open' : ''}`}
        ref={trigger}
        aria-haspopup="menu"
        aria-expanded={open}
        data-tip="Cambiar vista rápidamente sin salir de esta pestaña"
        onClick={toggle}
      >
        {props.children}
        <span className="view-picker-caret" aria-hidden="true">
          ▾
        </span>
      </button>
      {open && (
        <div
          className={`view-picker-pop ${props.placement}`}
          role="menu"
          aria-label="Cambiar vista ecográfica"
        >
          <div className="view-picker-groups" role="none">
            {QUICK_VIEW_GROUPS.map((group) => (
              <div
                key={group.id}
                className="view-picker-group"
                role="group"
                aria-labelledby={`vp-group-${group.id}`}
              >
                <div id={`vp-group-${group.id}`} className="view-picker-cap" aria-hidden="true">
                  {group.label}
                </div>
                <div className={`view-picker-grid vp-${group.id}`} role="none">
                  {group.views.map((v) => (
                    <button
                      key={v.id}
                      type="button"
                      role="menuitem"
                      tabIndex={-1}
                      aria-current={activeId === v.id || undefined}
                      className={`${activeId === v.id ? 'active' : ''}${v.wide ? ' vp-wide' : ''}`.trim()}
                      title={v.title}
                      aria-label={`${v.label} · ${v.sub}`}
                      onClick={() => {
                        s.startPresetView(v.id, { byLearner: true });
                        close();
                      }}
                    >
                      <span>{v.label}</span>
                      <small>{v.sub}</small>
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
