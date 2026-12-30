import { useEffect, useRef } from 'react';
import { useSimStore } from '@/app/store';
import { TORSO_GESTURES, visibleShortcuts } from '@/app/shortcuts';
import { modePolicy } from '@/app/modePolicy';

const IMAGE_GESTURES = [
  { keys: 'Arrastrar en 2D', action: 'Tilt ↕ y rock ↔' },
  { keys: 'Botón derecho + arrastrar', action: 'Lo mismo en todos los modos, sin mover los controles' },
  { keys: 'Shift + arrastrar', action: 'Deslizar la sonda' },
  { keys: 'Alt + arrastrar', action: 'Rotar la sonda ↔' },
  { keys: 'Rueda', action: 'Rotar 3° (10° con Shift)' },
  { keys: 'Alt + rueda', action: 'Ajustar la presión' },
  { keys: 'Ctrl/⌘ + rueda · pellizcar', action: 'Cambiar la profundidad' },
  { keys: 'Rueda en pausa', action: 'Recorrer el cine cuadro a cuadro' },
];

/**
 * The keyboard shortcuts as a sheet over the simulator (decision 185): opened with «?» or from the ⋯ menu, closed with
 * Escape, the backdrop or its button. Decision 188 adds the pointer gestures on the 3D navigator. The same table lives in the References screen; here it is one key away while the
 * learner scans.
 */
export function ShortcutsDialog() {
  const open = useSimStore((s) => s.ui.shortcutsOpen);
  const setUi = useSimStore((s) => s.setUi);
  const devTools = useSimStore((s) => modePolicy(s.mode).devToolsAllowed && s.ui.devMode);
  const closeRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (open) closeRef.current?.focus();
  }, [open]);
  if (!open) return null;
  const close = () => setUi({ shortcutsOpen: false });
  return (
    <div className="sheet-backdrop" onClick={close}>
      <div
        className="sheet shortcuts"
        role="dialog"
        aria-modal="true"
        aria-label="Atajos de teclado"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="sheet-head">
          <h3>Atajos de teclado</h3>
          <button ref={closeRef} className="ghost" onClick={close} aria-label="Cerrar">
            Cerrar
          </button>
        </div>
        <p className="small">
          Cada atajo tiene su control en pantalla. Con el foco en un campo o un control, la tecla va
          al control. Actúan en la pantalla del simulador; en las demás solo «?» y Esc.
        </p>
        <div className="sheet-cols">
          <section>
            <h4 className="sheet-sub">Teclado</h4>
            <table>
              <tbody>
                {visibleShortcuts(devTools).map((s) => (
                  <tr key={s.keys}>
                    <td>{chips(s.keys.split(' '))}</td>
                    <td>{s.action}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
          <section>
            <GestureTable title="Sobre la imagen" rows={IMAGE_GESTURES} />
            <GestureTable title="Ratón sobre el torso" rows={TORSO_GESTURES} />
          </section>
        </div>
      </div>
    </div>
  );
}

function GestureTable({ title, rows }: { title: string; rows: typeof IMAGE_GESTURES }) {
  return (
    <>
      <h4 className="sheet-sub">{title}</h4>
      <table>
        <tbody>
          {rows.map((g) => (
            <tr key={g.keys}>
              <td>{chips(g.keys.split(/ ([·+]) /), 'kbd gesture')}</td>
              <td>{g.action}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

/** Each key or gesture in its chip; the separators between them («·», «/», «+») stay as plain text. */
function chips(parts: string[], chip = 'kbd') {
  const keys = parts.filter(Boolean);
  // «+» joins two keys (Alt + ←) but is a key itself at either end («- / +»)
  const isSep = (k: string, i: number) =>
    k === '·' || k === '/' || (k === '+' && i > 0 && i < keys.length - 1);
  return keys.map((k, i) =>
    isSep(k, i) ? (
      <span key={i} className="sheet-sep">
        {k}
      </span>
    ) : (
      <kbd key={i} className={chip}>
        {k}
      </kbd>
    ),
  );
}
