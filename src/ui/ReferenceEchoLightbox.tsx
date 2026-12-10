import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import {
  VIEW_REFERENCE_GALLERY,
  type ReferenceEchoId,
} from './viewReferenceAtlas';

/**
 * Native modal lightbox displaying the bundled clinical reference echocardiograms
 * so learners can inspect authentic ultrasound anatomy and switch between the 6 core views.
 */
export function ReferenceEchoLightbox({
  initialId,
  onClose,
}: {
  initialId: ReferenceEchoId;
  onClose: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [activeId, setActiveId] = useState<ReferenceEchoId>(initialId);

  useLayoutEffect(() => {
    const dialog = ref.current;
    const invoker = document.activeElement;
    dialog?.showModal();
    return () => {
      dialog?.close();
      if (invoker instanceof HTMLElement && invoker.isConnected) {
        invoker.focus({ preventScroll: true });
      }
    };
  }, []);

  const idx = Math.max(
    0,
    VIEW_REFERENCE_GALLERY.findIndex((item) => item.id === activeId),
  );
  const item = VIEW_REFERENCE_GALLERY[idx] ?? VIEW_REFERENCE_GALLERY[0]!;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        const prev = VIEW_REFERENCE_GALLERY[(idx - 1 + VIEW_REFERENCE_GALLERY.length) % VIEW_REFERENCE_GALLERY.length]!;
        setActiveId(prev.id);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        const next = VIEW_REFERENCE_GALLERY[(idx + 1) % VIEW_REFERENCE_GALLERY.length]!;
        setActiveId(next.id);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [idx]);

  return (
    <dialog
      ref={ref}
      className="ref-echo-lightbox"
      aria-labelledby="ref-echo-lightbox-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === ref.current) onClose();
      }}
    >
      <header className="ref-echo-lb-head">
        <div>
          <h2 id="ref-echo-lightbox-title">{item.title}</h2>
          <p className="ref-echo-lb-sub">{item.windowLabel}</p>
        </div>
        <button type="button" className="ghost" onClick={onClose}>
          Cerrar
        </button>
      </header>

      <nav className="ref-echo-lb-tabs" aria-label="Vistas del atlas de referencia">
        {VIEW_REFERENCE_GALLERY.map((v) => (
          <button
            key={v.id}
            type="button"
            className={v.id === item.id ? 'ref-echo-tab active' : 'ref-echo-tab'}
            aria-pressed={v.id === item.id}
            onClick={() => setActiveId(v.id)}
          >
            {v.shortLabel}
          </button>
        ))}
      </nav>

      <div className="ref-echo-lb-body">
        <div className="ref-echo-lb-stage">
          <img
            src={item.src}
            alt={`Ecocardiograma clínico de referencia — ${item.title}`}
            referrerPolicy="no-referrer"
          />
        </div>
        <aside className="ref-echo-lb-info">
          <p className="ref-echo-lb-caption">{item.caption}</p>
          <div className="ref-echo-lb-block">
            <h3>Estructuras clave</h3>
            <ul className="ref-echo-legend">
              {item.legend.map((entry) => (
                <li key={entry.code}>
                  <strong>{entry.code}</strong>
                  <span>{entry.label}</span>
                </li>
              ))}
            </ul>
          </div>
          <div className="ref-echo-lb-block">
            <h3>Qué buscar en tu corte</h3>
            <ul className="ref-echo-checklist">
              {item.checklist.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
          </div>
        </aside>
      </div>
    </dialog>
  );
}
