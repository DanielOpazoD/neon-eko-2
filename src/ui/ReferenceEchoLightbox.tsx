import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { captureCompareStillDataUrl } from '@/app/exportImage';
import { modePolicy } from '@/app/modePolicy';
import { useHudStore, useSimStore } from '@/app/store';
import { IconCompare } from './icons';
import {
  VIEW_REFERENCE_GALLERY,
  type ReferenceEchoId,
} from './viewReferenceAtlas';

export interface CompareSnapshot {
  dataUrl: string;
  source: 'live' | 'capture';
  viewScore?: number | null;
}

/**
 * Resolves the user's simulated echocardiogram snapshot for side-by-side comparison:
 * prefers a live capture of the active simulator canvas, falling back to the latest study capture.
 */
export function resolveCompareSnapshot(
  captures: readonly { dataUrl: string; viewScore?: number | null }[],
  liveCapture: () => string | null = captureCompareStillDataUrl,
): CompareSnapshot | null {
  const live = liveCapture();
  if (live) return { dataUrl: live, source: 'live' };
  const last = captures[captures.length - 1];
  return last ? { dataUrl: last.dataUrl, source: 'capture', viewScore: last.viewScore ?? null } : null;
}

/**
 * Native modal lightbox displaying EchoTwin's bundled clinical reference echocardiograms, with a 1-click
 * side-by-side «Comparar» toggle placing the user's own current simulated cut next to the clinical reference.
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
  const [comparing, setComparing] = useState(false);
  const [userStill, setUserStill] = useState<CompareSnapshot | null>(null);
  const captures = useSimStore((s) => s.captures);
  const mode = useSimStore((s) => s.mode);
  const hudView = useHudStore((h) => h.hud?.tutorView ?? h.hud?.view ?? null);
  const hintsAllowed = modePolicy(mode).hintsEnabled;

  const refreshStill = useCallback(() => {
    const next = resolveCompareSnapshot(captures);
    if (next) setUserStill(next);
    else {
      setUserStill(null);
      setComparing(false);
    }
  }, [captures]);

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

  const toggleCompare = () => {
    if (!comparing) {
      const snap = resolveCompareSnapshot(captures);
      if (!snap) return;
      setUserStill(snap);
      setComparing(true);
    } else {
      setComparing(false);
    }
  };

  const canCompare = Boolean(userStill || captures.length > 0 || (typeof document !== 'undefined' && document.querySelector('canvas[aria-label="Imagen ecográfica simulada"]')));

  return (
    <dialog
      ref={ref}
      className={`ref-echo-lightbox${comparing ? ' comparing' : ''}`}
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
        <div className="ref-echo-lb-actions">
          {canCompare && (
            <button
              type="button"
              className={`ref-echo-compare-btn${comparing ? ' active' : ''}`}
              aria-pressed={comparing}
              onClick={toggleCompare}
              data-tip="Comparar lado a lado tu corte actual con la referencia clínica"
            >
              <IconCompare size={14} />
              <span>{comparing ? 'Solo referencia' : 'Comparar corte'}</span>
            </button>
          )}
          <button type="button" className="ghost" onClick={onClose}>
            Cerrar
          </button>
        </div>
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
        {comparing && userStill ? (
          <div className="ref-echo-compare-grid">
            <figure className="ref-echo-compare-pane">
              <figcaption className="ref-echo-compare-cap">
                <span>
                  {userStill.source === 'live' ? (
                    <>
                      Tu corte actual
                      {hintsAllowed && hudView?.bestViewName ? ` · ${hudView.bestViewName} (${hudView.score})` : ''}
                    </>
                  ) : (
                    <>
                      Última captura guardada
                      {hintsAllowed && userStill.viewScore != null ? ` (${userStill.viewScore})` : ''}
                    </>
                  )}
                </span>
                {userStill.source === 'live' && (
                  <button
                    type="button"
                    className="ghost ref-echo-refresh-btn"
                    onClick={refreshStill}
                    data-tip="Capturar de nuevo el cuadro actual del simulador"
                  >
                    ↺ Actualizar
                  </button>
                )}
              </figcaption>
              <div className="ref-echo-lb-stage">
                <img
                  src={userStill.dataUrl}
                  alt={
                    userStill.source === 'live'
                      ? 'Tu corte ecocardiográfico actual en EchoTwin'
                      : 'Última captura ecocardiográfica guardada en EchoTwin'
                  }
                />
              </div>
            </figure>
            <figure className="ref-echo-compare-pane">
              <figcaption className="ref-echo-compare-cap">
                <span>Referencia clínica · {item.shortLabel}</span>
              </figcaption>
              <div className="ref-echo-lb-stage">
                <img
                  src={item.src}
                  alt={`Ecocardiograma clínico de referencia — ${item.title}`}
                  referrerPolicy="no-referrer"
                />
              </div>
            </figure>
          </div>
        ) : (
          <div className="ref-echo-lb-stage">
            <img
              src={item.src}
              alt={`Ecocardiograma clínico de referencia — ${item.title}`}
              referrerPolicy="no-referrer"
            />
          </div>
        )}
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
