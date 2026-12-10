import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { StudyCapture } from '@/app/store';
import { formatCaptureCaption } from '@/app/studyCapture';

/**
 * Full-size lightbox dialog for inspecting saved study stills from «Estudio» or «Informe».
 * Supports keyboard navigation (← / → / Esc) and optional deletion when the study is editable.
 */
export function CaptureLightbox({
  captures,
  initialId,
  showIdentity,
  closed,
  onRemove,
  onClose,
}: {
  captures: readonly StudyCapture[];
  initialId: string;
  showIdentity: boolean;
  closed: boolean;
  onRemove?: (id: string) => void;
  onClose: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [activeId, setActiveId] = useState(initialId);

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
    captures.findIndex((c) => c.id === activeId),
  );
  const current = captures[idx] ?? captures[0];

  useEffect(() => {
    if (!current) onClose();
  }, [current, onClose]);

  if (!current) return null;

  const total = captures.length;
  const caption = formatCaptureCaption(current, showIdentity);
  const goPrev = () => {
    if (total <= 1) return;
    setActiveId(captures[(idx - 1 + total) % total]!.id);
  };
  const goNext = () => {
    if (total <= 1) return;
    setActiveId(captures[(idx + 1) % total]!.id);
  };

  return (
    <dialog
      ref={ref}
      className="capture-lightbox"
      aria-labelledby="capture-lightbox-title"
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onClick={(event) => {
        if (event.target === ref.current) onClose();
      }}
      onKeyDown={(event) => {
        if (event.key === 'ArrowLeft') {
          event.preventDefault();
          goPrev();
        } else if (event.key === 'ArrowRight') {
          event.preventDefault();
          goNext();
        }
      }}
    >
      <header>
        <div>
          <h2 id="capture-lightbox-title">
            Imagen {idx + 1} de {total}
          </h2>
          <span>{caption}</span>
        </div>
        <button type="button" className="ghost" onClick={onClose}>
          Cerrar
        </button>
      </header>
      <div className="capture-lightbox-stage">
        <img src={current.dataUrl} alt={`Imagen ${idx + 1}: ${caption}`} />
      </div>
      <footer>
        <div className="capture-lightbox-nav">
          {total > 1 && (
            <>
              <button type="button" className="ghost" onClick={goPrev} aria-label="Imagen anterior">
                ← Anterior
              </button>
              <button type="button" className="ghost" onClick={goNext} aria-label="Imagen siguiente">
                Siguiente →
              </button>
            </>
          )}
        </div>
        {!closed && onRemove && (
          <button
            type="button"
            className="ghost danger-ghost"
            onClick={() => {
              const nextCap = captures[idx + 1] ?? captures[idx - 1];
              onRemove(current.id);
              if (nextCap) setActiveId(nextCap.id);
              else onClose();
            }}
          >
            Eliminar imagen
          </button>
        )}
      </footer>
    </dialog>
  );
}
