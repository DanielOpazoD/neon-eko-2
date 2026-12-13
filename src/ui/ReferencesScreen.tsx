import { useState } from 'react';
import { useSimStore } from '@/app/store';
import { modePolicy } from '@/app/modePolicy';
import { visibleShortcuts } from '@/app/shortcuts';
import { GUIDELINE_REFERENCES } from '@/clinical/guidelines/references';
import { ReferenceEchoLightbox } from './ReferenceEchoLightbox';
import { VIEW_REFERENCE_GALLERY, type ReferenceEchoId } from './viewReferenceAtlas';

/** Concise 1-page clinical reference atlas + guideline reference list with collapsible keyboard shortcuts. */
export function ReferencesScreen() {
  const setUi = useSimStore((s) => s.setUi);
  const devTools = useSimStore((s) => modePolicy(s.mode).devToolsAllowed && s.ui.devMode);
  const shortcuts = visibleShortcuts(devTools);
  const [lightboxId, setLightboxId] = useState<ReferenceEchoId | null>(null);

  return (
    <div className="screen report-clean">
      <div className="cr-top-row">
        <div className="cr-top-actions">
          <button
            type="button"
            className="ghost"
            onClick={() => setUi({ screen: 'simulator' })}
          >
            ← Simulador
          </button>
        </div>
        <span className="small">
          {VIEW_REFERENCE_GALLERY.length} vistas de referencia · {GUIDELINE_REFERENCES.length} guías clínicas
        </span>
      </div>

      <article className="clinical-report" aria-label="Atlas visual de referencia">
        <header className="cr-head cr-head-compact">
          <h2>Atlas de ecocardiografía clínica de referencia</h2>
        </header>
        <section className="cr-section">
          <div className="ref-atlas-grid">
            {VIEW_REFERENCE_GALLERY.map((item) => (
              <button
                key={item.id}
                type="button"
                className="ref-atlas-tile"
                onClick={() => setLightboxId(item.id)}
              >
                <div className="ref-atlas-tile-media">
                  <img
                    src={item.src}
                    alt={`Referencia clínica ${item.title}`}
                    referrerPolicy="no-referrer"
                  />
                  <span className="ref-atlas-tile-badge">{item.shortLabel}</span>
                </div>
                <div className="ref-atlas-tile-body">
                  <strong>{item.title}</strong>
                  <span>{item.caption}</span>
                </div>
              </button>
            ))}
          </div>
        </section>
      </article>

      <article className="clinical-report" aria-label="Referencias clínicas">
        <header className="cr-head cr-head-compact">
          <h2>Referencias clínicas</h2>
        </header>
        <section className="cr-section">
          <table>
            <thead>
              <tr>
                <th>Guía</th>
                <th>Sociedad</th>
                <th>Año</th>
              </tr>
            </thead>
            <tbody>
              {GUIDELINE_REFERENCES.map((r) => (
                <tr key={r.id}>
                  <td>
                    <a href={r.url} target="_blank" rel="noreferrer">
                      {r.title}
                    </a>
                  </td>
                  <td className="small">{r.society}</td>
                  <td className="nowrap small">{r.year}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      </article>

      <details className="cr-eval-details">
        <summary className="cr-eval-summary">
          <span>Atajos de teclado</span>
          <span className="cr-eval-badge">{shortcuts.length}</span>
        </summary>
        <section style={{ marginTop: 8 }}>
          <table>
            <tbody>
              {shortcuts.map((s) => (
                <tr key={s.keys}>
                  <td className="nowrap">
                    <code>{s.keys}</code>
                  </td>
                  <td className="small">{s.action}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      </details>

      {lightboxId && (
        <ReferenceEchoLightbox initialId={lightboxId} onClose={() => setLightboxId(null)} />
      )}
    </div>
  );
}
