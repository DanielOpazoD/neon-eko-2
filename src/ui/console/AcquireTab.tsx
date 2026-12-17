import { examClosed, modePolicy } from '@/app/modePolicy';
import { useHudStore, useSimStore } from '@/app/store';
import { VIEW_TARGETS } from '@/simulator/windows/viewDefinitions';
import { windowFromSkin } from '@/simulator/windows/skinWindow';
import { useShallow } from 'zustand/shallow';
import { CaseCard } from '../CaseCard';
import { Section, Slider } from '../controls';
import { PresetViews } from '../PresetViews';
import { useTip } from './useTip';

/** Whether the compact IVC sniff toggle should surface on the current probe/window without leaking exam view hints. */
export function showsIvcSniffToggle(opts: {
  mode: 'sandbox' | 'guided' | 'exam';
  bestViewId: string | null;
  targetViewId: string | null;
  probeU: number;
  probeV: number;
  respiration?: 'expiration' | 'inspiration' | 'breath-hold' | 'free-breathing';
}): boolean {
  // Safety valve: if an inspiratory sniff is active, always let the user release it regardless of window.
  if (opts.respiration === 'inspiration') return true;
  if (windowFromSkin(opts.probeU, opts.probeV) !== 'subcostal') return false;
  if (!modePolicy(opts.mode).showViewFeedback) return true;
  return opts.bestViewId === 'subcostal-ivc' || opts.targetViewId === 'subcostal-ivc';
}

/** Streamlined «Vistas» tab: canonical windows, contextual IVC sniff only on subcostal VCI, and collapsible details. */
export function AcquireTab() {
  const s = useSimStore(
    useShallow((st) => ({
      closed: examClosed(st),
      frozen: st.frozen,
      mode: st.mode,
      respiration: st.patient.respiration,
      probe: st.probe,
      resetProbe: st.resetProbe,
      setPatient: st.setPatient,
      setProbe: st.setProbe,
      setTargetView: st.setTargetView,
      targetViewId: st.targetViewId,
    })),
  );
  const showViewFeedback = modePolicy(s.mode).showViewFeedback;
  const bestViewId = useHudStore((h) => (showViewFeedback ? (h.hud?.view?.bestViewId ?? null) : null));
  const tip = useTip();
  const showSniff = showsIvcSniffToggle({
    mode: s.mode,
    bestViewId,
    targetViewId: s.targetViewId,
    probeU: s.probe.u,
    probeV: s.probe.v,
    respiration: s.respiration,
  });
  const sniffing = s.respiration === 'inspiration';

  return (
    <>
      <PresetViews />
      {s.mode === 'guided' && (
        <Section title="Vista objetivo">
          <select
            aria-label="Vista objetivo"
            value={s.targetViewId ?? ''}
            onChange={(e) => s.setTargetView(e.target.value || null)}
          >
            <option value="">— libre —</option>
            {VIEW_TARGETS.map((v) => (
              <option key={v.id} value={v.id}>
                {v.name}
              </option>
            ))}
          </select>
        </Section>
      )}
      {showSniff && (
        <div className="section vci-sniff-row">
          <button
            type="button"
            className={`ghost vci-sniff-btn${sniffing ? ' active' : ''}`}
            aria-pressed={sniffing}
            disabled={s.closed || s.frozen}
            data-tip={tip('Maniobra de inhalación rápida (sniff) para evaluar colapso inspiratorio de la VCI.')}
            onClick={() => s.setPatient({ respiration: sniffing ? 'expiration' : 'inspiration' })}
          >
            {sniffing ? 'Inhalación activa (soltar)' : 'Inhalar (VCI)'}
          </button>
        </div>
      )}

      <div className="section">
        <details className="adv" open={s.mode === 'exam' || undefined} style={{ marginTop: 0, borderTop: 0, paddingTop: 0 }}>
          <summary>Historia clínica</summary>
          <div style={{ marginTop: 6 }}>
            <CaseCard />
          </div>
        </details>
      </div>

      <div className="section" data-tour="sonda">
        <details className="adv" style={{ marginTop: 0, borderTop: 0, paddingTop: 0 }}>
          <summary>Ajuste manual de sonda</summary>
          <div style={{ marginTop: 6 }}>
            <Slider
              label="Rotación"
              hint="Q E"
              value={s.probe.rotationDeg}
              min={-180}
              max={180}
              unit="°"
              onChange={(v) => s.setProbe({ rotationDeg: v })}
              disabled={s.closed || s.frozen}
              title={tip('Gira la sonda sobre su eje largo (Q/E).')}
            />
            <Slider
              label="Tilt (abanico)"
              hint="⌥↑↓"
              value={s.probe.tiltDeg}
              min={-70}
              max={70}
              unit="°"
              onChange={(v) => s.setProbe({ tiltDeg: v })}
              disabled={s.closed || s.frozen}
              title={tip('Abanica el plano hacia adelante/atrás (Alt+↑↓).')}
            />
            <Slider
              label="Rock"
              hint="⌥←→"
              value={s.probe.rockDeg}
              min={-60}
              max={60}
              unit="°"
              onChange={(v) => s.setProbe({ rockDeg: v })}
              disabled={s.closed || s.frozen}
              title={tip('Rockea dentro del plano, hacia el marcador o en contra (Alt+←→).')}
            />
            <Slider
              label="Presión"
              hint="W S"
              value={s.probe.pressure}
              min={0}
              max={1}
              step={0.05}
              onChange={(v) => s.setProbe({ pressure: v })}
              disabled={s.closed || s.frozen}
              title={tip('Poca presión = mal acoplamiento (imagen tenue).')}
            />
            <div className="row end">
              <button type="button" className="ghost" disabled={s.closed || s.frozen} onClick={() => s.resetProbe()}>
                Reiniciar sonda
              </button>
            </div>
          </div>
        </details>
      </div>
    </>
  );
}
