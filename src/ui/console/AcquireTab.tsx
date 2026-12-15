import { examClosed } from '@/app/modePolicy';
import { useSimStore } from '@/app/store';
import { VIEW_TARGETS } from '@/simulator/windows/viewDefinitions';
import { windowFromSkin } from '@/simulator/windows/skinWindow';
import { useShallow } from 'zustand/shallow';
import { CaseCard } from '../CaseCard';
import { Section, Segmented, Slider } from '../controls';
import { PresetViews } from '../PresetViews';
import { postureChoiceOf, postureFor } from './patientPosture';
import { useTip } from './useTip';

/** Streamlined «Vistas» tab: core canonical windows, patient respiration and position, and collapsible details. */
export function AcquireTab() {
  const s = useSimStore(
    useShallow((st) => ({
      closed: examClosed(st),
      frozen: st.frozen,
      mode: st.mode,
      patient: st.patient,
      probe: st.probe,
      resetProbe: st.resetProbe,
      setPatient: st.setPatient,
      setProbe: st.setProbe,
      setTargetView: st.setTargetView,
      targetViewId: st.targetViewId,
    })),
  );
  const tip = useTip();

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
      <Section title="Paciente">
        <div className="row">
          <label>Respiración</label>
          <Segmented
            ariaLabel="Respiración"
            value={s.patient.respiration}
            disabled={s.closed || s.frozen}
            onChange={(v) => s.setPatient({ respiration: v })}
            options={[
              { id: 'expiration', label: 'Esp' },
              { id: 'breath-hold', label: 'Apnea' },
              { id: 'inspiration', label: 'Insp' },
              { id: 'free-breathing', label: 'Libre' },
            ]}
          />
        </div>
        <div className="row">
          <label>Posición</label>
          <Segmented
            ariaLabel="Posición del paciente"
            value={postureChoiceOf(s.patient.position)}
            disabled={s.closed || s.frozen}
            onChange={(c) => {
              // the probe stays where it is; on the subcostal window «Supino» bends the knees
              const position = postureFor(c, windowFromSkin(s.probe.u, s.probe.v));
              if (position !== s.patient.position) s.setPatient({ position });
            }}
            options={[
              { id: 'DLI', label: 'DLI', title: 'Decúbito lateral izquierdo' },
              { id: 'Supino', label: 'Supino' },
            ]}
          />
        </div>
        <details className="adv" open={s.mode === 'exam' || undefined}>
          <summary>Historia clínica</summary>
          <div style={{ marginTop: 6 }}>
            <CaseCard />
          </div>
        </details>
      </Section>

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
