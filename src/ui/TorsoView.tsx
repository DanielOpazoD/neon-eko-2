import { useEffect, useRef, useState } from 'react';
import { useShallow } from 'zustand/shallow';
import { navigatorLayers, type NavCutMode, useHudStore, useSimStore } from '@/app/store';
import { modePolicy } from '@/app/modePolicy';
import { CutMapView } from './CutMapView';
import { RotationDial } from './RotationDial';
import { Segmented } from './controls';
import { ActionItem, CheckItem, MenuCap, usePopover } from './menu';
import { IconLayers } from './icons';
import {
  mountNavigatorScene,
  type CameraPreset,
  type NavigatorSceneHandle,
  type NavigatorZoom,
} from './navigator/navigatorScene';
import { navigatorScenePatient } from './navigator/navigatorBudget';
import type { NavigatorCameraState } from './navigator/navigatorCamera';
import type { DragAction } from './navigator/navigatorInput';

export { narrowPanelFovDeg } from './navigator/navigatorScene';

const navigatorCamera: { current: NavigatorCameraState | null } = { current: null };

const CUT_CYCLE: Record<NavCutMode, NavCutMode> = {
  off: 'half',
  half: 'slab',
  slab: 'off',
};

const CUT_META: Record<NavCutMode, { label: string; tip: string }> = {
  off: { label: 'Entero', tip: 'Corazón entero con trazo del plano · clic para pasar a Corte' },
  half: { label: 'Corte', tip: 'Corte anatómico por el plano · clic para pasar a Lámina 3D' },
  slab: { label: 'Lámina', tip: 'Lámina 3D viva (±1 cm del plano) · clic para volver a Entero' },
};

const CAMERA_PRESETS: readonly { id: CameraPreset; label: string; tip: string }[] = [
  { id: 'anterior', label: 'Ant', tip: 'Vista anterior del corazón' },
  { id: 'posterior', label: 'Post', tip: 'Vista posterior (aurícula izquierda y venas pulmonares)' },
  { id: 'left', label: 'Izq', tip: 'Lado izquierdo del paciente (ápex y pared lateral)' },
  { id: 'right', label: 'Der', tip: 'Lado derecho del paciente (VD y aurícula derecha)' },
  { id: 'superior', label: 'Sup', tip: 'Vista superior (grandes vasos y base cardíaca)' },
];

/** The drag-mode pill: «Ángulo» tilts and rocks the probe in place, so it needs no keys and works on touch. */
const DRAG_ACTIONS: { id: DragAction; label: string; tip: string }[] = [
  { id: 'probe', label: 'Sonda', tip: 'Arrastrar mueve la sonda sobre el tórax' },
  { id: 'angle', label: 'Ángulo', tip: 'Arrastrar abanica (↕) o rockea (↔) la sonda' },
  { id: 'camera', label: 'Cámara', tip: 'Arrastrar orbita la cámara sin mover la sonda' },
];

/**
 * Minimal 3D torso + probe navigator: only 2 top icons (reset view + layers/camera menu),
 * compact drag mode pill (Sonda · Ángulo · Cámara) while live, and zero permanent help-text clutter.
 */
export function TorsoView() {
  const ref = useRef<HTMLDivElement>(null);
  const [dragAction, setDragAction] = useState<DragAction>('probe');
  const dragActionRef = useRef(dragAction);
  const liveAnatomy = useSimStore((s) => s.anatomy);
  const heartAnatomy = useHudStore((s) => s.hud?.frozen ? s.hud.acquisition?.anatomy ?? liveAnatomy : liveAnatomy);
  const caseId = useSimStore((s) => s.caseId);
  // A new session can reuse a case and restart the cine frame counter.
  const sessionEpoch = useSimStore((s) => s.sessionEpoch);
  const split = useSimStore((s) => navigatorLayers(s).split);
  const cutMode = useSimStore((s) => navigatorLayers(s).cutMode);
  const anatomy = useSimStore((s) => modePolicy(s.mode).navigatorAnatomy);
  const livePatient = useSimStore((s) => s.patient);
  const liveWindow = useSimStore((s) => s.mode === 'exam' ? 'case' : s.windowDifficulty);
  const windowDifficulty = useHudStore((s) =>
    s.hud?.frozen && s.hud.acquisition?.sessionEpoch === sessionEpoch
      ? s.hud.acquisition.windowDifficulty ?? 'case'
      : liveWindow,
  );
  // Only posture and held breaths change this base. The scene translates the heart at the
  // displayed frame's respiratory time without a React update or a mesh rebuild.
  const patient = useHudStore(
    useShallow((s) =>
      navigatorScenePatient(s.hud?.frozen ? (s.hud.acquisition?.patient ?? livePatient) : livePatient),
    ),
  );
  const frozen = useHudStore((s) => s.hud?.frozen ?? false);
  const zoomRef = useRef<NavigatorZoom | null>(null);
  const sceneHandleRef = useRef<NavigatorSceneHandle | null>(null);
  const latestPatientRef = useRef(patient);
  latestPatientRef.current = patient;
  const [webglError, setWebglError] = useState<string | null>(null);
  const [retryNonce, setRetryNonce] = useState(0);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let cancelled = false;
    let handle: NavigatorSceneHandle | null = null;
    // Defer 1 frame so React StrictMode's synchronous mount/unmount/mount dev cycle never
    // allocates and force-loses a throwaway WebGL2 context while sim.worker boots its GPU context.
    const rafId = requestAnimationFrame(() => {
      if (cancelled) return;
      try {
        handle = mountNavigatorScene(el, {
          caseId,
          heartAnatomy,
          windowDifficulty,
          patient: latestPatientRef.current,
          dragAction: dragActionRef,
          zoom: zoomRef,
          camera: navigatorCamera,
        });
        sceneHandleRef.current = handle;
        setWebglError(null);
      } catch (e) {
        setWebglError(e instanceof Error ? e.message : String(e));
      }
    });
    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      sceneHandleRef.current = null;
      handle?.dispose();
    };
  }, [caseId, sessionEpoch, heartAnatomy, windowDifficulty, retryNonce]);

  useEffect(() => {
    sceneHandleRef.current?.updatePatient(patient);
  }, [patient]);

  const setDrag = (next: DragAction) => {
    dragActionRef.current = next;
    setDragAction(next);
  };

  return (
    <div className={`torso-wrap${split ? ' split' : ''}`}>
      <div className="torso-head">
        {split && <div className="torso-caption top">Sonda y tórax</div>}
        <div className="torso-buttons">
          {anatomy && (
            <button
              type="button"
              className={`nav-cut-btn${cutMode !== 'off' ? ' active' : ''}${cutMode === 'slab' ? ' slab' : ''}`}
              aria-label={`Sección 3D: ${CUT_META[cutMode].label}`}
              aria-pressed={cutMode !== 'off'}
              data-tip={CUT_META[cutMode].tip}
              onClick={() => useSimStore.getState().setUi({ navCutMode: CUT_CYCLE[cutMode] })}
            >
              {CUT_META[cutMode].label}
            </button>
          )}
          <button
            type="button"
            className="icon-btn"
            onClick={() => zoomRef.current?.overview()}
            data-tip="Restablecer vista 3D (rueda: rotar · Ctrl+rueda: zoom · clic derecho: orbitar · ? atajos)"
            aria-label="Restablecer vista global del tórax"
          >
            ↺
          </button>
          {anatomy && <LayerMenu zoomRef={zoomRef} />}
        </div>
      </div>
      <div className="torso-stage">
        <div className="torso-3d" ref={ref} aria-label="Torso 3D y sonda virtual" data-tour="torso">
          {webglError && (
            <div className="panel-error" role="alert">
              <b>La vista 3D necesita WebGL 2, que este navegador no ofrece.</b>
              <span className="small">
                La imagen ecográfica, el mapa del corte y los controles de la sonda siguen
                funcionando.
              </span>
              <button
                type="button"
                className="panel-error-retry"
                onClick={() => {
                  setWebglError(null);
                  setRetryNonce((n) => n + 1);
                }}
              >
                Reintentar 3D
              </button>
            </div>
          )}
        </div>
        {!frozen && !webglError && (
          <div
            className="torso-gesture"
            role="group"
            aria-label="Acción al arrastrar en el navegador"
          >
            {DRAG_ACTIONS.map((a) => (
              <button
                key={a.id}
                type="button"
                className={dragAction === a.id ? 'active' : ''}
                aria-pressed={dragAction === a.id}
                onClick={() => setDrag(a.id)}
                data-tip={a.tip}
              >
                {a.label}
              </button>
            ))}
          </div>
        )}
        <div className="torso-tools">
          <RotationDial />
        </div>
      </div>
      {split && <CutMapView />}
    </div>
  );
}

/** 3D navigator layers + camera framing actions tucked inside one clean popover. */
function LayerMenu({ zoomRef }: { zoomRef: React.RefObject<NavigatorZoom | null> }) {
  const { open, setOpen, wrap } = usePopover();
  return (
    <div className="menu-wrap" ref={wrap}>
      <button
        type="button"
        className={`icon-btn${open ? ' active' : ''}`}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label="Capas del navegador 3D"
        data-tip="Capas y cámara del navegador 3D"
        onClick={() => setOpen(!open)}
      >
        <IconLayers size={12} />
      </button>
      {open && <LayerMenuContent zoomRef={zoomRef} close={() => setOpen(false)} />}
    </div>
  );
}

function LayerMenuContent({
  zoomRef,
  close,
}: {
  zoomRef: React.RefObject<NavigatorZoom | null>;
  close: () => void;
}) {
  const ui = useSimStore((s) => s.ui);
  const setUi = useSimStore((s) => s.setUi);
  const layer = (label: string, key: keyof typeof ui, hint: string) => (
    <CheckItem
      label={label}
      checked={Boolean(ui[key])}
      onToggle={() => setUi({ [key]: !ui[key] })}
      hint={hint}
    />
  );
  return (
    <div className="menu down" role="menu" aria-label="Capas del navegador 3D">
      <MenuCap>Cuerpo</MenuCap>
      {layer('Piel', 'navSkin', 'Superficie del tórax')}
      {layer('Hueso', 'showSkeleton', 'Costillas y esternón')}
      <MenuCap>Corazón</MenuCap>
      {layer('Miocardio', 'navHeart', 'Paredes del modelo 3D')}
      {layer('Cavidades', 'navChambers', 'Ventrículos y aurículas')}
      {layer('Válvulas', 'navValves', 'Válvulas y cuerdas')}
      {layer('Segmentos del VI', 'navSegments', 'Colorea los segmentos del VI en 3D y en el corte')}
      {layer('Vasos', 'navVessels', 'Aorta, pulmonar y cavas')}
      <MenuCap>Corte</MenuCap>
      {layer('Corte de frente', 'navSplit', 'Plano ecográfico visto de frente')}
      {layer('Etiquetas del corte', 'navLabels', 'Cámaras y vasos; válvulas y líneas guía en pausa')}
      {layer('Corte en grises', 'navGray', 'Paleta ecográfica en escala de grises')}
      {layer('Ventanas', 'navWindows', 'Ventanas acústicas y borde pulmonar')}
      {layer('Ejes', 'navAxes', 'Haz, elevación y lateral')}
      <div className="menu-quality">
        <Segmented
          ariaLabel="Sección del corazón 3D"
          value={ui.navCutMode}
          onChange={(v) => setUi({ navCutMode: v })}
          options={[
            { id: 'off', label: 'Entero' },
            { id: 'half', label: 'Corte' },
            { id: 'slab', label: 'Lámina' },
          ]}
        />
      </div>
      <div className="menu-sep" />
      <MenuCap>Cámara</MenuCap>
      <div className="nav-cam-presets" role="group" aria-label="Vistas anatómicas rápidas">
        {CAMERA_PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            data-tip={p.tip}
            onClick={() => {
              zoomRef.current?.preset(p.id);
              close();
            }}
          >
            {p.label}
          </button>
        ))}
      </div>
      <ActionItem
        label="Centrar en la sonda"
        onClick={() => {
          zoomRef.current?.center();
          close();
        }}
      />
      <ActionItem
        label="Mirar plano de frente"
        onClick={() => {
          zoomRef.current?.plane();
          close();
        }}
      />
    </div>
  );
}
