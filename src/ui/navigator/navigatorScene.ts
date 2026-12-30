import type { AnatomyChoice, SimOutput } from '@/simulator/core/protocol';
import { loadCaseById } from '@/cases';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import {
  intercostalTagOn,
  navigatorLayers,
  segmentLayerOn,
  useHudStore,
  useSegmentHover,
  useSimStore,
  useStructureHover,
} from '@/app/store';
import { frameBus } from '@/app/frameBus';
import { frameOfSession } from '@/app/store/helpers';
import { modePolicy } from '@/app/modePolicy';
import { caseWithWindowDifficulty, type WindowDifficulty } from '@/simulator/anatomy/windowDifficulty';
import type { PatientState, ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { FREE_BREATHING_LUNG_SHIFT_CM, respiratoryDepth, tidalHeartOrigin } from '@/simulator/cardiac-cycle/respiration';
import type { HeartFrame } from '@/simulator/anatomy/heartFrame';
import type {
  FrozenMeshRequest,
  MeshError,
  MeshReply,
  MeshRequest,
  NavigatorModel,
  UpdatePatientRequest,
} from '@/workers/heartMesh.worker';
import { poseFromControl } from '@/simulator/probe/pose';
import {
  isSoftwareWebglContext,
  MESH_PHASE_ORDER,
  MIN_BEATING_PHASES,
  navigatorHudChanged,
  navigatorStoreChanged,
  shouldRenderNavigatorFrame,
} from './navigatorBudget';
import {
  buildHeartGhost,
  buildLungBorder,
  buildSkeleton,
  buildSkin,
  buildWindowMarks,
  updateLungBorder,
  updateSkeletonStyle,
  updateSkinOpacity,
  type WindowBadgeAnchor,
  type WindowMarksRig,
} from './navigatorBody';
import {
  createCameraRig,
  narrowPanelFovDeg,
  navigatorFrame,
  navigatorState,
  projectAnatomicalTriad,
  type CameraPreset,
  type NavigatorCameraState,
  type NavigatorZoom,
} from './navigatorCamera';
import { createHeartMeshes, orientCutPlane, orientSlabPlanes } from './navigatorHeart';
import { attachNavigatorInput, type DragAction } from './navigatorInput';
import { buildProbe, placeProbeAndFan } from './navigatorProbe';
import { createReviewMarkers } from './navigatorReview';
import { anteriorLiftAt, intercostalLabel } from './thoraxClearance';

export { narrowPanelFovDeg, type CameraPreset, type NavigatorZoom };

export interface NavigatorSceneOptions {
  heartAnatomy: AnatomyChoice;
  windowDifficulty?: WindowDifficulty;
  caseId: string;
  patient: PatientState;
  /** What a drag on the torso does, read at each pointer event. */
  dragAction: { readonly current: DragAction };
  /** Filled with the camera controls once the scene is up, for the component's buttons. */
  zoom: { current: NavigatorZoom | null };
  /** Where the camera stood when the last scene was torn down; the next one starts there. */
  camera?: { current: NavigatorCameraState | null };
}

export interface NavigatorSceneHandle {
  /** Updates posture/respiration in place without tearing down the WebGL2 renderer or blanking the canvas. */
  updatePatient: (patient: PatientState) => void;
  dispose: () => void;
}

export function samePatientState(a: PatientState, b: PatientState): boolean {
  return (
    a.position === b.position &&
    a.respiration === b.respiration &&
    a.headElevationDeg === b.headElevationDeg
  );
}

/** A frozen worker reply is valid only while the same frame, case and learner session are on screen. */
export function frozenMeshRequest(
  hud: SimOutput | null,
  st: Pick<ReturnType<typeof useSimStore.getState>, 'caseId' | 'sessionEpoch' | 'mode' | 'frozen'>,
): FrozenMeshRequest | null {
  if (!st.frozen || !modePolicy(st.mode).navigatorAnatomy || !hud?.frozen || !hud.frozenHeartState ||
    !hud.acquisition || !frameOfSession(hud.acquisition, st)) return null;
  return {
    kind: 'frozen',
    caseId: st.caseId,
    frameId: hud.frameId,
    patient: hud.acquisition.patient,
    timeS: hud.timeS,
    beatIndex: hud.beatIndex,
    state: hud.frozenHeartState,
  };
}

function disposeObject3D(root: THREE.Object3D): void {
  const mats = new Set<THREE.Material>();
  root.traverse((obj) => {
    if ('geometry' in obj && obj.geometry instanceof THREE.BufferGeometry) {
      obj.geometry.dispose();
    }
    if ('material' in obj && obj.material) {
      const m = obj.material;
      if (Array.isArray(m)) {
        for (const item of m) if (item instanceof THREE.Material) mats.add(item);
      } else if (m instanceof THREE.Material) {
        mats.add(m);
      }
    }
  });
  for (const m of mats) m.dispose();
}

/**
 * Builds the 3D navigator (torso, probe, fan, heart) in `el` and runs it until `handle.dispose()`:
 * WebGL2 renderer with studio PMREM environment lighting, sculpted X-ray rib cage, physiological
 * beating 3D heart meshes, safe-clamped acoustic window badges, and render-on-change budgeting.
 */
export function mountNavigatorScene(
  el: HTMLDivElement,
  {
    caseId,
    heartAnatomy,
    windowDifficulty,
    patient,
    dragAction: dragActionRef,
    zoom: zoomRef,
    camera: cameraStateRef,
  }: NavigatorSceneOptions,
): NavigatorSceneHandle {
  const caseDef = caseWithWindowDifficulty(loadCaseById(caseId), windowDifficulty);
  let thorax: ThoraxModel | null = null;
  let baseFrame: HeartFrame | null = null;
  let heartFrame: HeartFrame | null = null;
  let shownDepth = 0;
  let shownFrozenId: number | undefined;
  let ribClearanceCm = 0;
  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, stencil: true });
  } catch {
    renderer = new THREE.WebGLRenderer({ antialias: false, alpha: true, stencil: true });
  }
  const glCtx = renderer.getContext();
  if (!glCtx || glCtx.isContextLost()) {
    renderer.dispose();
    throw new Error('este navegador no ofrece un contexto WebGL2');
  }
  const softwareGl = isSoftwareWebglContext(glCtx);
  renderer.localClippingEnabled = true;
  renderer.setPixelRatio(softwareGl ? 1 : Math.min(2, window.devicePixelRatio || 1));
  renderer.setClearColor(0x0f1319, 0);
  el.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);

  // Studio PBR reflection environment: gives clearcoat tissue, vascular walls, translucent ribs,
  // and the moulded probe shell authentic specular highlights and perceived 3D depth.
  let pmrem: THREE.PMREMGenerator | null = null;
  let envRT: THREE.WebGLRenderTarget | null = null;
  if (!softwareGl) {
    try {
      pmrem = new THREE.PMREMGenerator(renderer);
      const room = new RoomEnvironment();
      envRT = pmrem.fromScene(room, 0.04);
      scene.environment = envRT.texture;
      scene.environmentIntensity = 0.24;
      room.dispose();
    } catch {
      /* fallback cleanly to directional lights if PMREM fails on exotic drivers */
    }
  }

  // Projected HTML overlay layer for acoustic window pills: always crisp, clamped inside safe margins
  // away from the Sonda|Ángulo|Cámara pill & RotationDial, and auto-faded when the probe rests directly on a window.
  const badgeLayer = document.createElement('div');
  badgeLayer.className = 'nav-win-layer';
  badgeLayer.setAttribute('aria-hidden', 'true');
  el.appendChild(badgeLayer);
  const badgeEls: { anchor: WindowBadgeAnchor; el: HTMLDivElement }[] = [];
  // The intercostal space under the probe («3.º EIC»), in the probe marker's cyan: a teaching cue like the θ badge
  const eicTag = document.createElement('div');
  eicTag.className = 'nav-win-badge';
  eicTag.style.opacity = '0';
  const eicDot = document.createElement('i');
  eicDot.style.background = '#38bdf8';
  const eicText = document.createElement('span');
  eicTag.append(eicDot, eicText);
  badgeLayer.appendChild(eicTag);

  // render-on-change & event-driven rAF bookkeeping
  let dirty = true;
  let contextLost = false;
  let disposed = false;
  let started = false;
  let lastRenderAt = 0;
  let lastCostMs = 0;
  let shownPhaseIdx = -1;
  let shownPhasesReady = -1;
  let containerW = 0;
  let containerH = 0;
  let raf = 0;
  let cooldownTimer: ReturnType<typeof setTimeout> | null = null;
  let busFrame: SimOutput | null = null;

  const cancelScheduledRender = () => {
    if (raf !== 0) {
      cancelAnimationFrame(raf);
      raf = 0;
    }
    if (cooldownTimer !== null) {
      clearTimeout(cooldownTimer);
      cooldownTimer = null;
    }
  };

  const requestRender = () => {
    if (!started || disposed || contextLost || document.hidden || containerW <= 0 || containerH <= 0) {
      return;
    }
    if (cooldownTimer !== null) {
      clearTimeout(cooldownTimer);
      cooldownTimer = null;
    }
    if (raf === 0) {
      raf = requestAnimationFrame(tick);
    }
  };

  const currentFrame = (): SimOutput | null => {
    const st = useSimStore.getState();
    const fromNav = navigatorFrame();
    if (busFrame && frameOfSession(busFrame.acquisition, st)) {
      if (
        (st.frozen && (busFrame.frozen || fromNav?.frozen)) ||
        (!st.frozen &&
          !busFrame.frozen &&
          st.patient.respiration === 'free-breathing' &&
          busFrame.acquisition?.patient.respiration === 'free-breathing')
      ) {
        return busFrame;
      }
    }
    return fromNav;
  };

  // Hoisted scratch math objects so `tick()` allocates nothing per draw.
  const axisOrigin = new THREE.Vector3();
  const axisTip = new THREE.Vector3();
  const projVec = new THREE.Vector3();

  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.02;

  // Warm medical studio key + cool anatomical fill + sculptural rim light
  scene.add(new THREE.HemisphereLight(0xeef4fa, 0x131822, 0.68));
  const key = new THREE.DirectionalLight(0xfff2e6, 1.18);
  key.position.set(-16, 22, 38);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xd4e8ff, 1.32);
  rim.position.set(-10, 14, -18);
  scene.add(rim);
  const fill = new THREE.DirectionalLight(0x9abbe8, 0.44);
  fill.position.set(24, -10, 26);
  scene.add(fill);

  // ---- body (built when the navigator model arrives; updated in-place on posture/respiration changes) ----
  let skin: THREE.Mesh | null = null;
  let skeleton: THREE.Group | null = null;
  let ghost: THREE.Group | null = null;
  let windowMarks: WindowMarksRig | null = null;
  let lungBorder: THREE.Line | null = null;
  let shownLungShiftCm = 0;
  let currentPatient: PatientState = patient;
  let skeletonAbdomenSlope = NaN;
  let skeletonClearanceCm = NaN;
  const cutPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);

  const rebuildBadges = (anchors: WindowBadgeAnchor[]) => {
    for (const b of badgeEls) b.el.remove();
    badgeEls.length = 0;
    for (const a of anchors) {
      const div = document.createElement('div');
      div.className = 'nav-win-badge';
      const dot = document.createElement('i');
      dot.style.background = a.colorHex;
      const span = document.createElement('span');
      span.textContent = a.label;
      div.append(dot, span);
      badgeLayer.appendChild(div);
      badgeEls.push({ anchor: a, el: div });
    }
  };

  const replaceInScene = <T extends THREE.Object3D>(prev: T | null, next: T): T => {
    if (prev) {
      scene.remove(prev);
      disposeObject3D(prev);
    }
    scene.add(next);
    return next;
  };

  const onModel = (model: NavigatorModel) => {
    useSimStore.getState().setNavigatorReady(true);
    const st = navigatorState();
    const anatomy = modePolicy(st.mode).navigatorAnatomy;
    const layers = navigatorLayers(st);
    const heartVisible = anatomy && (layers.heart || layers.chambers || layers.vessels);
    thorax = model.thorax;
    baseFrame = heartFrame = model.frame;
    shownDepth = 0;
    ribClearanceCm = model.ribClearanceCm ?? 0;
    skin = replaceInScene(skin, buildSkin(model.thorax, ribClearanceCm));
    skin.visible = layers.skin;
    updateSkinOpacity(
      skin,
      heartVisible ? 0.0 : !anatomy ? 0.26 : 0.62,
      heartVisible ? 0.34 : !anatomy ? 0.56 : 0.82,
    );
    if (
      !skeleton ||
      skeletonAbdomenSlope !== model.thorax.abdomenSlope ||
      skeletonClearanceCm !== ribClearanceCm
    ) {
      skeleton = replaceInScene(skeleton, buildSkeleton(model.thorax, ribClearanceCm));
      skeletonAbdomenSlope = model.thorax.abdomenSlope;
      skeletonClearanceCm = ribClearanceCm;
    }
    skeleton.visible = layers.skeleton;
    updateSkeletonStyle(skeleton, heartVisible);
    ghost = replaceInScene(ghost, buildHeartGhost(model));
    ghost.visible = anatomy && heart.phasesReady() === 0;
    if (windowMarks) {
      scene.remove(windowMarks.group);
      disposeObject3D(windowMarks.group);
    }
    windowMarks = buildWindowMarks(model.thorax, model.windows, ribClearanceCm);
    lungBorder = buildLungBorder(model.thorax, ribClearanceCm);
    shownLungShiftCm = 0;
    windowMarks.group.add(lungBorder);
    windowMarks.group.visible = layers.windows;
    scene.add(windowMarks.group);
    rebuildBadges(windowMarks.badges);
    heart.setFrame(model.frame);
    probe.visible = true;
    dirty = true;
    forceImmediate = true;
    requestRender();
  };

  // 16 cardiac phases (~19 Hz geometric beat): fluid contraction while staying fast via thoracic-aorta reuse; asked for
  // coarse to fine so the heart beats (in steps) after the first few instead of waiting for all 16
  const MESH_PHASES = MESH_PHASE_ORDER.map((i) => i / MESH_PHASE_ORDER.length);
  const slabPlanes = { front: new THREE.Plane(), back: new THREE.Plane() };
  const heart = createHeartMeshes(scene, cutPlane, MESH_PHASES.length, slabPlanes);
  let hoveredGroup: string | null = null;
  const meshWorker = new Worker(new URL('../../workers/heartMesh.worker.ts', import.meta.url), {
    type: 'module',
  });
  // Coalesce scrubs. Even on software GL there can only be one extraction in flight.
  let frozenInFlight = false;
  let failedFrozenId: number | undefined;
  meshWorker.onerror = (e) => {
    console.warn('heart mesh worker failed to load; keeping the schematic heart', e.message);
  };
  meshWorker.onmessage = (ev: MessageEvent<MeshReply | MeshError | NavigatorModel>) => {
    if ('kind' in ev.data) {
      onModel(ev.data);
      return;
    }
    if (ev.data.frozenFrameId !== undefined) {
      frozenInFlight = false;
      const current = frozenMeshRequest(currentFrame(), useSimStore.getState());
      if (!current || current.caseId !== caseId || current.frameId !== ev.data.frozenFrameId) {
        if (current && current.caseId === caseId) requestRender();
        return;
      }
      if ('error' in ev.data) failedFrozenId = current.frameId;
    }
    if ('error' in ev.data) {
      console.warn('heart mesh extraction failed; keeping the schematic heart', ev.data.error);
      return;
    }
    if (!heartFrame) return;
    heart.addPhase(ev.data, heartFrame);
    if (ghost) ghost.visible = false;
    dirty = true;
    requestRender();
  };
  meshWorker.postMessage({
    caseDef,
    anatomy: heartAnatomy,
    patient,
    stepCm: 0.3,
    phases: MESH_PHASES,
  } satisfies MeshRequest);

  // examination axes: beam axis, elevation normal and the in-plane lateral direction
  const axisGroup = new THREE.Group();
  const axisLine = (color: number): THREE.Line =>
    new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 }),
    );
  const beamAxis = axisLine(0xffc857);
  const elevAxis = axisLine(0x7ce8a0);
  const latAxis = axisLine(0x5cc8ff);
  axisGroup.add(beamAxis, elevAxis, latAxis);
  scene.add(axisGroup);
  const review = createReviewMarkers(scene);

  // ---- probe & luminous vertex-colored acoustic fan ----
  const { probe, marker } = buildProbe();
  // hidden until the torso arrives, or it is drawn alone at the origin for the 0.3-0.7 s the worker takes
  probe.visible = false;
  scene.add(probe);
  const fanMat = new THREE.MeshBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.14,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const fan = new THREE.Mesh(new THREE.BufferGeometry(), fanMat);
  fan.renderOrder = 4;
  scene.add(fan);
  const fanEdges = new THREE.LineSegments(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.88,
      depthWrite: false,
    }),
  );
  fanEdges.renderOrder = 5;
  scene.add(fanEdges);

  // ---- camera / interaction ----
  const rig = createCameraRig(
    camera,
    () => thorax,
    () => {
      dirty = true;
      requestRender();
    },
    cameraStateRef?.current,
  );
  zoomRef.current = rig.zoom;
  const dom = renderer.domElement;
  const onContextLost = (e: Event) => {
    e.preventDefault();
    contextLost = true;
    cancelScheduledRender();
  };
  const onContextRestored = () => {
    contextLost = false;
    dirty = true;
    requestRender();
  };
  dom.addEventListener('webglcontextlost', onContextLost, false);
  dom.addEventListener('webglcontextrestored', onContextRestored, false);

  const onVisibility = () => {
    if (document.hidden) {
      cancelScheduledRender();
    } else {
      dirty = true;
      requestRender();
    }
  };
  document.addEventListener('visibilitychange', onVisibility);

  const detachInput = attachNavigatorInput({
    el,
    dom,
    camera,
    rig,
    dragAction: dragActionRef,
    marker,
    probe,
    heart,
    cutPlane,
    slabPlanes,
    onHeartGroupHover: (gid) => {
      if (hoveredGroup !== gid) {
        hoveredGroup = gid;
        dirty = true;
        requestRender();
      }
    },
    body: () => ({ thorax, heartFrame, skin, skeleton, ghost }),
  });

  // Mini 3-axis anatomical compass triad (Izquierda / Superior / Anterior) synced with camera orientation
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const triadWrap = document.createElement('div');
  triadWrap.className = 'nav-triad';
  triadWrap.setAttribute('aria-hidden', 'true');
  const triadSvg = document.createElementNS(SVG_NS, 'svg');
  triadSvg.setAttribute('viewBox', '0 0 48 48');
  triadSvg.setAttribute('width', '46');
  triadSvg.setAttribute('height', '46');
  const triadSlots = [0, 1, 2].map(() => {
    const line = document.createElementNS(SVG_NS, 'line');
    line.setAttribute('x1', '24');
    line.setAttribute('y1', '24');
    line.setAttribute('stroke-width', '1.6');
    line.setAttribute('stroke-linecap', 'round');
    const dot = document.createElementNS(SVG_NS, 'circle');
    dot.setAttribute('r', '2');
    const lbl = document.createElementNS(SVG_NS, 'text');
    lbl.setAttribute('text-anchor', 'middle');
    lbl.setAttribute('dominant-baseline', 'central');
    lbl.setAttribute('font-size', '8.5');
    lbl.setAttribute('font-weight', '700');
    triadSvg.append(line, dot, lbl);
    return { line, dot, lbl };
  });
  triadWrap.appendChild(triadSvg);
  el.appendChild(triadWrap);
  const syncTriad = () => {
    const axes = projectAnatomicalTriad(camera);
    const len = 13.5;
    const lblLen = 19.5;
    for (let i = 0; i < 3; i++) {
      const a = axes[i]!;
      const slot = triadSlots[i]!;
      const alpha = a.depth < -0.15 ? '0.45' : '0.92';
      const tx = 24 + a.dx * len;
      const ty = 24 + a.dy * len;
      const lx = 24 + a.dx * lblLen;
      const ly = 24 + a.dy * lblLen;
      slot.line.setAttribute('x2', tx.toFixed(1));
      slot.line.setAttribute('y2', ty.toFixed(1));
      slot.line.setAttribute('stroke', a.color);
      slot.line.setAttribute('opacity', alpha);
      slot.dot.setAttribute('cx', tx.toFixed(1));
      slot.dot.setAttribute('cy', ty.toFixed(1));
      slot.dot.setAttribute('fill', a.color);
      slot.dot.setAttribute('opacity', alpha);
      slot.lbl.setAttribute('x', lx.toFixed(1));
      slot.lbl.setAttribute('y', ly.toFixed(1));
      slot.lbl.setAttribute('fill', a.color);
      slot.lbl.setAttribute('opacity', alpha);
      if (slot.lbl.textContent !== a.id) slot.lbl.textContent = a.id;
    }
  };

  let lastW = 0;
  let lastH = 0;
  let forceImmediate = false;
  const resize = () => {
    const rawW = el.clientWidth;
    const rawH = el.clientHeight;
    const wasCollapsed = containerW <= 0 || containerH <= 0;
    containerW = rawW;
    containerH = rawH;
    if (rawW <= 0 || rawH <= 0) {
      cancelScheduledRender();
      if (lastW > 0) return;
    }
    const w = rawW > 0 ? rawW : 300;
    const h = rawH > 0 ? rawH : 300;
    if (w === lastW && h === lastH) {
      if (wasCollapsed && rawW > 0 && rawH > 0) {
        dirty = true;
        forceImmediate = true;
        requestRender();
      }
      return;
    }
    lastW = w;
    lastH = h;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.fov = narrowPanelFovDeg(camera.aspect);
    camera.updateProjectionMatrix();
    dirty = true;
    forceImmediate = true;
    if (!contextLost && !document.hidden && rawW > 0 && rawH > 0) {
      renderer.render(scene, camera);
    }
    if (rawW > 0 && rawH > 0) requestRender();
  };
  let ro: ResizeObserver | null = null;
  let onWindowResize: (() => void) | null = null;
  if (typeof ResizeObserver !== 'undefined') {
    ro = new ResizeObserver(resize);
    ro.observe(el);
  } else if (typeof window !== 'undefined') {
    onWindowResize = resize;
    window.addEventListener('resize', onWindowResize);
  }
  resize();

  const unsubFrameBus = frameBus.subscribe((out) => {
    if (disposed || contextLost) return;
    const st = useSimStore.getState();
    if (!frameOfSession(out.acquisition, st)) return;
    if (out.frozen) {
      busFrame = out;
      if (out.frameId !== shownFrozenId) requestRender();
      return;
    }
    if (out.acquisition?.patient.respiration === 'free-breathing') {
      busFrame = out;
      requestRender();
      return;
    }
    if (busFrame !== null) {
      busFrame = null;
      dirty = true;
      requestRender();
    }
  });
  const unsubHover = useSegmentHover.subscribe(() => {
    dirty = true;
    requestRender();
  });
  const unsubStructureHover = useStructureHover.subscribe(() => {
    dirty = true;
    requestRender();
  });
  const unsubDirty = useSimStore.subscribe((next, prev) => {
    if (next.frozen !== prev.frozen && !next.frozen) busFrame = null;
    if (next.patient.respiration !== 'free-breathing' && prev.patient.respiration === 'free-breathing') {
      busFrame = null;
    }
    const layoutChanged =
      next.ui.railMini !== prev.ui.railMini ||
      next.ui.showTorso !== prev.ui.showTorso ||
      next.ui.screen !== prev.ui.screen;
    if (navigatorStoreChanged(prev, next)) {
      dirty = true;
      if (next.mode !== prev.mode && !modePolicy(next.mode).navigatorAnatomy) forceImmediate = true;
      if (layoutChanged) resize();
      else requestRender();
      return;
    }
    if (layoutChanged) {
      resize();
    }
  });
  const unsubHud = useHudStore.subscribe((next, prev) => {
    if (navigatorHudChanged(prev, next)) {
      dirty = true;
      requestRender();
      return;
    }
    if (next.hud !== prev.hud && next.hud && !next.hud.frozen) {
      const st = useSimStore.getState();
      const resp = next.hud.acquisition?.patient.respiration ?? st.patient.respiration;
      if (
        resp === 'free-breathing' ||
        (thorax !== null &&
          modePolicy(st.mode).navigatorAnatomy &&
          heart.phasesReady() >= Math.min(MESH_PHASES.length, MIN_BEATING_PHASES) &&
          heart.slotFor(next.hud.phase, undefined) !== shownPhaseIdx)
      ) {
        requestRender();
      }
    }
  });
  const setAxisEndpoints = (
    line: THREE.Line,
    dir: { x: number; y: number; z: number },
    len: number,
  ): void => {
    axisTip.set(
      axisOrigin.x + dir.x * len,
      axisOrigin.y + dir.y * len,
      axisOrigin.z + dir.z * len,
    );
    const attr = line.geometry.getAttribute('position') as THREE.BufferAttribute;
    attr.setXYZ(0, axisOrigin.x, axisOrigin.y, axisOrigin.z);
    attr.setXYZ(1, axisTip.x, axisTip.y, axisTip.z);
    attr.needsUpdate = true;
  };

  /**
   * Places `badge` at the projection of `projVec`, clamped inside safe margins away from the drag-mode pill and the
   * RotationDial; false (and nothing moved) when the point is behind the camera.
   */
  const placeBadge = (badge: HTMLDivElement): boolean => {
    projVec.project(camera);
    if (projVec.z < -1 || projVec.z > 1) return false;
    const padX = 6;
    const topSafeY = 40; // clears the top-left drag-mode pill (Sonda · Ángulo · Cámara)
    const dialSafeLeft = lastW - 88; // clears bottom-right RotationDial
    const dialSafeTop = lastH - 88;
    const bw = badge.offsetWidth || 72;
    const bh = badge.offsetHeight || 18;
    let sx = ((projVec.x + 1) * 0.5) * lastW - bw * 0.5;
    let sy = ((1 - projVec.y) * 0.5) * lastH - bh * 0.5;

    // Clamp neatly inside panel borders (prevents right-edge "• Apic" clipping)
    sx = Math.max(padX, Math.min(lastW - bw - padX, sx));
    sy = Math.max(topSafeY, Math.min(lastH - bh - 8, sy));
    // Avoid overlapping the bottom-right RotationDial card
    if (sx + bw > dialSafeLeft && sy + bh > dialSafeTop) {
      if (dialSafeLeft - bw - 6 >= padX) sx = dialSafeLeft - bw - 6;
      else sy = Math.max(topSafeY, dialSafeTop - bh - 4);
    }
    // Avoid overlapping the bottom-left anatomical compass triad
    if (sx < 58 && sy + bh > lastH - 58) {
      sy = Math.max(topSafeY, lastH - 60 - bh);
    }
    badge.style.transform = `translate3d(${Math.round(sx)}px, ${Math.round(sy)}px, 0)`;
    return true;
  };

  /**
   * Projects acoustic window micro-badges with safe margins and probe-proximity auto-fade, and the intercostal-space
   * tag (`eic`, null for none) just above the probe.
   */
  const syncWindowBadges = (
    visible: boolean,
    eic: string | null,
    probePos: { x: number; y: number; z: number },
  ): void => {
    badgeLayer.style.display = visible || eic ? 'block' : 'none';
    if ((!visible && !eic) || lastW <= 0 || lastH <= 0) return;
    if (eic) {
      if (eicText.textContent !== eic) eicText.textContent = eic;
      projVec.set(probePos.x, probePos.y + 2.2, probePos.z);
      eicTag.style.opacity = placeBadge(eicTag) ? '0.92' : '0';
    } else {
      eicTag.style.opacity = '0';
    }

    for (const item of badgeEls) {
      const a = item.anchor;
      const dist = Math.hypot(
        a.anchor.x - probePos.x,
        a.anchor.y - probePos.y,
        a.anchor.z - probePos.z,
      );
      // Hide badge when probe sits directly over that window so it never blocks the handle or marker
      if (!visible || dist < 3.4) {
        item.el.style.opacity = '0';
        continue;
      }
      projVec.copy(a.anchor);
      projVec.y += a.window === 'subcostal' ? -1.2 : 0.9;
      if (!placeBadge(item.el)) {
        item.el.style.opacity = '0';
        continue;
      }
      item.el.style.opacity = dist < 5.0 ? '0.55' : '0.92';
    }
  };

  const tick = () => {
    raf = 0;
    if (disposed || contextLost || document.hidden || containerW <= 0 || containerH <= 0) return;
    const hud = currentFrame();
    const st = navigatorState(hud);
    const anatomy = modePolicy(st.mode).navigatorAnatomy;
    const layers = navigatorLayers(st);
    const hudPhaseNow = hud?.phase ?? 0;
    const respiration = hud?.acquisition?.patient.respiration ?? st.patient.respiration;
    const depth = respiration === 'free-breathing' && hud ? respiratoryDepth(hud.timeS) : 0;
    const lungShiftNow = FREE_BREATHING_LUNG_SHIFT_CM * depth;
    const selected = hud?.frozen ? frozenMeshRequest(hud, useSimStore.getState()) : null;
    const frozenFrameId = selected?.frameId;
    if (shownFrozenId !== frozenFrameId) dirty = true;
    if (anatomy && baseFrame && depth !== shownDepth) dirty = true;
    if (
      lungBorder &&
      layers.windows &&
      (lungShiftNow === 0
        ? shownLungShiftCm !== 0
        : Math.abs(lungShiftNow - shownLungShiftCm) >= 0.015)
    ) {
      dirty = true;
    }
    // the slot the heart shows (the nearest filled one), so a phase change that keeps the same slot draws nothing
    const phaseIdxNow = heart.slotFor(hudPhaseNow, frozenFrameId);
    if (selected && selected.caseId === caseId && thorax && phaseIdxNow !== MESH_PHASES.length &&
      !frozenInFlight && frozenFrameId !== failedFrozenId && !document.hidden) {
      frozenInFlight = true;
      meshWorker.postMessage(selected);
    }
    const phasesReady = heart.phasesReady();
    const now = performance.now();
    const decision = shouldRenderNavigatorFrame({
      hidden: document.hidden,
      width: containerW,
      height: containerH,
      hasThorax: thorax !== null,
      anatomy,
      dirty,
      phaseIdx: phaseIdxNow,
      shownPhaseIdx,
      phasesReady,
      shownPhasesReady,
      totalPhases: MESH_PHASES.length,
      nowMs: now,
      lastRenderAtMs: lastRenderAt,
      lastCostMs,
      softwareGl,
      forceImmediate,
    });
    dirty = decision.nextDirty;
    if (!decision.shouldRender) {
      if (decision.nextDirty && decision.minIntervalMs > 0 && cooldownTimer === null) {
        const waitMs = Math.max(16, Math.ceil(decision.minIntervalMs - (now - lastRenderAt)));
        cooldownTimer = setTimeout(() => {
          cooldownTimer = null;
          requestRender();
        }, waitMs);
      }
      return;
    }
    forceImmediate = false;

    lastRenderAt = now;
    if (!thorax) {
      renderer.render(scene, camera);
      lastCostMs = performance.now() - now;
      return;
    }
    shownFrozenId = frozenFrameId;
    shownPhaseIdx = phaseIdxNow;
    // Absolute offset from the worker's reference, never accumulated from the prior draw.
    if (anatomy && baseFrame && depth !== shownDepth) {
      const origin = tidalHeartOrigin(baseFrame.origin, depth);
      heartFrame = { ...baseFrame, origin };
      heart.setFrame(heartFrame);
      ghost?.position.set(0, origin.y - baseFrame.origin.y, origin.z - baseFrame.origin.z);
      shownDepth = depth;
    }
    shownPhasesReady = phasesReady;
    const pose = poseFromControl(thorax, st.probe);
    // the probe on the drawn (lifted) skin, the fan from the image apex on the plane that cuts the heart
    const { beam, lens: visualProbePos } = placeProbeAndFan(
      probe,
      fan,
      fanEdges,
      pose,
      anteriorLiftAt(thorax, pose.position.x, ribClearanceCm),
      st.settings.depthCm,
      st.settings.sectorDeg,
    );
    orientCutPlane(cutPlane, beam, camera.position);
    orientSlabPlanes(slabPlanes.front, slabPlanes.back, cutPlane);

    const heartVisible = anatomy && (layers.heart || layers.chambers || layers.vessels);
    heart.update({
      beam,
      layers,
      anatomy,
      phase: hudPhaseNow,
      frozenFrameId,
      fan: { depthCm: st.settings.depthCm, sectorDeg: st.settings.sectorDeg },
      segments: {
        on: segmentLayerOn(st),
        model: st.ui.segmentModel,
        selected: st.ui.selectedSegment,
        hovered: useSegmentHover.getState().id,
      },
      structure: useStructureHover.getState().id,
      hoveredGroup,
    });
    if (ghost) ghost.visible = anatomy && phasesReady === 0 && phaseIdxNow < 0;
    axisGroup.visible = layers.axes;
    review.sync(st.reviewMarkers, st.reviewSelectedId);
    review.group.visible = anatomy && st.ui.reviewMode;
    if (layers.axes) {
      axisOrigin.set(beam.origin.x, beam.origin.y, beam.origin.z);
      setAxisEndpoints(beamAxis, beam.forward, st.settings.depthCm);
      setAxisEndpoints(elevAxis, beam.normal, 4);
      setAxisEndpoints(latAxis, beam.lateral, 4);
    }
    if (skeleton) {
      skeleton.visible = layers.skeleton;
      updateSkeletonStyle(skeleton, heartVisible);
    }
    if (windowMarks) {
      windowMarks.group.visible = layers.windows;
      if (layers.windows) windowMarks.setActiveProbe(visualProbePos);
    }
    if (lungBorder && layers.windows && Math.abs(lungShiftNow - shownLungShiftCm) > 1e-6) {
      updateLungBorder(lungBorder, thorax, ribClearanceCm, lungShiftNow);
      shownLungShiftCm = lungShiftNow;
    }
    if (skin) {
      skin.visible = layers.skin;
      updateSkinOpacity(
        skin,
        heartVisible ? 0.0 : !anatomy ? 0.26 : 0.62,
        heartVisible ? 0.34 : !anatomy ? 0.56 : 0.82,
      );
    }
    const drawn = [
      skin?.visible && 'skin',
      skeleton?.visible && 'skeleton',
      [...heart.meshByGroup.values()].some((m) => m.visible) && 'heart',
      ghost?.visible && 'ghost',
      windowMarks?.group.visible && 'windows',
      axisGroup.visible && 'axes',
    ]
      .filter(Boolean)
      .join(' ');
    if (el.dataset['drawn'] !== drawn) el.dataset['drawn'] = drawn;
    renderer.render(scene, camera);
    syncTriad();
    // the intercostal tag follows «Ayudas de vista» like the θ badge, and is off in the exam
    const eic = intercostalTagOn(st) ? intercostalLabel(thorax, st.probe.u, st.probe.v) : null;
    syncWindowBadges(layers.windows && anatomy, eic, visualProbePos);
    lastCostMs = performance.now() - now;
  };
  const updatePatient = (next: PatientState) => {
    if (samePatientState(currentPatient, next)) return;
    currentPatient = next;
    meshWorker.postMessage({
      kind: 'updatePatient',
      caseDef,
      anatomy: heartAnatomy,
      patient: next,
    } satisfies UpdatePatientRequest);
  };

  started = true;
  requestRender();
  const dispose = () => {
    disposed = true;
    busFrame = null;
    cancelScheduledRender();
    document.removeEventListener('visibilitychange', onVisibility);
    dom.removeEventListener('webglcontextlost', onContextLost);
    dom.removeEventListener('webglcontextrestored', onContextRestored);
    unsubFrameBus();
    unsubDirty();
    unsubHud();
    unsubHover();
    unsubStructureHover();
    detachInput();
    meshWorker.onmessage = null;
    meshWorker.onerror = null;
    meshWorker.terminate();
    ro?.disconnect();
    if (onWindowResize && typeof window !== 'undefined') {
      window.removeEventListener('resize', onWindowResize);
    }
    if (cameraStateRef) cameraStateRef.current = rig.state();
    if (skin) disposeObject3D(skin);
    if (skeleton) disposeObject3D(skeleton);
    if (ghost) disposeObject3D(ghost);
    if (windowMarks) disposeObject3D(windowMarks.group);
    envRT?.dispose();
    pmrem?.dispose();
    renderer.dispose();
    renderer.forceContextLoss();
    if (triadWrap.parentElement === el) el.removeChild(triadWrap);
    if (badgeLayer.parentElement === el) el.removeChild(badgeLayer);
    el.removeChild(renderer.domElement);
  };
  return { updatePatient, dispose };
}
