import * as THREE from 'three';
import {
  navigatorLayers,
  segmentLayerOn,
  useHudStore,
  useSegmentHover,
  useSimStore,
  useStructureHover,
} from '@/app/store';
import { modePolicy } from '@/app/modePolicy';
import { frameBus } from '@/app/frameBus';
import type { HeartFrame } from '@/simulator/anatomy/heartFrame';
import { skinZ, type ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import {
  beamFrameFromPose,
  manipulateProbe,
  poseFromControl,
  stepProbe,
  type ProbeControl,
} from '@/simulator/probe/pose';
import { segmentCss, segmentIdOf, segmentNames } from '../segmentMap';
import { coverageText } from '../segmentCoverage';
import { navigatorState, type NavigatorCameraRig } from './navigatorCamera';
import { groupHoverInfo, orientCutPlane, orientSlabPlanes, type HeartMeshes } from './navigatorHeart';
import { MARKER_DOT_LOCAL } from './navigatorProbe';

/** What the navigator's pointer handling reads from the scene. */
export interface NavigatorInputContext {
  /** The panel, which holds the segment tooltip. */
  el: HTMLDivElement;
  /** The canvas the pointer acts on. */
  dom: HTMLCanvasElement;
  camera: THREE.PerspectiveCamera;
  rig: NavigatorCameraRig;
  /** What a drag on the torso does, read at each pointer event. */
  dragAction: { readonly current: DragAction };
  /** The orientation marker on the probe: a drag that starts on it rotates the probe. */
  marker: THREE.Object3D;
  /** The whole probe (head, handle, cable): a drag that starts on it slides the probe without a jump. */
  probe: THREE.Object3D;
  heart: HeartMeshes;
  cutPlane: THREE.Plane;
  /** Parallel front/back planes used when `cutMode === 'slab'` so clipped slab faces stay ignored by picking. */
  slabPlanes?: { front: THREE.Plane; back: THREE.Plane };
  /** Notifies the 3D scene when the pointer hovers a 3D heart group so its emissive lift updates. */
  onHeartGroupHover?: (groupId: string | null) => void;
  /** The body as built so far (all null until the navigator model arrives). */
  body: () => {
    thorax: ThoraxModel | null;
    heartFrame: HeartFrame | null;
    skin: THREE.Mesh | null;
    skeleton: THREE.Group | null;
    ghost: THREE.Group | null;
  };
}

/** What a drag on the torso does: slide the probe, angle it in place («Ángulo»), or orbit the camera. */
export type DragAction = 'probe' | 'angle' | 'camera';

/** How far (px) an «Ángulo» drag travels before it commits to one axis, so tilt and rock never mix by accident. */
export const ANGLE_LOCK_PX = 6;

/**
 * The axis an «Ángulo» drag commits to after a travel of (`dx`, `dy`) px from the press: none until it has gone
 * ANGLE_LOCK_PX, then the dominant one (vertical tilts the plane, horizontal rocks it).
 */
export function angleDragAxis(dx: number, dy: number): 'tilt' | 'rock' | null {
  if (Math.hypot(dx, dy) < ANGLE_LOCK_PX) return null;
  return Math.abs(dy) > Math.abs(dx) ? 'tilt' : 'rock';
}

/**
 * The probe change for a drag of (`dx`, `dy`) px on one axis, 0.3° per px with the signs of the keys: up tilts like
 * Alt+↑ (+), right rocks like Alt+→ (+). Shift- and Alt-drags and the «Ángulo» mode all use it, times
 * `angleDragSign`, which turns it round where those signs would move the fan against the hand.
 */
export function angleFromDrag(
  dx: number,
  dy: number,
  axis: 'tilt' | 'rock',
): { tiltDeg: number } | { rockDeg: number } {
  return axis === 'tilt' ? { tiltDeg: -dy * 0.3 } : { rockDeg: dx * 0.3 };
}

/** Depth (cm) along the beam of the fan point whose screen motion an angle drag follows. */
export const FAN_TIP_CM = 12;

/**
 * Screen travel (px, x right, y down) of the fan tip, FAN_TIP_CM along the beam, per degree of `axis` on the probe
 * `control`, through `camera` on a `width` × `height` panel: half the travel between -1° and +1°, so a tilt held at
 * its limit still reads. Tilt and rock change as the store's nudge does.
 */
export function fanTipStepPx(
  thorax: ThoraxModel,
  control: ProbeControl,
  axis: 'tilt' | 'rock',
  camera: THREE.Camera,
  width: number,
  height: number,
): { x: number; y: number } {
  camera.updateMatrixWorld();
  const tip = (deg: number) => {
    const k = stepProbe(control, axis === 'tilt' ? { tiltDeg: deg } : { rockDeg: deg });
    const b = beamFrameFromPose(poseFromControl(thorax, k));
    return new THREE.Vector3(
      b.origin.x + FAN_TIP_CM * b.forward.x,
      b.origin.y + FAN_TIP_CM * b.forward.y,
      b.origin.z + FAN_TIP_CM * b.forward.z,
    ).project(camera);
  };
  const a = tip(-1),
    b = tip(1);
  return { x: ((b.x - a.x) / 4) * width, y: (-(b.y - a.y) / 4) * height };
}

/**
 * The sign an angle drag applies to `angleFromDrag` on `axis`, given the fan tip's screen travel per degree on that
 * axis (`fanTipStepPx`): -1 when the tip moves at least 0.45 px per degree and at least 50 % of that travel goes
 * against the axis's own drag direction (up for tilt, right for rock), else 1. Using the direction ratio keeps small
 * split panels and zoomed-out cameras scale-invariant while the 0.45 px/° floor avoids perspective-drift sign flips
 * when tilting along the camera ray (e.g. «Mirar plano de frente»). Only the component along the axis counts, so where
 * the tip moves mostly across it (suprasternal arch, subcostal IVC, A2C) the key sign stays. The ↕ = tilt, ↔ = rock
 * mapping and the keys stay; only the direction follows the fan.
 */
export function angleDragSign(step: { x: number; y: number }, axis: 'tilt' | 'rock'): 1 | -1 {
  const along = axis === 'tilt' ? -step.y : step.x;
  const mag = Math.hypot(step.x, step.y);
  return mag >= 0.45 && along / mag <= -0.5 ? -1 : 1;
}

/** Degrees of probe rotation per px of a drag along the marker's own screen motion (90° = 180 px). */
export const MARKER_DRAG_DEG_PER_PX = 0.5;

/** A point of the probe (cm, in its own frame) where the probe `control` puts it in the torso, before projection. */
function probePoint(thorax: ThoraxModel, control: ProbeControl, local: { x: number; y: number; z: number }) {
  const pose = poseFromControl(thorax, control);
  const q = pose.shaftOrientation;
  return new THREE.Vector3(local.x, local.y, local.z)
    .applyQuaternion(new THREE.Quaternion(q.x, q.y, q.z, q.w))
    .add(new THREE.Vector3(pose.position.x, pose.position.y, pose.position.z));
}

/**
 * Screen travel (px, x right, y down) of a probe point (`local`, the marker dot by default) per degree of rotation on
 * the probe `control`, through `camera` on a `width` × `height` panel: half the travel between -1° and +1°, rotated as
 * the store does. The chest-wall lift of the drawn probe is a common shift and is left out, as `fanTipStepPx` does.
 */
export function markerStepPx(
  thorax: ThoraxModel,
  control: ProbeControl,
  camera: THREE.Camera,
  width: number,
  height: number,
  local: { x: number; y: number; z: number } = MARKER_DOT_LOCAL,
): { x: number; y: number } {
  camera.updateMatrixWorld();
  const at = (deg: number) =>
    probePoint(thorax, manipulateProbe(control, { ...control, rotationDeg: control.rotationDeg + deg }), local).project(
      camera,
    );
  const a = at(-1),
    b = at(1);
  return { x: ((b.x - a.x) / 4) * width, y: (-(b.y - a.y) / 4) * height };
}

/** Below this share of the barrel front's screen speed, the marker dot moves mostly toward or away from the camera. */
export const MARKER_STEP_MIN_SHARE = 0.4;

/**
 * The screen travel per degree a marker drag follows: the marker dot's (`markerStepPx`), unless it moves at under
 * MARKER_STEP_MIN_SHARE of the barrel's front, the point a quarter turn round the shaft from the dot that faces the
 * camera; then that front's travel, which is what the eye sees turn. In «Mirar plano de frente» the dot swings straight
 * at the camera and only drifts in perspective (0.1 px/°, upward for every preset), while the front slides sideways.
 */
export function markerDragStepPx(
  thorax: ThoraxModel,
  control: ProbeControl,
  camera: THREE.Camera,
  width: number,
  height: number,
): { x: number; y: number } {
  const dot = markerStepPx(thorax, control, camera, width, height);
  camera.updateMatrixWorld();
  const eye = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
  const r = Math.hypot(MARKER_DOT_LOCAL.x, MARKER_DOT_LOCAL.y);
  const sides = [1, -1].map((k) => ({ x: 0, y: k * r, z: MARKER_DOT_LOCAL.z }));
  const front = sides.reduce((a, b) =>
    probePoint(thorax, control, b).distanceTo(eye) < probePoint(thorax, control, a).distanceTo(eye) ? b : a,
  );
  const frontStep = markerStepPx(thorax, control, camera, width, height, front);
  return Math.hypot(dot.x, dot.y) >= MARKER_STEP_MIN_SHARE * Math.hypot(frontStep.x, frontStep.y) ? dot : frontStep;
}

/**
 * The screen direction a marker drag turns the probe along: the unit of `step` (`markerDragStepPx`), or rightward when
 * it barely moves on screen (under 0.05 px per degree) or cannot be computed.
 */
export function markerDragUnit(step: { x: number; y: number }): { x: number; y: number } {
  const n = Math.hypot(step.x, step.y);
  return !(n >= 0.05) ? { x: 1, y: 0 } : { x: step.x / n, y: step.y / n };
}

/** Wheel events closer than this (ms) are one gesture: a trackpad swipe or pinch, its momentum, or a fast spin. */
export const WHEEL_BURST_MS = 150;
/** Wheel travel (px) worth one full step within a gesture: a 100 px mouse notch or a 48 px Firefox line notch is one. */
export const WHEEL_STEP_PX = 40;

/**
 * A wheel event's travel in px: the vertical delta, or with Shift and no vertical delta the horizontal one (macOS turns
 * Shift+wheel into it); lines count 16 px and pages 100 px. A sideways swipe (vertical delta of 1 or less, under the
 * horizontal one) is 0.
 */
export function wheelDeltaPx(e: Pick<WheelEvent, 'deltaX' | 'deltaY' | 'deltaMode' | 'shiftKey'>): number {
  // a sideways swipe with a pixel of vertical jitter is still sideways
  if (!e.shiftKey && Math.abs(e.deltaY) <= 1 && Math.abs(e.deltaX) > Math.abs(e.deltaY)) return 0;
  const d = e.deltaY || (e.shiftKey ? e.deltaX : 0);
  return d * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 100 : 1);
}

/**
 * The share of one wheel step (3°, Shift 10°, or a 10 % zoom) a wheel travel of `px` makes, `msSincePrev` after the
 * last one: a full step for an event on its own, so a mouse notch of any size keeps the old step; within a gesture,
 * WHEEL_STEP_PX per step and never more than one, so a trackpad's stream of small deltas turns by how far it moves.
 */
export function wheelStepFraction(px: number, msSincePrev: number): number {
  if (!px) return 0;
  if (msSincePrev >= WHEEL_BURST_MS) return Math.sign(px);
  return Math.sign(px) * Math.min(1, Math.abs(px) / WHEEL_STEP_PX);
}

/** A point on the anterior skin, in the probe's (u, v) coordinates (cm). */
export interface SkinPick {
  u: number;
  v: number;
}

/**
 * Where a slide that started by grabbing the probe puts it: the probe moves by the cursor's travel over the skin,
 * from the skin point `p0` first picked to `p`, starting at the probe's own (`u0`, `v0`). A press on the handle
 * therefore never jumps the probe to the skin behind the cursor (the store clamps the result as usual).
 */
export function grabSlideTarget(u0: number, v0: number, p0: SkinPick, p: SkinPick): SkinPick {
  // the travel first, so a press that has not moved returns the start exactly
  return { u: u0 + (p.u - p0.u), v: v0 + (p.v - p0.v) };
}

/**
 * The pointer on the 3D navigator: a drag slides the probe over the skin (by the hand's travel when it starts on
 * the probe itself, else to the point pressed), rocks it (Shift), tilts it (Alt), tilts or rocks it along the axis it
 * takes first («Ángulo» mode), rotates it (from the orientation marker) or orbits the camera (right button, camera
 * mode, or frozen); the wheel rotates the probe or zooms; a click in review mode marks the model (decision 135); and
 * the hover names the LV segment under the pointer (decision 153). Returns the cleanup that removes the listeners and
 * the tooltip.
 */
export function attachNavigatorInput({
  el,
  dom,
  camera,
  rig,
  dragAction,
  marker,
  probe,
  heart,
  cutPlane,
  slabPlanes,
  onHeartGroupHover,
  body,
}: NavigatorInputContext): () => void {
  const raycaster = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  let drag: {
    mode: 'slide' | 'angle' | 'rock' | 'tilt' | 'orbit' | 'rotate' | null;
    x: number;
    y: number;
    /** A slide that grabbed the probe: its start, and the first skin point under the cursor (null until found). */
    grab?: { u0: number; v0: number; p0: SkinPick | null };
    /** A tilt or rock drag: the sign that makes the fan follow the hand, fixed when the axis is (press or lock). */
    sign?: 1 | -1;
    /** A marker drag: the screen direction of the marker's motion for +rotation, fixed at the press. */
    unit?: { x: number; y: number };
  } = { mode: null, x: 0, y: 0 };
  const toNdc = (e: MouseEvent) => {
    const r = dom.getBoundingClientRect();
    mouse.set(
      ((e.clientX - r.left) / r.width) * 2 - 1,
      -((e.clientY - r.top) / Math.max(1, r.height)) * 2 + 1,
    );
    return r;
  };
  const pickSkin = (e: MouseEvent): SkinPick | null => {
    const { skin, thorax } = body();
    toNdc(e);
    raycaster.setFromCamera(mouse, camera);
    if (!skin || !thorax) return null;
    const hit = raycaster.intersectObject(skin, false)[0];
    if (!hit) return null;
    // only the anterior surface is a valid probe location (the model's skin function covers it)
    if (hit.point.z < skinZ(thorax, hit.point.x, hit.point.y) - 3.5) return null;
    return { u: hit.point.x, v: hit.point.y };
  };
  /** The sign for a tilt or rock drag on `axis`, from where the fan tip moves on screen now. */
  const dragSign = (axis: 'tilt' | 'rock'): 1 | -1 => {
    const { thorax } = body();
    if (!thorax) return 1;
    const r = dom.getBoundingClientRect();
    const step = fanTipStepPx(thorax, useSimStore.getState().probe, axis, camera, r.width, r.height);
    return angleDragSign(step, axis);
  };
  /** The screen direction a marker drag turns the probe along, from where the marker moves on screen now. */
  const markerUnit = (r: DOMRect) => {
    const { thorax } = body();
    if (!thorax) return { x: 1, y: 0 };
    return markerDragUnit(markerDragStepPx(thorax, useSimStore.getState().probe, camera, r.width, r.height));
  };
  // a press that does not move is a click: in review mode it marks the model (decision 135)
  let down = { x: 0, y: 0, t: 0, button: -1 };
  const isUnder = (root: THREE.Object3D, o: THREE.Object3D): boolean => {
    for (let c: THREE.Object3D | null = o; c; c = c.parent) if (c === root) return true;
    return false;
  };
  const syncClipPlanes = () => {
    const t = body().thorax;
    if (!t) return;
    const navSt = navigatorState();
    const beam = beamFrameFromPose(poseFromControl(t, navSt.probe));
    orientCutPlane(cutPlane, beam, camera.position);
    if (slabPlanes) orientSlabPlanes(slabPlanes.front, slabPlanes.back, cutPlane);
  };
  const pointVisibleInCut = (
    pt: THREE.Vector3,
    layers: { cut: boolean; cutMode: 'off' | 'half' | 'slab' },
  ): boolean => {
    if (layers.cutMode === 'slab' && slabPlanes) {
      return slabPlanes.front.distanceToPoint(pt) >= 0 && slabPlanes.back.distanceToPoint(pt) >= 0;
    }
    return !layers.cut || cutPlane.distanceToPoint(pt) >= 0;
  };
  const placeModelMarker = (e: MouseEvent) => {
    const { heartFrame, skin, skeleton, ghost } = body();
    if (!heartFrame) return;
    syncClipPlanes();
    toNdc(e);
    raycaster.setFromCamera(mouse, camera);
    const st = useSimStore.getState();
    const layers = navigatorLayers(st);
    const targets: THREE.Object3D[] = [];
    for (const mesh of heart.meshByGroup.values()) if (mesh.visible) targets.push(mesh);
    if (skin?.visible) targets.push(skin);
    if (skeleton?.visible) targets.push(skeleton);
    if (ghost?.visible) targets.push(ghost);
    const hit = raycaster.intersectObjects(targets, true).find((h) => {
      // with the cut or slab on, clipped portions of the heart are not surfaces one can point at
      const heartHit = [...heart.meshByGroup.values()].includes(h.object as THREE.Mesh);
      if (!heartHit || !layers.cut) return true;
      return pointVisibleInCut(h.point, layers);
    });
    if (!hit) return;
    let group: string | null = null;
    for (const [id, mesh] of heart.meshByGroup) if (mesh === hit.object) group = id;
    const point = hit.point;
    if (!group && skin && hit.object === skin) group = 'skin';
    if (!group && skeleton && isUnder(skeleton, hit.object)) group = 'skeleton';
    if (!group && ghost && isUnder(ghost, hit.object)) group = 'ghost';
    const torso = { x: point.x, y: point.y, z: point.z };
    const hud = useHudStore.getState().hud;
    const id = `r${Date.now().toString(36)}${Math.floor(Math.random() * 1e4)}`;
    // Alt+click with a marker selected, or the armed «+ secundario», links the point to that primary
    const sel = st.reviewMarkers.find((x) => x.id === st.reviewSelectedId);
    const parentId = st.reviewLinkParentId ?? (e.altKey && sel ? (sel.parentId ?? sel.id) : null);
    const parent = parentId ? st.reviewMarkers.find((x) => x.id === parentId) : undefined;
    st.addReviewMarker({
      id,
      n: 0,
      parentId: parent ? parent.id : null,
      space: 'model',
      x: 0,
      y: 0,
      captureSector: null,
      rCm: null,
      thetaRad: null,
      strip: null,
      torso,
      group,
      frameId: hud?.frameId ?? 0,
      phase: hud?.phase ?? 0,
      modality: st.modality,
      structure: 0,
      point: null,
      note: '',
      category: parent ? parent.category : 'anatomia',
    });
    void frameBus
      .request({ kind: 'probePoint', torso })
      .then((res) => {
        if (res && res.kind === 'probePoint')
          useSimStore.getState().updateReviewMarker(id, { point: res.point });
      })
      .catch((err: unknown) => {
        console.warn('probe point request failed', err instanceof Error ? err.message : err);
      });
  };
  let activePointer: number | null = null;
  let hideTip: () => void = () => {};
  const onDown = (e: PointerEvent) => {
    if (!e.isPrimary || activePointer !== null) return;
    hideTip();
    activePointer = e.pointerId;
    dom.setPointerCapture(e.pointerId);
    e.preventDefault();
    down = { x: e.clientX, y: e.clientY, t: performance.now(), button: e.button };
    const r = toNdc(e);
    if (e.button === 2 || dragAction.current === 'camera' || useHudStore.getState().hud?.frozen) {
      drag = { mode: 'orbit', x: e.clientX, y: e.clientY };
      return;
    }
    if (dragAction.current === 'angle') {
      // «Ángulo»: the probe stays put and the drag tilts or rocks it (Shift and Alt still pick the axis outright)
      const mode = e.shiftKey ? 'rock' : e.altKey ? 'tilt' : 'angle';
      drag = { mode, x: e.clientX, y: e.clientY, ...(mode === 'angle' ? {} : { sign: dragSign(mode) }) };
      return;
    }
    raycaster.setFromCamera(mouse, camera);
    if (raycaster.intersectObject(marker, true).length > 0) {
      drag = { mode: 'rotate', x: e.clientX, y: e.clientY, unit: markerUnit(r) };
      return;
    }
    if (e.shiftKey) drag = { mode: 'rock', x: e.clientX, y: e.clientY, sign: dragSign('rock') };
    else if (e.altKey) drag = { mode: 'tilt', x: e.clientX, y: e.clientY, sign: dragSign('tilt') };
    else if (raycaster.intersectObject(probe, true).length > 0) {
      // grabbing the probe: it follows the hand from where it is, never jumping to the skin behind the handle. Taking
      // hold stops a glide to a preset (or one on its way) where the probe is, as a press on the skin does, so the drag
      // never snaps back to the start of the grab
      const st = useSimStore.getState();
      const { u, v } = st.probe;
      st.setProbe({ u, v });
      const grab = { u0: u, v0: v, p0: pickSkin(e) };
      drag = { mode: 'slide', x: e.clientX, y: e.clientY, grab };
    } else {
      drag = { mode: 'slide', x: e.clientX, y: e.clientY };
      const p = pickSkin(e);
      // in review mode a click must not jump the probe: the slide starts with the first move
      if (p && !useSimStore.getState().ui.reviewMode)
        useSimStore.getState().setProbe({ u: p.u, v: p.v });
    }
  };
  const onMove = (e: PointerEvent) => {
    if (!drag.mode || e.pointerId !== activePointer) return;
    const dx = e.clientX - drag.x,
      dy = e.clientY - drag.y;
    if (drag.mode === 'angle') {
      // nothing moves until the drag commits to an axis; then the travel from the press counts on that axis alone
      const axis = angleDragAxis(dx, dy);
      if (!axis) return;
      drag = { ...drag, mode: axis, sign: dragSign(axis) };
    }
    if (drag.mode === 'slide') {
      const p = pickSkin(e);
      if (!p) return;
      const g = drag.grab;
      // a grab that began off the skin waits for the first skin point under the cursor
      if (g && !g.p0) g.p0 = p;
      else useSimStore.getState().setProbe(g?.p0 ? grabSlideTarget(g.u0, g.v0, g.p0, p) : p);
    } else if (drag.mode === 'rotate') {
      // a fixed rate along the way the marker moves on screen (taken at the press), whatever the view and camera: the
      // angle swept around the probe ran 0.1-5.5× too far, and backwards for the A3C, the IVC and «Mirar plano de frente»
      const u = drag.unit ?? { x: 1, y: 0 };
      const deg = MARKER_DRAG_DEG_PER_PX * (dx * u.x + dy * u.y);
      if (deg) useSimStore.getState().nudgeProbe({ rotationDeg: deg });
      drag = { ...drag, x: e.clientX, y: e.clientY };
    } else if (drag.mode === 'rock' || drag.mode === 'tilt') {
      // the sign was taken once, at the press or the «Ángulo» lock, so it never flips within a drag
      const sign = drag.sign ?? 1;
      const d = angleFromDrag(dx, dy, drag.mode);
      useSimStore.getState().nudgeProbe('tiltDeg' in d ? { tiltDeg: sign * d.tiltDeg } : { rockDeg: sign * d.rockDeg });
      drag = { ...drag, x: e.clientX, y: e.clientY };
    } else if (drag.mode === 'orbit') {
      rig.orbitBy(dx * 0.006, -dy * 0.006);
      drag = { ...drag, x: e.clientX, y: e.clientY };
    }
  };
  const onUp = (e: PointerEvent) => {
    if (e.pointerId !== activePointer) return;
    activePointer = null;
    if (
      down.button === 0 &&
      useSimStore.getState().ui.reviewMode &&
      !e.shiftKey &&
      performance.now() - down.t < 500 &&
      Math.hypot(e.clientX - down.x, e.clientY - down.y) < 4
    )
      placeModelMarker(e);
    // Alt is the modifier for a secondary point, so a plain Alt-press without drag must not tilt the probe
    down = { x: 0, y: 0, t: 0, button: -1 };
    drag = { mode: null, x: 0, y: 0 };
  };
  let lastWheelMs = -Infinity;
  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    // a sideways swipe neither turns nor zooms, and so never stops a glide to a preset
    const px = wheelDeltaPx(e);
    if (!px) return;
    // the input's own time, so a busy main thread does not split or merge gestures
    const t = e.timeStamp || performance.now();
    const f = wheelStepFraction(px, t - lastWheelMs);
    lastWheelMs = t;
    if (
      e.ctrlKey ||
      e.metaKey ||
      dragAction.current === 'camera' ||
      useHudStore.getState().hud?.frozen
    ) {
      rig.zoom.zoomBy(1.1 ** f);
      return;
    }
    useSimStore.getState().nudgeProbe({ rotationDeg: f * (e.shiftKey ? 10 : 3) });
  };
  // Pointer events support mouse, pen and touch; capture keeps a drag over adjacent controls.
  const onCancel = (e: PointerEvent) => {
    if (e.pointerId !== activePointer) return;
    activePointer = null;
    down = { x: 0, y: 0, t: 0, button: -1 };
    drag = { mode: null, x: 0, y: 0 };
  };
  dom.addEventListener('pointerdown', onDown);
  window.addEventListener('pointermove', onMove);
  window.addEventListener('pointerup', onUp);
  window.addEventListener('pointercancel', onCancel);
  dom.addEventListener('wheel', onWheel, { passive: false });
  const noCtx = (e: Event) => e.preventDefault();
  dom.addEventListener('contextmenu', noCtx);
  // the name of the LV segment under the pointer on the 3D heart (decision 153), with the segment layer on: a ray
  // against the opaque heart meshes (the translucent chambers do not hide what is seen through them), the first hit
  // on the visible side of the cut, and the codes of the face's vertices at the phase on screen
  const tipEl = document.createElement('div');
  tipEl.className = 'seg-tip heart';
  tipEl.setAttribute('role', 'status');
  tipEl.append(
    document.createElement('i'),
    document.createElement('b'),
    document.createElement('span'),
  );
  (tipEl.children[0] as HTMLElement).className = 'seg-tip-swatch';
  el.appendChild(tipEl);
  let hoverEvent: MouseEvent | null = null;
  let hoverRaf = 0;
  hideTip = () => {
    tipEl.style.display = 'none';
    useSegmentHover.getState().setHover(null, 'heart');
    useStructureHover.getState().setHover(null, 'heart');
    onHeartGroupHover?.(null);
  };
  const unsubNavHoverGuard = useSimStore.subscribe((next, prev) => {
    if (!modePolicy(next.mode).navigatorAnatomy || segmentLayerOn(next) !== segmentLayerOn(prev)) {
      hoverEvent = null;
      hideTip();
    }
  });
  const placeTip = (e: MouseEvent, r: DOMRect) => {
    const x = e.clientX - r.left,
      y = e.clientY - r.top;
    tipEl.style.display = 'grid';
    const left = x + 14 + tipEl.offsetWidth > r.width ? x - 14 - tipEl.offsetWidth : x + 14;
    tipEl.style.left = `${Math.max(4, left)}px`;
    tipEl.style.top = `${Math.max(4, Math.min(r.height - tipEl.offsetHeight - 4, y + 12))}px`;
  };
  const nearestFaceSegmentCode = (mesh: THREE.Mesh, hit: THREE.Intersection): number => {
    const codes = heart.lvSegmentsByGeom.get(mesh.geometry);
    if (!codes || !hit.face) return 0;
    const f = hit.face;
    let code = 0;
    let best = Infinity;
    const pos = mesh.geometry.getAttribute('position');
    const local = mesh.worldToLocal(hit.point.clone());
    for (const v of [f.a, f.b, f.c]) {
      const c = codes[v] ?? 0;
      if (c <= 0) continue;
      const d = local.distanceToSquared(new THREE.Vector3().fromBufferAttribute(pos, v));
      if (d < best) {
        best = d;
        code = c;
      }
    }
    return code;
  };
  const hoverHeart = () => {
    hoverRaf = 0;
    const e = hoverEvent;
    const st = useSimStore.getState();
    const anatomy = modePolicy(st.mode).navigatorAnatomy;
    if (!e || drag.mode || !anatomy || heart.meshByGroup.size === 0) return hideTip();
    const layers = navigatorLayers(st);
    if (layers.cut) syncClipPlanes();
    const r = toNdc(e);
    raycaster.setFromCamera(mouse, camera);
    const segOn = segmentLayerOn(st);
    if (segOn) {
      useStructureHover.getState().setHover(null, 'heart');
      onHeartGroupHover?.(null);
      const lvMesh = heart.meshByGroup.get('lv-myocardium');
      if (!lvMesh || !lvMesh.visible) return hideTip();
      const opaque = [...heart.meshByGroup.values()].filter(
        (m) => m.visible && (m.material as THREE.MeshStandardMaterial).opacity >= 1,
      );
      const hit = raycaster.intersectObjects(opaque, false).find((h) => pointVisibleInCut(h.point, layers));
      if (!hit || hit.object !== lvMesh) return hideTip();
      const code = nearestFaceSegmentCode(lvMesh, hit);
      const id = segmentIdOf(code, st.ui.segmentModel);
      if (id <= 0) return hideTip();
      const names = segmentNames(id, st.ui.segmentModel);
      const view = useHudStore.getState().hud?.view?.segments;
      const cov = (st.ui.segmentModel === 'LV_AHA17' ? view?.aha17 : view?.lv16)?.find(
        (c) => c.segmentId === id,
      );
      (tipEl.children[0] as HTMLElement).style.background = segmentCss(id);
      tipEl.children[1]!.textContent = `${id} · ${names.es}`;
      tipEl.children[2]!.textContent = `${names.en} · ${coverageText(cov)}`;
      placeTip(e, r);
      useSegmentHover.getState().setHover(id, 'heart');
      return;
    }

    // 3D anatomical structure picking: hovering any visible heart surface names it, lights the 3D group,
    // and publishes to `useStructureHover` ('heart') so CutMapView + 2D ultrasound highlight in sync.
    useSegmentHover.getState().setHover(null, 'heart');
    const pickable: THREE.Mesh[] = [];
    const groupOfMesh = new Map<THREE.Object3D, string>();
    for (const [gid, m] of heart.meshByGroup) {
      if (!m.visible) continue;
      if (gid === 'coronary-arteries' || gid === 'coronary-veins') continue;
      const mat = m.material as THREE.MeshStandardMaterial;
      if (mat.opacity < 1 && layers.cutMode === 'off' && layers.heart) continue;
      pickable.push(m);
      groupOfMesh.set(m, gid);
    }
    const hit = raycaster.intersectObjects(pickable, false).find((h) => pointVisibleInCut(h.point, layers));
    if (!hit) return hideTip();
    const gid = groupOfMesh.get(hit.object);
    const localPt = gid === 'lv-myocardium' ? hit.object.worldToLocal(hit.point.clone()) : null;
    const segCode = gid === 'lv-myocardium' ? nearestFaceSegmentCode(hit.object as THREE.Mesh, hit) : 0;
    const info = gid ? groupHoverInfo(gid, localPt, segCode) : null;
    if (!gid || !info) return hideTip();
    (tipEl.children[0] as HTMLElement).style.background = info.color;
    tipEl.children[1]!.textContent = info.label;
    tipEl.children[2]!.textContent = info.detail;
    placeTip(e, r);
    onHeartGroupHover?.(gid === 'lv-myocardium' ? null : gid);
    useStructureHover.getState().setHover(info.structure, 'heart');
  };
  const onHoverMove = (e: MouseEvent) => {
    hoverEvent = e;
    if (!hoverRaf) hoverRaf = requestAnimationFrame(hoverHeart);
  };
  const onHoverLeave = () => {
    hoverEvent = null;
    hideTip();
  };
  dom.addEventListener('mousemove', onHoverMove);
  dom.addEventListener('mouseleave', onHoverLeave);
  return () => {
    if (hoverRaf) cancelAnimationFrame(hoverRaf);
    unsubNavHoverGuard();
    hideTip();
    dom.removeEventListener('mousemove', onHoverMove);
    dom.removeEventListener('mouseleave', onHoverLeave);
    el.removeChild(tipEl);
    dom.removeEventListener('pointerdown', onDown);
    window.removeEventListener('pointermove', onMove);
    window.removeEventListener('pointerup', onUp);
    window.removeEventListener('pointercancel', onCancel);
    dom.removeEventListener('wheel', onWheel);
    dom.removeEventListener('contextmenu', noCtx);
  };
}
