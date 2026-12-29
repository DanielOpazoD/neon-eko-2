import * as THREE from 'three';
import { useHudStore, useSimStore } from '@/app/store';
import { frameBus } from '@/app/frameBus';
import { frameOfSession } from '@/app/store/helpers';
import type { ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';

/** Standard anatomical camera presets around the heart in torso coordinates (+X left, +Y superior, +Z anterior). */
export type CameraPreset = 'anterior' | 'posterior' | 'left' | 'right' | 'superior';

/** What the navigator's scene controls the component holds: the camera's zoom and framing. */
export interface NavigatorZoom {
  zoomBy: (f: number) => void;
  center: () => void;
  overview: () => void;
  plane: () => void;
  preset: (view: CameraPreset) => void;
}

export interface TriadAxisProjection {
  id: 'I' | 'S' | 'A';
  color: string;
  /** Normalized screen-space vector (+x right, +y down) and view-space z (+z toward viewer). */
  dx: number;
  dy: number;
  depth: number;
}

const TRIAD_AXES: readonly { id: 'I' | 'S' | 'A'; color: string; x: number; y: number; z: number }[] = [
  { id: 'I', color: '#f87171', x: 1, y: 0, z: 0 }, // +X patient left (Izquierda)
  { id: 'S', color: '#4ade80', x: 0, y: 1, z: 0 }, // +Y cranial (Superior)
  { id: 'A', color: '#60a5fa', x: 0, y: 0, z: 1 }, // +Z ventral (Anterior)
];

/**
 * Projects the patient anatomical basis (+X Izquierda, +Y Superior, +Z Anterior) into the camera's 2D screen
 * orientation, sorted back-to-front by view depth for crisp 3-axis compass triad rendering.
 */
export function projectAnatomicalTriad(camera: THREE.Camera): TriadAxisProjection[] {
  camera.updateMatrixWorld();
  const e = camera.matrixWorldInverse.elements;
  const out: TriadAxisProjection[] = TRIAD_AXES.map((a) => {
    const vx = e[0]! * a.x + e[4]! * a.y + e[8]! * a.z;
    const vy = e[1]! * a.x + e[5]! * a.y + e[9]! * a.z;
    const vz = e[2]! * a.x + e[6]! * a.y + e[10]! * a.z;
    return { id: a.id, color: a.color, dx: vx, dy: -vy, depth: vz };
  });
  out.sort((a, b) => a.depth - b.depth);
  return out;
}

/** Follow CutMap's presentation clock while breathing or reviewing a cine. Keep the existing
 * throttled live cadence for held breaths. Never reuse a frozen frame from the previous session. */
export function navigatorFrame() {
  const state = useSimStore.getState();
  const latest = frameBus.latest;
  const hud = useHudStore.getState().hud;
  if (latest && (latest.frozen || hud?.frozen || latest.acquisition?.patient.respiration === 'free-breathing') &&
      frameOfSession(latest.acquisition, state)) return latest;
  return hud?.acquisition?.sessionEpoch !== undefined && !frameOfSession(hud.acquisition, state) ? null : hud;
}

/** The acquisition the navigator shows: the frozen one while frozen (keeping live L/R flip), the live controls otherwise. */
export function navigatorState(hud = navigatorFrame()) {
  const state = useSimStore.getState();
  return hud?.frozen && hud.acquisition
    ? {
        ...state,
        ...hud.acquisition,
        settings: { ...(hud.acquisition.settings ?? state.settings), invertLR: state.settings.invertLR },
      }
    : state;
}

/** Vertical field of view of the navigator: 35°, widened below an aspect of 0.5 to keep the horizontal field. */
export function narrowPanelFovDeg(aspect: number): number {
  const half = (35 / 2) * (Math.PI / 180);
  return (2 * Math.atan(Math.tan(half) * Math.max(1, 0.5 / aspect)) * 180) / Math.PI;
}

/** Azimuth and elevation (rad), distance (cm) and target point of the camera's orbit. */
export interface NavigatorOrbit {
  az: number;
  el: number;
  r: number;
  tx: number;
  ty: number;
  tz: number;
}

/** Where the camera stands: carried over when the scene is rebuilt for another patient state or case. */
export interface NavigatorCameraState {
  orbit: NavigatorOrbit;
  up: { x: number; y: number; z: number };
}

/** The orbit of the navigator's camera around a target point, and the framings its buttons offer. */
export interface NavigatorCameraRig {
  /** Change it, then call `update`. */
  readonly orbit: NavigatorOrbit;
  /** Places the camera on the orbit and asks for a redraw. */
  update: () => void;
  /** Orbits the camera by (`dAz`, `dEl`) radians around the target, staying in the camera's own frame after `plane()`. */
  orbitBy: (dAz: number, dEl: number) => void;
  readonly zoom: NavigatorZoom;
  /** The camera as it stands, for the next rig to start from. */
  state: () => NavigatorCameraState;
}

/**
 * The start framing and ↺. Centred 2 cm left at 54 cm, the default panel (aspect 0.46-0.49) cut the apical probes at its
 * right edge: the marker dot at NDC x 1.10-1.21 for A4C, A5C, A2C and RV-focused in all 10 cases, so the marker side of
 * the most-used views could not be read. At 4.5 cm and 60 cm every preset's lens and marker fit (A4C dot 0.73-0.77, the
 * suprasternal handle -0.92) for 10 cm spanning 54 % of the panel width instead of 61 %.
 */
const OVERVIEW: NavigatorOrbit = { az: 0.12, el: 0.08, r: 60, tx: 4.5, ty: -1.5, tz: -6 };

const isDefaultUp = (u: { x: number; y: number; z: number }): boolean =>
  Math.abs(u.x) < 1e-6 && Math.abs(u.y - 1) < 1e-6 && Math.abs(u.z) < 1e-6;

/**
 * The rig starts at the overview, or where `from` left the camera: the scene is rebuilt when the patient's breathing or
 * position changes, and the learner's framing went back to the overview each time.
 */
export function createCameraRig(
  camera: THREE.PerspectiveCamera,
  thorax: () => ThoraxModel | null,
  markDirty: () => void,
  from?: NavigatorCameraState | null,
): NavigatorCameraRig {
  const orbit = { ...(from?.orbit ?? OVERVIEW) };
  let freeUp = from ? !isDefaultUp(from.up) : false;
  if (from) camera.up.set(from.up.x, from.up.y, from.up.z);
  const offsetVec = new THREE.Vector3();
  const upVec = new THREE.Vector3();
  const rightVec = new THREE.Vector3();
  const update = () => {
    markDirty();
    camera.position.set(
      orbit.tx + orbit.r * Math.sin(orbit.az) * Math.cos(orbit.el),
      orbit.ty + orbit.r * Math.sin(orbit.el),
      orbit.tz + orbit.r * Math.cos(orbit.az) * Math.cos(orbit.el),
    );
    camera.lookAt(orbit.tx, orbit.ty, orbit.tz);
  };
  update();
  const orbitBy = (dAz: number, dEl: number) => {
    if (!freeUp) {
      orbit.az += dAz;
      orbit.el = Math.max(-0.7, Math.min(0.9, orbit.el + dEl));
      update();
      return;
    }
    offsetVec.set(
      camera.position.x - orbit.tx,
      camera.position.y - orbit.ty,
      camera.position.z - orbit.tz,
    );
    if (offsetVec.lengthSq() < 1e-12) return;
    upVec.copy(camera.up);
    if (upVec.lengthSq() < 1e-12) upVec.set(0, 1, 0);
    else upVec.normalize();
    if (dAz) offsetVec.applyAxisAngle(upVec, dAz);
    if (dEl) {
      rightVec.crossVectors(upVec, offsetVec);
      if (rightVec.lengthSq() > 1e-12) {
        rightVec.normalize();
        offsetVec.applyAxisAngle(rightVec, -dEl);
        upVec.applyAxisAngle(rightVec, -dEl).normalize();
      }
    }
    camera.up.copy(upVec);
    const r = offsetVec.length();
    orbit.az = Math.atan2(offsetVec.x, offsetVec.z);
    orbit.el = Math.asin(Math.max(-1, Math.min(1, offsetVec.y / r)));
    update();
  };
  const zoom: NavigatorZoom = {
    zoomBy: (f) => {
      orbit.r = Math.max(22, Math.min(90, orbit.r * f));
      update();
    },
    overview: () => {
      freeUp = false;
      Object.assign(orbit, OVERVIEW);
      camera.up.set(0, 1, 0);
      update();
    },
    plane: () => {
      const t = thorax();
      if (!t) return;
      const state = navigatorState();
      const beam = beamFrameFromPose(poseFromControl(t, state.probe));
      const d = state.settings.depthCm / 2;
      // From +normal, with the apex up, screen right is +lateral: the marker side, as the image shows it. With the
      // image flipped left-right the camera looks from -normal, so the marker side is on the left as in the image.
      const k = state.settings.invertLR ? -1 : 1;
      freeUp = true;
      Object.assign(orbit, {
        tx: beam.origin.x + d * beam.forward.x,
        ty: beam.origin.y + d * beam.forward.y,
        tz: beam.origin.z + d * beam.forward.z,
        az: Math.atan2(k * beam.normal.x, k * beam.normal.z),
        el: Math.asin(Math.max(-1, Math.min(1, k * beam.normal.y))),
        r: Math.max(30, state.settings.depthCm * 2.5),
      });
      camera.up.set(-beam.forward.x, -beam.forward.y, -beam.forward.z);
      update();
    },
    center: () => {
      const t = thorax();
      if (!t) return;
      freeUp = false;
      camera.up.set(0, 1, 0);
      const p = poseFromControl(t, navigatorState().probe).position;
      orbit.tx = p.x;
      orbit.ty = p.y;
      orbit.tz = p.z - 5;
      orbit.el = Math.max(-0.7, Math.min(0.9, orbit.el));
      orbit.r = 30;
      update();
    },
    preset: (view: CameraPreset) => {
      const t = thorax();
      freeUp = false;
      camera.up.set(0, 1, 0);
      orbit.tx = 2.0 + (t?.heartOffset.x ?? 0);
      orbit.ty = -1.5 + (t?.heartOffset.y ?? 0);
      orbit.tz = -6.2 + (t?.heartOffset.z ?? 0);
      orbit.r = 44;
      switch (view) {
        case 'anterior':
          orbit.az = 0;
          orbit.el = 0.06;
          break;
        case 'posterior':
          orbit.az = Math.PI;
          orbit.el = 0.06;
          break;
        case 'left':
          orbit.az = Math.PI / 2;
          orbit.el = 0.05;
          break;
        case 'right':
          orbit.az = -Math.PI / 2;
          orbit.el = 0.05;
          break;
        case 'superior':
          orbit.az = 0;
          orbit.el = 0.88;
          break;
      }
      update();
    },
  };
  const state = (): NavigatorCameraState => ({
    orbit: { ...orbit },
    up: { x: camera.up.x, y: camera.up.y, z: camera.up.z },
  });
  return { orbit, update, orbitBy, zoom, state };
}
