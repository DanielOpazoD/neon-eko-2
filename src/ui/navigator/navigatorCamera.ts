import * as THREE from 'three';
import { useHudStore, useSimStore } from '@/app/store';
import type { ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';

/** What the navigator's scene controls the component holds: the camera's zoom and framing. */
export interface NavigatorZoom {
  zoomBy: (f: number) => void;
  center: () => void;
  overview: () => void;
  plane: () => void;
}

/** The acquisition the navigator shows: the frozen one while frozen (keeping live L/R flip), the live controls otherwise. */
export function navigatorState() {
  const state = useSimStore.getState();
  const hud = useHudStore.getState().hud;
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
  };
  const state = (): NavigatorCameraState => ({
    orbit: { ...orbit },
    up: { x: camera.up.x, y: camera.up.y, z: camera.up.z },
  });
  return { orbit, update, orbitBy, zoom, state };
}
