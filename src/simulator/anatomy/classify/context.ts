import type { Structure, Tissue, TissueSample } from '../tissue';
import type { AnchorsCached } from '../anchors';
import type { HeartModel } from '../heartModel';
import type { ChamberPose } from '../heartPose';

/**
 * State one classification of a heart-frame point threads through its blocks (engineering audit, C2: the
 * classifier was one 1 100-line function whose blocks shared these as locals). The blocks run in a fixed
 * order of priority — valves, left ventricle, aortic root, atria, right ventricle, pericardium — and each may
 * read what the earlier ones computed. One instance is reused per thread: the classifier is single-threaded
 * and is called hundreds of thousands of times per frame.
 */
export interface ClassifyCtx {
  m: HeartModel;
  hp: ChamberPose;
  A: AnchorsCached;
  /** Point in heart frame, after the tamponade swing. */
  x: number;
  y: number;
  z: number;
  out: TissueSample;

  // ---- aortic root coordinates (root.ts) ----
  /** Along the root axis, 0 at the annulus, negative toward the LV; -99 when far from the root. */
  rootT: number;
  /** Radial distance from the (bent) root axis. */
  rootRr: number;
  /** Root radius at (rootT, rootPhi). */
  rootR: number;
  /** Calibration radius used only by the semilunar cusps and coaptation surfaces. */
  rootCuspR: number;
  rootQx: number;
  rootQy: number;
  rootQz: number;
  rootPhi: number;
  /** Inside the aortic lumen from the annulus upward: never LV wall or fibrous skeleton. */
  inRootLumen: boolean;
  /** Inside the outflow tract below it either. */
  inOutflowLumen: boolean;

  // ---- left ventricle (leftVentricle.ts) ----
  /** Intermediate distances shared by the central classifier and the local surface stencil. */
  lvProfile: number;
  lvMotion: number;
  lvInflow: number;
  rvBody: number;
  rvInflow: number;
  rvOutflow: number;
  atrialFace: number;
  az: number;
  levelFrac: number;
  /** Normal of the cavity surface at the point (from lvCavitySdf). */
  nx0: number;
  ny0: number;
  nz0: number;
  /** Signed distance to the unclipped cavity profile united with the inflow, minus regional motion. */
  dEllR: number;
  /** Local wall thickness now. */
  wallT: number;
  /** Wall thickness the septal crest gave up at this point's azimuth and height (decision 223). */
  crestLoss: number;
  /** Height (z) of the mitral hinge at this point's azimuth: saddle and curtain lift (decision 327), read by the root and the atria. */
  zHinge: number;
  /** Distance (cm) from the point to the descending aorta or the vertebral body, which the heart yields to (decision 273). */
  colDist: number;
  /** Distance (cm) to the left atrium's epicardium, its wall's outer face or the appendage's (decision 273). */
  laEpi: number;
  /** Signed distance (cm) to the left atrial cavity, which the coronary sinus keeps its walls from (decision 321). */
  laCav: number;
  /** Per-pose cache of the atrial geometry that does not change within a frame (decisions 320-321): the pose and anchors it
   * was filled for, the four vein segments (ostium, end: 6 numbers each) and the coronary sinus course. */
  atrialHp: unknown;
  atrialA: unknown;
  veinSeg: Float64Array;
  csGeo: Float64Array;
  /** Inside the profile but basal to the annulus and outside the root lumen. */
  inAnnularRegion: boolean;

  // ---- scratch buffers (owned by the context so no module exports mutable state) ----
  /** Normal written by `lvCavitySdf` (leftVentricle.ts), copied into nx0/ny0/nz0. */
  lvNormal: Float64Array;
  /**
   * RV crescent query (rightVentricle.ts): [0] signed distance to the RV cavity united with its inflow and outflow
   * tract — the pericardium reads it as the RV epicardium reference —, [1] inner radius, [2] outer radius.
   */
  rvSdf: Float64Array;
  /** Distance to the base the ventricle vacated as the annulus descended, atrium now (atria.ts, decision 133); 1e3 when none. */
  raSleeve: number;
  /** Distance (cm) to the right atrium's body with its lateral wall (atria.ts, decision 367), for the sac; 1e3 when none. */
  raBody: number;
  /** Distance (cm) to the right atrial appendage's epicardium, for the pericardial sac (decision 323). */
  raaEpi: number;
  /**
   * Distance (cm) from the point to the outer wall of the ascending aorta, as its classifier left it on a miss (decision
   * 389); FAR_FROM_HEART_CM where the vessel is far or not built (the fit of the anchors).
   */
  aaOuter: number;
  /** Distance (cm) to the vestibule's column over the tricuspid ring, short of the annulus (decision 379), for the sac. */
  raColumn: number;
  /**
   * Signed distance (cm) to the inner face of the parietal pericardium the sac was drawn from (parietalSdf), 1e3 without
   * an effusion: left by the pericardium's block at the last point it reached, which over the oblique sinus depends on
   * the heart of the moment. Nothing after the block reads it; pericardium.test.ts does, to find the face in each phase.
   */
  parietal: number;
  /** Unclipped epicardial distance computed by `classifyPericardium` (used by `buildParietalSac`). */
  rawEpi: number;
  /** Scratch of the sleeve's end-diastolic radii. */
  sleeveRad: Float64Array;
}

/** The one context instance (single-threaded classifier). */
export const ctx: ClassifyCtx = {
  m: null as unknown as HeartModel,
  hp: null as unknown as ChamberPose,
  A: null as unknown as AnchorsCached,
  x: 0,
  y: 0,
  z: 0,
  out: null as unknown as TissueSample,
  rootT: -99,
  rootRr: 0,
  rootR: 0,
  rootCuspR: 0,
  rootQx: 0,
  rootQy: 0,
  rootQz: 0,
  rootPhi: 0,
  inRootLumen: false,
  inOutflowLumen: false,
  lvProfile: 0,
  lvMotion: 1,
  lvInflow: 0,
  rvBody: 0,
  rvInflow: 0,
  rvOutflow: 0,
  atrialFace: 0,
  az: 0,
  levelFrac: 0,
  nx0: 0,
  ny0: 0,
  nz0: 1,
  dEllR: 0,
  wallT: 0,
  crestLoss: 0,
  zHinge: 0,
  colDist: 0,
  laEpi: 0,
  laCav: 0,
  atrialHp: null,
  atrialA: null,
  veinSeg: new Float64Array(24),
  csGeo: new Float64Array(16),
  inAnnularRegion: false,
  lvNormal: new Float64Array(3),
  rvSdf: new Float64Array(3),
  raSleeve: 1e3,
  raBody: 1e3,
  raaEpi: 1e3,
  aaOuter: 99,
  raColumn: 1e3,
  parietal: 1e3,
  rawEpi: 1e3,
  sleeveRad: new Float64Array(4),
};

export function setSample(
  out: TissueSample,
  tissue: Tissue,
  sdf: number,
  nx: number,
  ny: number,
  nz: number,
  mx: number,
  my: number,
  mz: number,
  extra: number,
  structure: Structure,
): void {
  const l = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
  out.tissue = tissue;
  out.sdf = sdf;
  out.nx = nx / l;
  out.ny = ny / l;
  out.nz = nz / l;
  out.mx = mx;
  out.my = my;
  out.mz = mz;
  out.extraReflect = extra;
  out.mineralFraction = 0;
  out.membraneCm = 0;
  out.transmural = -1;
  if (out.myo) out.myo.u = -1;
  out.ctSeptalWeight = 0;
  out.isLaaWall = false;
  out.segment = 0;
  out.scar = 0;
  out.structure = structure;
}
