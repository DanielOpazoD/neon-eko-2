/**
 * A heart read from a label volume (decision 346), for the CPU tracer's `Scene.heartClassifier`: the mean heart of Rodero
 * et al. 2021 voxelised by `tools/offline/anatomy2/rodero-voxelize.ts` (the data stay outside the repository), placed in the model's heart frame by the anatomical frame both share
 * (`atlasFrame.ts`: origin the mitral centre, z to the LV apex, x from the tricuspid centre to the mitral one, y toward the
 * aortic valve) and scaled to the model's LV length. The native LA body is fitted to the case at end diastole before applying the cycle.
 *
 * What the mesh does not have is added the way the analytic heart draws it: the epicardial fat that fills the grooves
 * (the heart's silhouette closed with a ball of EPI_CLOSING_MM, kept where it lies between an atrium and a ventricle or
 * between the ventricles: decision 358), the pericardium PERICARDIUM_CM outside it, and on a miss the distance beyond the
 * sac for the thorax. The atrial walls, which the segmentation draws thicker than CT measures them, keep ATRIAL_WALL_MM
 * from their cavity. The CT has no leaflets, chords or papillary muscles: its atrioventricular
 * valve planes are flat discs, taken as blood, and the analytic heart's apparatus is drawn in the cavities (APPARATUS).
 * The pulmonary valve plane is closed valve, as at end diastole; the aortic one is the root's blood, in which the analytic
 * cusps are drawn over the CT's annulus (decision 373). Where the CT segmentation cut the great vessels they carry on as
 * the analytic heart's (decision 372).
 */
import { normalize, orthonormalBasis, smoothstep, v3, type Vec3 } from '@/core/vec3';
import { atlasMarks } from './atlasFrame';
import { anchorsCached, atrialReferenceHeart } from './anchors';
import { fitRightAtrialBody } from './raGeometry';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { rootRadiusAt, ROOT_STJ_T, ROOT_ASC_T } from './aorticValve';
import { registerAorticExtension, type AorticExtension } from './aorticExtension';
import { ROOT_EXCURSION } from './heartFrame';
import { hingeHeight, MITRAL_ANNULUS_CALCIUM_SHARE } from './mitralValve';
import { lvRegionalMotion } from './lvGeometry';
import { lvSegmentCode, RV_GROOVE_ANTERIOR_RAD, RV_GROOVE_INFERIOR_RAD } from './lvSegments';
import { makeSample } from './tissue';
import { parietalSacDistance, parietalSdf, PERICARDIUM_CM, posteriorColumnDistance } from './classify/pericardium';
import { classifyGreatVessels } from './greatVessels';
import { FAR_FROM_HEART_CM } from './classify';
import { classifyHeart, computeHeartPose, type HeartModel, type HeartPose } from './heartModel';
import { ivcDistance, classifyInferiorCava, raFreeWallDisplacement } from './classify/atriaVessels';
import { ctAtrialSeptumDistance, fitCtAtrium, markCtRightAppendage } from './volume/fitAtrium';
import { fitCtRightVentricle } from './volume/fitRightVentricle';
import { fitCtLeftVentricle } from './volume/fitLeftVentricle';
import type { HeartClassifier } from './sceneClassifier';
import { Structure, Tissue, type TissueSample } from './tissue';
import {
  AORTIC_VALVE_LABEL,
  APPARATUS,
  APPARATUS_HOSTS,
  ATRIAL_TISSUE,
  ATRIAL_WALL_MM,
  ATRIAL_WALLS,
  bakeApparatus,
  cross,
  CRUX_REACH_MM,
  CURTAIN,
  CURTAIN_MM,
  dot,
  edt,
  edtBounded,
  EPI_CLOSING_MM,
  FAT,
  GROOVE_REACH_MM,
  LABELS,
  LEAFLETS,
  LEFT_HOSTS,
  RIGHT_HOSTS,
  meshFrame,
  MITRAL_ANNULUS_MM,
  PULMONARY_VALVE_LABEL,
  ROOT_BLOOD,
  ROOT_WALL,
  SEPTUM_GAP_MM,
  SEPTUM_MM,
  SEPTUM_REACH_MM,
  sub,
  TRICUSPID_ANNULUS_MM,
  TRUNK_BLOOD,
  unit,
  volumeFields,
  type LabelVolume,
  type LabelVolumeHeader,
  type V3,
} from './volume/volumeFields';
import {
  analyticAtrialVolumes,
  AORTIC_CUSP_REACH_CM,
  apicalStretchInverse,
  ATRIAL_PHASE_BINS,
  MITRAL_FADE_CM,
  MITRAL_SECTORS,
  mitralWarpPoint,
  takeMitralRing,
  takeTricuspidRing,
  takeValvePlane,
  TRICUSPID_FADE_CM,
  tricuspidWarpPoint,
  type AorticWarp,
  type MitralWarp,
  type TricuspidWarp,
} from './volume/volumeWarps';
import { fitCtLeftAtrialShoulder } from './volume/leftAtrialShoulder';

export type { AorticWarp, LabelVolume, LabelVolumeHeader, MitralWarp, TricuspidWarp };
export {
  analyticAtrialVolumes,
  AORTIC_CUSP_REACH_CM,
  AORTIC_VALVE_LABEL,
  apicalStretchInverse,
  APPARATUS,
  APPARATUS_HOSTS,
  ATRIAL_PHASE_BINS,
  ATRIAL_TISSUE,
  ATRIAL_WALL_MM,
  CRUX_REACH_MM,
  CURTAIN,
  CURTAIN_MM,
  edt,
  edtBounded,
  EPI_CLOSING_MM,
  FAT,
  GROOVE_REACH_MM,
  LABELS,
  LEAFLETS,
  LEFT_HOSTS,
  RIGHT_HOSTS,
  MITRAL_ANNULUS_MM,
  MITRAL_FADE_CM,
  MITRAL_SECTORS,
  mitralWarpPoint,
  PULMONARY_VALVE_LABEL,
  ROOT_BLOOD,
  SEPTUM_GAP_MM,
  SEPTUM_MM,
  TRICUSPID_ANNULUS_MM,
  TRICUSPID_FADE_CM,
  tricuspidWarpPoint,
  TRUNK_BLOOD,
};

/** Reach (voxels) and width of the Gaussian that weighs the interface normal on the voxels that border an interface. */
const NORMAL_REACH = 5;
const NORMAL_SIGMA = 2.5;
/** The neighbours the border normal sums, with their Gaussian weights: (dx, dy, dz, weight) in a row. */
const NORMAL_OFFSETS = (() => {
  const o: number[] = [];
  for (let w = -NORMAL_REACH; w <= NORMAL_REACH; w++)
    for (let u = -NORMAL_REACH; u <= NORMAL_REACH; u++)
      for (let t = -NORMAL_REACH; t <= NORMAL_REACH; t++) {
        const r2 = t * t + u * u + w * w;
        if (r2 === 0 || r2 > NORMAL_REACH * NORMAL_REACH) continue;
        o.push(t, u, w, Math.exp(-r2 / (2 * NORMAL_SIGMA * NORMAL_SIGMA)));
      }
  return Float64Array.from(o);
})();
/**
 * Rotation of the LV at end-systole (degrees, positive counterclockwise seen from the apex), at its base and its apex,
 * linear in between: Kocabay et al. 2014 (healthy adults by speckle tracking, base −6.9 ± 3.5°, apex +13.0 ± 6.5°).
 */
export const TWIST_BASE_DEG = -6.9;
export const TWIST_APEX_DEG = 13.0;
/** Height of the slices of the motion tables (cm), and their angular sectors around the LV slice's centre. */
export const SLICE_CM = 0.25;
export const SECTORS = 36;
/** Width (cm) of the band beyond the LV epicardium over which the LV's radial motion and twist fade out. */
export const LV_FADE_CM = 1.5;
/** Heights (cm, from the mitral centre toward the apex) over which the LV's motion starts below the annulus. */
export const LV_BAND_CM: readonly [number, number] = [-1, 0];
/** Heights (cm) over which the atria's radial motion fades out toward the annulus. */
export const ATRIAL_BAND_CM: readonly [number, number] = [0.5, -0.5];
/** Distances (over the RV's slice radius) over which the RV free wall's inward motion fades out. */
export const RV_REACH: readonly [number, number] = [1.6, 2.4];
// The regional inlet follows the tricuspid ring while the body and outflow empty.
// Leave enough shortening in these latter regions to reach the case's pulmonary stroke volume.
const MIN_RV_RADIAL_SCALE = 0.30;
export const CAVITY_TIP_CM = 0.1;
export const CAP_WALL_CM = 1;
/** Share of the LV length beyond which the LV wall is the apex. */
export const APEX_SHARE = 0.85;
/** Septal → lateral coordinate (cm) over which the base's descent goes from MAPSE (LV side) to TAPSE (RV free wall). */
export const RV_DESCENT_FROM_CM = -1.5;
export const RV_DESCENT_TO_CM = -3.5;
/** Full longitudinal coupling across the native sinuses, then taper into adjacent tissue (annular radii). */
export const CT_ROOT_RADII = [1.5, 2.25] as const;
/** Native outflow and proximal trunk support in annular radii. */
export const CT_PULMONARY_RADII = [1.55, 2.25] as const;
export const CT_PULMONARY_STEP = [-1.75, -0.45, 0.8, 1.9] as const;
export const CT_PULMONARY_FRONT = [-0.65, -0.15] as const;
// Follow the atrial material only at the ostium. The respiratory measurement
// zone begins farther down the cava, where the original pose and calibre apply.
export const CT_IVC_OSTIUM_FOLLOW_CM = 0.15;
export const CT_IVC_OSTIUM_FADE_CM = 0.65;
/** Voxels of each atrium's cavity over which the radial scale that gives its volume is solved. */
const ATRIAL_SAMPLES = 4000;


/** Default coupling between regional AHA-17 motion and local longitudinal wall thickening (A100-certified optimum). */
export const DEFAULT_RWMA_LZ_COUPLING = 1.0;

/** Extra air padding (voxels per face) added around remodeled `ct4d` volumes so chamber fits never clip grid bounds. */
const CT4D_GRID_PAD_VOX = 8;
/**
 * Maximum anteroposterior offset (cm) of the four-chamber anchor `crux()` on remodeled `ct4d` volumes.
 * Real human 4D CT hearts sit with their anatomical crux ~0.9–1.15 cm posterior to the mitral–tricuspid–apex plane,
 * which rotates the canonical A4C plane behind the RV free wall and TV; capping `|y|` opens all four chambers + both
 * AV valves while staying slightly posterior of the aortic root and leaving legacy `'rodero'` bit-identical.
 */
const CT4D_CRUX_MAX_ABS_Y_CM = 0.25;

function padLabelVolume(vol: LabelVolume, pad: number): LabelVolume {
  if (pad <= 0) return vol;
  const [nx, ny, nz] = vol.header.dims;
  const [px, py, pz] = [nx + 2 * pad, ny + 2 * pad, nz + 2 * pad];
  const vox = vol.header.voxelMm;
  const labels = new Uint8Array(px * py * pz);
  for (let k = 0; k < nz; k++) {
    for (let j = 0; j < ny; j++) {
      const srcOff = nx * (j + ny * k);
      const dstOff = pad + px * (j + pad + py * (k + pad));
      labels.set(vol.labels.subarray(srcOff, srcOff + nx), dstOff);
    }
  }
  return {
    header: {
      ...vol.header,
      dims: [px, py, pz],
      origin: [
        vol.header.origin[0] - pad * vox,
        vol.header.origin[1] - pad * vox,
        vol.header.origin[2] - pad * vox,
      ],
    },
    labels,
  };
}

export interface VolumeHeartBuildOptions {
  /** Apply case-matched LV phenotypic remodeling (HOCM asymmetric septum / AR eccentric dilation) for `ct4d`. */
  remodelLv?: boolean;
  /** Sub-voxel tangent-plane interface distance so HIGH-tier & Write-Zoom specular highlights stay crisp (default true). */
  subVoxelSdf?: boolean;
  /** True regional 4D AHA-17 contraction & systolic thickening modulation for RWMA cases (default true). */
  regionalMotion?: boolean;
  /** Coupling of regional motion to local longitudinal thickening (0..1; default DEFAULT_RWMA_LZ_COUPLING). */
  rwmaLzCoupling?: number;
}

export interface VolumeHeartOptions {
  /**
   * The analytic heart's pose whose leaflets and chords are drawn in the volume's cavities. Its papillary muscles and
   * moderator band are those of `motion.endDiastole` carried with the walls when the volume moves, of this pose when not.
   */
  apparatus?: HeartPose;
  /** The cycle's pose that moves the volume (decision 350), and the end-diastolic pose the volume stands for. */
  motion?: { pose: HeartPose; endDiastole: HeartPose };
}

/**
 * The bound volume as the GPU samples it (decision 353): its labels (baked apparatus, annuli and groove fat included),
 * per voxel the distance beyond the epicardium (mm), or negative septal weight inside the LA wall,
 * the distance to the nearest interface (mm) and the unit normal in mesh axes
 * (octahedral), the LV and RV slice tables (GPU_SLICE_COLUMNS per slice: LV centre, RV centre and radius, then the
 * endocardial and epicardial radius of each sector) and the geometry the shader maps points with.
 */
export interface VolumeGpuData {
  dims: V3;
  labels: Uint8Array;
  fields: Float32Array;
  slices: Float32Array;
  nSlices: number;
  /** Grid origin (mm, mesh), voxel (mm), mesh frame (origin, axes), anatomical frame (origin, axes, heart frame). */
  gridOrigin: V3;
  voxelMm: number;
  mesh: { o: V3; ex: V3; ey: V3; ez: V3; far: number };
  frame: { origin: V3; ex: V3; ey: V3; ez: V3 };
  /** cm of the model per mm of the mesh, LV length (cm), handedness of the twist. */
  k: number;
  lvLength: number;
  hand: number;
  /** Per atrium (left, right): axis centre x, y (cm), reach (cm), 1 when the volume has it. */
  atria: number[];
  raMidZ: number;
  /** Native tricuspid centre (x, y, z) and RV cavity tip (z), in anatomical cm at ED. */
  rvInlet: [number, number, number, number];
  /** CT aortic hinge and radius, in local ED coordinates. Zero radius disables the root field. */
  aorticHinge: [number, number, number, number];
  aorticAxis: V3;
  pulmonaryHinge: [number, number, number, number];
  pulmonaryAxis: V3;
  /** Where the longitudinal stretch's ramp starts (the cavity's tip) and ends (the epicardial apex), cm (decision 362). */
  apicalRamp: [number, number];
  /**
   * Regional 4D RWMA normalization scale (`1 / meanRegionalMotion`, or `0` when uniform contraction applies)
   * and longitudinal thickening coupling `rwmaLzCoupling` (Ronda 75).
   */
  regional: [number, number];
  /** Whether sub-voxel tangent-plane interface distance is active for specular recovery at HIGH tier. */
  subVoxelSdf: boolean;
}
/** Columns of a slice in `VolumeGpuData.slices`: LV cx, cy, RV cx, cy, radius, then 36 endocardial and 36 epicardial radii. */
export const GPU_SLICE_COLUMNS = 5 + 2 * SECTORS;

/**
 * The motion of one frame (decision 350), what the backward map needs besides the volume's own geometry: the base's descent
 * on the left and the right (cm), the LV's longitudinal stretch and emptied fraction, the twist at full weight (rad per
 * degree of the profile), the atrial roof (cm), each atrium's radial scale and the RV free wall's.
 */
export interface MotionParams {
  sL: number;
  sR: number;
  /** Excursion of the pulmonary hinge along the native longitudinal frame (cm). */
  sP: number;
  lambda: number;
  /**
   * The longitudinal stretch at the epicardial apex (decision 362): it grows linearly from the cavity's at its tip, and
   * its mean over the cap is the thickening of the wall CAP_WALL_CM before the tip.
   */
  capLambda: number;
  alpha: number;
  twist: number;
  roof: number;
  atrialScales: number[];
  raCollapse: number;
  rvCollapse: number;
  septalShiftCm: number;
  rvRatio: number;
  /** Lateral pericardial tamponade swing (cm; active on TC 4D, 0 on legacy Rodero). */
  swingX?: number;
}

/** A point carried back to end diastole, in the anatomical frame (cm), and the twist (rad) that carried it. */
export interface ReferencePoint {
  x: number;
  y: number;
  z: number;
  twist: number;
}

export interface VolumeHeart {
  /** Companion geometry for the native atlas, including the synthetic attachments. */
  referenceHeart: HeartModel;
  endDiastole: HeartPose;
  /** Fitted end-diastolic LA blood centroid in heart coordinates (cm). */
  leftAtrialCentre: V3;
  rightAtrialCentre: V3;
  /** True when this CT heart swings laterally with `pose.swingX` (tamponade coherence on TC 4D). */
  swings?: boolean;
  /** Native end-diastolic tricuspid valve centre in heart coordinates (cm). */
  tricuspidCentre: V3;
  /** Translation from the analytic caval insertion to the blood interface in the registered CT, cm. */
  ivcOffset: V3 | null;
  /** The volume's heart: static at end diastole, or moved by `motion`; with the analytic valve apparatus if asked. */
  classifier(options?: VolumeHeartOptions): HeartClassifier;
  /**
   * The backward map of the motion at `pose` (decision 350): where the tissue now at anatomical point (x, y, z) (cm) lay
   * at end diastole. Identity at end diastole.
   */
  toReference(
    pose: HeartPose,
    endDiastole: HeartPose,
  ): (x: number, y: number, z: number, out: ReferencePoint) => void;
  /**
   * The LV cross-sections of the volume at end diastole, every SLICE_CM from the mitral centre: the cavity's centre and,
   * per sector of 360°/SECTORS around it, the endocardial and epicardial radii of the sector's area (cm; slice-major).
   */
  lvSlices: { cx: Float64Array; cy: Float64Array; rEndo: Float64Array; rEpi: Float64Array };
  /** The motion of the frame at `pose` (decision 350), the numbers the GPU's backward map takes (decision 353). */
  motionParams(pose: HeartPose, endDiastole: HeartPose): MotionParams;
  /** What the GPU samples (decision 353): built on first request and kept. */
  gpu(): VolumeGpuData;
  /** Signed axial and radial distances to the segmented aortic hinge in the displayed frame (cm).
   * The returned transform is shared by all samples acquired at one cardiac pose. */
  lvotSection(pose: HeartPose): ((x:number,y:number,z:number) => { axialCm:number; radialCm:number; radiusCm:number }) | null;
  /** Centre and outward axis of the imaged aortic cusp tips in the moving CT, in heart coordinates. */
  aorticTipFrame(pose: HeartPose, tipHeightCm: number): { centre: Vec3; axis: Vec3 } | null;
  /** The volume's label at a heart-frame point (cm), the groove fat as 254; −1 beyond the grid. */
  labelAt(hx: number, hy: number, hz: number): number;
  /** cm of the model per mm of the mesh. */
  cmPerMm: number;
  /**
   * The crux (decision 360): where the interatrial septum meets the atrioventricular junction at end diastole, in the
   * heart frame (cm); computed on first request. The four-chamber plane of this heart passes through it.
   */
  crux(): [number, number, number];
  /** The map of the root onto the analytic aortic valve at `pose` (decision 373); null when the CT has no valve plane. */
  aorticWarp(pose: HeartPose): AorticWarp | null;
  /** Proximal continuation placed at the registered distal lumen of the segmented aortic root. */
  aorticContinuation(pose: HeartPose): AorticExtension;
  /** The map of the trunk onto the analytic pulmonary valve at `pose` (decision 375); null without a valve plane. */
  pulmonaryWarp(pose: HeartPose): AorticWarp | null;
  /** The map of the left heart onto the analytic mitral apparatus at `pose` (decision 374); null without an annulus. */
  mitralWarp(pose: HeartPose): MitralWarp | null;
  /** The map of the right heart onto the analytic tricuspid apparatus at `pose` (Ronda 80); null on legacy Rodero. */
  tricuspidWarp(pose: HeartPose): TricuspidWarp | null;
  /** Project a physical point on the analytic leaflet into the displayed, moving CT apparatus. */
  mitralImagingPoint(pose: HeartPose, point: V3): V3;
}

/** A label volume in the frame of `heart`, aligned by its end-diastolic pose `endDiastole`. */
export function volumeHeart(
  vol: LabelVolume,
  caseHeart: HeartModel,
  caseEd: HeartPose,
  buildOptions: VolumeHeartBuildOptions = {},
): VolumeHeart {
  const remodelLv = buildOptions.remodelLv ?? false;
  const subVoxelSdf = buildOptions.subVoxelSdf ?? true;
  const regionalMotionEnabled = buildOptions.regionalMotion ?? true;
  const rwmaLzCoupling = buildOptions.rwmaLzCoupling ?? DEFAULT_RWMA_LZ_COUPLING;
  const srcVol = remodelLv ? padLabelVolume(vol, CT4D_GRID_PAD_VOX) : vol;
  // Keep the CT fit and its volume curve on their calibrated atrial geometry.
  const heart = atrialReferenceHeart(caseHeart);
  const beat = heart.referenceBeat;
  if (beat && heart.raBodyScale !== undefined) {
    heart.raBodyScale = undefined;
    heart.raBodyScale = fitRightAtrialBody(
      heart, cycleStateAt(beat, (beat.timings.tricuspidOpenS - 0.004) / beat.rrS),
    );
  }
  const endDiastole = computeHeartPose(heart, caseEd.state);
  const h0 = srcVol.header;
  const M = meshFrame(h0);
  const marks = atlasMarks(heart, endDiastole);
  const F = marks.frame;
  const k = marks.lvLength / M.far;
  const label = bakeApparatus(srcVol, heart, endDiastole, M, F, k);
  const anchors0 = anchorsCached(heart);
  const aorticPlane = takeValvePlane(
    srcVol.header,
    label,
    M,
    F,
    k,
    anchors0.avAxis,
    AORTIC_VALVE_LABEL,
    ROOT_BLOOD,
  );
  const hinge = aorticPlane?.centre;
  const offset: V3 = hinge ? sub(hinge, F.origin) : [0, 0, 0];
  const aorticHinge: [number, number, number, number] = [
    dot(offset, F.ex), dot(offset, F.ey), dot(offset, F.ez), aorticPlane?.radius ?? 0,
  ];
  const rootReach = ROOT_ASC_T + CT_ROOT_RADII[1] * aorticHinge[3];
  const aorticAxis: V3 = aorticPlane
    ? [dot(aorticPlane.axis, F.ex), dot(aorticPlane.axis, F.ey), dot(aorticPlane.axis, F.ez)]
    : [0, 0, 1];
  const pulmonaryPlane = takeValvePlane(
    srcVol.header,
    label,
    M,
    F,
    k,
    anchors0.paDir,
    PULMONARY_VALVE_LABEL,
    TRUNK_BLOOD,
  );
  const pulmonaryOffset: V3 = pulmonaryPlane ? sub(pulmonaryPlane.centre, F.origin) : [0, 0, 0];
  const pulmonaryHinge: VolumeGpuData['pulmonaryHinge'] = [
    dot(pulmonaryOffset, F.ex), dot(pulmonaryOffset, F.ey), dot(pulmonaryOffset, F.ez),
    pulmonaryPlane?.radius ?? 0,
  ];
  const pulmonaryAxis: V3 = pulmonaryPlane
    ? [dot(pulmonaryPlane.axis, F.ex), dot(pulmonaryPlane.axis, F.ey), dot(pulmonaryPlane.axis, F.ez)]
    : [0, 0, 1];
  let motionLabels = label;
  const ctSeptalWeight = new Uint8Array(label.length);
  const { h, dEpi, dIf } = volumeFields(h0, label, () => {
    if (remodelLv) {
      fitCtLeftVentricle(h0, label, k, heart.anatomy.lv);
    }
    fitCtRightVentricle(h0, label, k, heart.anatomy.rv.basalDiameterCm, heart.anatomy.rv.lengthCm);
    const target = analyticAtrialVolumes(heart, endDiastole, true);
    const septum = ctAtrialSeptumDistance(h0, label, 30);
    fitCtAtrium(h0, label, k, target.la, 'la', septum, remodelLv);
    markCtRightAppendage(h0, label);
    fitCtAtrium(h0, label, k, target.ra, 'ra', septum, remodelLv);
    motionLabels = fitCtLeftAtrialShoulder(h0, label);
    // Backscatter follows the fitted shared wall, its septal-roof insertion, and terminal
    // atrial muscle bordering the pulmonary venous inlets so A4C walls stay continuous at
    // grazing incidence without modifying ostial blood or vessel walls.
    const fittedSeptum = ctAtrialSeptumDistance(h0, label, 30);
    const pulmonaryBlood = edtBounded(h0.dims, (v) => label[v]! >= 12 && label[v]! <= 15, 16 / h0.voxelMm);
    const [sx, sy] = h0.dims;
    for (let v = 0; v < label.length; v++) {
      if (label[v] !== 3) continue;
      const nearSharedWall = Math.max(0, 1 - fittedSeptum[v]! * h0.voxelMm / SEPTUM_MM);
      const ix = v % sx;
      const iy = Math.floor(v / sx) % sy;
      const iz = Math.floor(v / (sx * sy));
      const vOffset: V3 = [
        h0.origin[0] + (ix + 0.5) * h0.voxelMm - M.o[0],
        h0.origin[1] + (iy + 0.5) * h0.voxelMm - M.o[1],
        h0.origin[2] + (iz + 0.5) * h0.voxelMm - M.o[2],
      ];
      const depthMm = -dot(vOffset, M.ez);
      const fromHinge = smoothstep(4, 16, depthMm);
      const nearInsertion = 1 - smoothstep(3, 21, fittedSeptum[v]! * h0.voxelMm);
      const inletMm = pulmonaryBlood[v]! * h0.voxelMm;
      const nearInlet = smoothstep(1.5, 4, inletMm) * (1 - smoothstep(7, 14, inletMm));
      const junction = 1 - smoothstep(11, 27, fittedSeptum[v]! * h0.voxelMm);
      const distalMuscle = fromHinge * nearInlet * junction;
      const septalArc = smoothstep(24, 31, depthMm) * (1 - smoothstep(39, 51, depthMm));
      const mural =
        (1 - smoothstep(4, 17, fittedSeptum[v]! * h0.voxelMm)) *
        smoothstep(2, 8, inletMm) *
        septalArc;
      const native = nearSharedWall * nearSharedWall * (3 - 2 * nearSharedWall);
      const weight = Math.min(1, native + 0.9 * fromHinge * nearInsertion + 0.75 * distalMuscle + mural);
      ctSeptalWeight[v] = Math.round(255 * weight);
    }
  }, remodelLv);
  const annularCalcium = MITRAL_ANNULUS_CALCIUM_SHARE * heart.anatomy.mitral.calcification;
  const mitralRing = takeMitralRing(h, label, M, F, k, endDiastole, remodelLv);
  const tricuspidRing = remodelLv ? takeTricuspidRing(h, label, M, F, k) : null;
  const dims = h.dims;
  const [nx, ny, nz] = dims;
  const vox = h.voxelMm;
  const cls = (l: number): number => (l === FAT ? 1 : (LABELS[l]?.[0] ?? 0) + 2);

  const at = (i: number, j: number, kk: number): number => i + nx * (j + ny * kk);
  const clampI = (i: number, n: number): number => (i < 0 ? 0 : i >= n ? n - 1 : i);
  /** The twist (rad) of the sample being classified, applied to its normal. */
  let normalTwist = 0;
  /** Material coordinates: where the tissue lay at end diastole, so the speckle moves with it. */
  const setMaterial = (q: TissueSample, x: number, y: number, z: number): void => {
    q.segment = 0;
    q.scar = 0;
    q.transmural = -1;
    q.mx = x;
    q.my = y;
    q.mz = z;
    q.extraReflect = 0;
    q.membraneCm = 0;
  };
  /** A gradient in mesh axes turned into the heart frame, unit, into `q`. */
  const toHeart = (gx: number, gy: number, gz: number, q: TissueSample): void => {
    const g: V3 = [gx, gy, gz];
    // mesh → anatomical frame → heart frame
    const a0 = dot(g, M.ex),
      a1 = dot(g, M.ey);
    // turned with the twist that carried the tissue here (about the anatomical z)
    const ct = Math.cos(normalTwist),
      st = Math.sin(normalTwist);
    const a: V3 = [a0 * ct - a1 * st, a0 * st + a1 * ct, dot(g, M.ez)];
    const n: V3 = [
      a[0] * F.ex[0] + a[1] * F.ey[0] + a[2] * F.ez[0],
      a[0] * F.ex[1] + a[1] * F.ey[1] + a[2] * F.ez[1],
      a[0] * F.ex[2] + a[1] * F.ey[2] + a[2] * F.ez[2],
    ];
    const l = Math.hypot(...n);
    if (l === 0) {
      q.nx = 0;
      q.ny = 0;
      q.nz = 1;
      return;
    }
    q.nx = n[0] / l;
    q.ny = n[1] / l;
    q.nz = n[2] / l;
  };
  /** Outward normal of a smooth field (central differences). */
  const fieldNormal = (
    fld: Float32Array,
    i: number,
    j: number,
    kk: number,
    q: TissueSample,
  ): void =>
    toHeart(
      fld[at(clampI(i + 1, nx), j, kk)]! - fld[at(clampI(i - 1, nx), j, kk)]!,
      fld[at(i, clampI(j + 1, ny), kk)]! - fld[at(i, clampI(j - 1, ny), kk)]!,
      fld[at(i, j, clampI(kk + 1, nz))]! - fld[at(i, j, clampI(kk - 1, nz))]!,
      q,
    );
  /**
   * Normal of the interfaces around a voxel's tissue, in mesh axes (not unit). Off the interface, the gradient of the
   * distance to it (the direction to the nearest interface, smooth: Euclidean). On the voxels that border it, where that
   * distance has a kink and no gradient, the Gaussian-weighted gradient of the indicator of the voxel's own class over
   * ±NORMAL_REACH voxels: a 3-voxel Sobel followed the staircase of an inclined surface and missed its normal by 10°. Each
   * bordering voxel's normal is worked out once and kept. The GPU's table holds the same normals (`gpu()`).
   */
  const borderNormals = new Map<number, V3>();
  const meshNormal = (i: number, j: number, kk: number): V3 => {
    const v = at(i, j, kk);
    if (dIf[v]! > vox)
      return [
        dIf[at(clampI(i + 1, nx), j, kk)]! - dIf[at(clampI(i - 1, nx), j, kk)]!,
        dIf[at(i, clampI(j + 1, ny), kk)]! - dIf[at(i, clampI(j - 1, ny), kk)]!,
        dIf[at(i, j, clampI(kk + 1, nz))]! - dIf[at(i, j, clampI(kk - 1, nz))]!,
      ];
    const kept = borderNormals.get(v);
    if (kept) return kept;
    const c = cls(label[v]!);
    let gx = 0,
      gy = 0,
      gz = 0;
    const inner =
      i >= NORMAL_REACH &&
      j >= NORMAL_REACH &&
      kk >= NORMAL_REACH &&
      i < nx - NORMAL_REACH &&
      j < ny - NORMAL_REACH &&
      kk < nz - NORMAL_REACH;
    for (let o = 0; o < NORMAL_OFFSETS.length; o += 4) {
      const t = NORMAL_OFFSETS[o]!,
        u = NORMAL_OFFSETS[o + 1]!,
        w = NORMAL_OFFSETS[o + 2]!;
      const l = inner
        ? label[v + t + nx * (u + ny * w)]!
        : label[at(clampI(i + t, nx), clampI(j + u, ny), clampI(kk + w, nz))]!;
      if (cls(l) === c) continue;
      // the other tissue lies along +r: the outward normal points there
      const wt = NORMAL_OFFSETS[o + 3]!;
      gx += wt * t;
      gy += wt * u;
      gz += wt * w;
    }
    const n: V3 = [gx, gy, gz];
    borderNormals.set(v, n);
    return n;
  };
  const classNormal = (i: number, j: number, kk: number, q: TissueSample): void => {
    const n = meshNormal(i, j, kk);
    toHeart(n[0], n[1], n[2], q);
  };

  // heart frame (cm) → anatomical frame (mm of the mesh) → grid (voxels); the last point mapped, in `g`
  const g = { ax: 0, ay: 0, az: 0, fi: 0, fj: 0, fk: 0 };
  const toGrid = (hx: number, hy: number, hz: number): void => {
    const d: V3 = [hx - F.origin[0], hy - F.origin[1], hz - F.origin[2]];
    g.ax = dot(d, F.ex) / k;
    g.ay = dot(d, F.ey) / k;
    g.az = dot(d, F.ez) / k;
    g.fi = (M.o[0] + g.ax * M.ex[0] + g.ay * M.ey[0] + g.az * M.ez[0] - h.origin[0]) / vox;
    g.fj = (M.o[1] + g.ax * M.ex[1] + g.ay * M.ey[1] + g.az * M.ez[1] - h.origin[1]) / vox;
    g.fk = (M.o[2] + g.ax * M.ex[2] + g.ay * M.ey[2] + g.az * M.ez[2] - h.origin[2]) / vox;
  };
  const labelAt = (hx: number, hy: number, hz: number): number => {
    toGrid(hx, hy, hz);
    const i = Math.floor(g.fi),
      j = Math.floor(g.fj),
      kk = Math.floor(g.fk);
    return i < 0 || j < 0 || kk < 0 || i >= nx || j >= ny || kk >= nz ? -1 : label[at(i, j, kk)]!;
  };

  // ---- motion (decision 350): geometry of the volume at end diastole, in the anatomical frame (cm) ----
  const L = marks.lvLength;
  const nSlices = Math.ceil(L / SLICE_CM) + 1;
  const voxCm3 = (vox * k) ** 3;
  /** Every voxel of the labels asked, in the anatomical frame (cm). */
  const eachVoxel = (
    want: Set<number>,
    f: (l: number, x: number, y: number, z: number) => void,
  ): void => {
    for (let kk = 0; kk < nz; kk++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const l = motionLabels[at(i, j, kk)]!;
          if (!want.has(l)) continue;
          const m: V3 = [
            h.origin[0] + (i + 0.5) * vox - M.o[0],
            h.origin[1] + (j + 0.5) * vox - M.o[1],
            h.origin[2] + (kk + 0.5) * vox - M.o[2],
          ];
          f(l, dot(m, M.ex) * k, dot(m, M.ey) * k, dot(m, M.ez) * k);
        }
  };
  // The CT labels the cut ostium, not the longitudinal intrahepatic IVC. Register the
  // respiratory vessel and its hepatic tributary to the common RA/IVC voxel faces.
  const ivcOffset = ((): V3 | null => {
    const sum: V3 = [0, 0, 0];
    let count = 0;
    for (let v = 0; v < label.length; v++) {
      if (label[v] !== 17) continue;
      const i = v % nx,
        j = Math.floor(v / nx) % ny,
        z = Math.floor(v / (nx * ny));
      for (const [di, dj, dk] of [
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, -1],
      ] as const) {
        if (
          i + di < 0 ||
          i + di >= nx ||
          j + dj < 0 ||
          j + dj >= ny ||
          z + dk < 0 ||
          z + dk >= nz ||
          label[at(i + di, j + dj, z + dk)] !== 34
        )
          continue;
        const mesh: V3 = [
          h.origin[0] + (i + 0.5 + 0.5 * di) * vox - M.o[0],
          h.origin[1] + (j + 0.5 + 0.5 * dj) * vox - M.o[1],
          h.origin[2] + (z + 0.5 + 0.5 * dk) * vox - M.o[2],
        ];
        const x = dot(mesh, M.ex) * k,
          y = dot(mesh, M.ey) * k,
          zz = dot(mesh, M.ez) * k;
        for (let m = 0; m < 3; m++)
          sum[m]! += F.origin[m]! + x * F.ex[m]! + y * F.ey[m]! + zz * F.ez[m]!;
        count++;
      }
    }
    return count
      ? [
          sum[0] / count - anchors0.ivcA.x,
          sum[1] / count - anchors0.ivcA.y,
          sum[2] / count - anchors0.ivcA.z,
        ]
      : null;
  })();
  const ivcAxis = unit([
    anchors0.ivcB.x - anchors0.ivcA.x,
    anchors0.ivcB.y - anchors0.ivcA.y,
    anchors0.ivcB.z - anchors0.ivcA.z,
  ]);
  const sliceOf = (z: number): number => Math.round(z / SLICE_CM);
  // first pass: the cavities' centres per slice (LV, RV) and per atrium, and the atrial roof
  const cnt = { lv: new Float64Array(nSlices), rv: new Float64Array(nSlices) };
  const sum = {
    lvx: new Float64Array(nSlices),
    lvy: new Float64Array(nSlices),
    rvx: new Float64Array(nSlices),
    rvy: new Float64Array(nSlices),
  };
  const atria = [
    { cav: 33, n: 0, x: 0, y: 0, z: 0, cx: 0, cy: 0, r: 0 },
    { cav: 34, n: 0, x: 0, y: 0, z: 0, cx: 0, cy: 0, r: 0 },
  ];
  let zRoof = 0;
  const rvMin: V3 = [Infinity, Infinity, Infinity], rvMax: V3 = [-Infinity, -Infinity, -Infinity];
  eachVoxel(new Set([31, 32, 3, 4, 33, 34]), (l, x, y, z) => {
    if (l === 32) {
      rvMin[0] = Math.min(rvMin[0], x); rvMax[0] = Math.max(rvMax[0], x);
      rvMin[1] = Math.min(rvMin[1], y); rvMax[1] = Math.max(rvMax[1], y);
      rvMin[2] = Math.min(rvMin[2], z); rvMax[2] = Math.max(rvMax[2], z);
    }
    const si = sliceOf(z);
    if (l === 31 || l === 32) {
      if (si < 0 || si >= nSlices) return;
      if (l === 31) {
        cnt.lv[si]!++;
        sum.lvx[si]! += x;
        sum.lvy[si]! += y;
      } else {
        cnt.rv[si]!++;
        sum.rvx[si]! += x;
        sum.rvy[si]! += y;
      }
      return;
    }
    zRoof = Math.min(zRoof, z);
    for (const a2 of atria)
      if (l === a2.cav) {
        a2.n++;
        a2.x += x;
        a2.y += y;
        a2.z += z;
      }
  });
  const centre = (n: Float64Array, sx: Float64Array, sy: Float64Array) => {
    const cx = new Float64Array(nSlices),
      cy = new Float64Array(nSlices);
    let last = -1;
    for (let si = 0; si < nSlices; si++)
      if (n[si]! > 0) {
        cx[si] = sx[si]! / n[si]!;
        cy[si] = sy[si]! / n[si]!;
        if (last < 0) for (let t = 0; t < si; t++) [cx[t], cy[t]] = [cx[si]!, cy[si]!];
        last = si;
      } else if (last >= 0) [cx[si], cy[si]] = [cx[last]!, cy[last]!];
    return { cx, cy };
  };
  const lvC = centre(cnt.lv, sum.lvx, sum.lvy);
  const rvC = centre(cnt.rv, sum.rvx, sum.rvy);
  const tvFromOrigin = sub(h.landmarks.tricuspid, M.o);
  const tricuspidZ = k * dot(tvFromOrigin, M.ez);
  const rvInlet: [number, number, number, number] = [
    k * dot(tvFromOrigin, M.ex), k * dot(tvFromOrigin, M.ey), tricuspidZ,
    rvMax[2] > tricuspidZ ? rvMax[2] : tricuspidZ + L,
  ];
  for (const a2 of atria) {
    a2.cx = a2.x / Math.max(1, a2.n);
    a2.cy = a2.y / Math.max(1, a2.n);
  }
  // second pass: the LV's sector areas around its slice centre, the RV's radius, the atria's reach
  const secCav = new Float64Array(nSlices * SECTORS),
    secMyo = new Float64Array(nSlices * SECTORS);
  const rvArea = new Float64Array(nSlices);
  const atrialDist: number[][] = [[], []];
  const atrialZ: number[][] = [[], []];
  eachVoxel(new Set([1, 31, 32, 33, 34]), (l, x, y, z) => {
    if (l === 33 || l === 34) {
      const a2 = atria[l - 33]!;
      atrialDist[l - 33]!.push(Math.hypot(x - a2.cx, y - a2.cy));
      atrialZ[l - 33]!.push(z);
      return;
    }
    const si = sliceOf(z);
    if (si < 0 || si >= nSlices) return;
    if (l === 32) {
      rvArea[si]! += voxCm3 / SLICE_CM;
      return;
    }
    const th = Math.atan2(y - lvC.cy[si]!, x - lvC.cx[si]!);
    const ti = (Math.floor(((th + Math.PI) / (2 * Math.PI)) * SECTORS) + SECTORS) % SECTORS;
    (l === 31 ? secCav : secMyo)[si * SECTORS + ti]! += voxCm3 / SLICE_CM;
  });
  for (let a = 0; a < 2; a++) {
    const d = [...atrialDist[a]!].sort((p, q) => p - q);
    atria[a]!.r = d.length ? d[Math.floor(0.9 * (d.length - 1))]! : 1;
  }
  // radii of the sectors' areas (a wedge of angle Δθ and area a: r = √(2a/Δθ)), smoothed over the neighbouring sectors
  // and slices so that the noise of the voxels does not ripple the wall
  const dth = (2 * Math.PI) / SECTORS;
  const rawEndo = new Float64Array(nSlices * SECTORS),
    rawEpi = new Float64Array(nSlices * SECTORS);
  for (let c = 0; c < rawEndo.length; c++) {
    rawEndo[c] = Math.sqrt((2 * secCav[c]!) / dth);
    rawEpi[c] = Math.sqrt((2 * (secCav[c]! + secMyo[c]!)) / dth);
  }
  const smoothTable = (t: Float64Array): Float64Array => {
    const o = new Float64Array(t.length);
    for (let si = 0; si < nSlices; si++)
      for (let ti = 0; ti < SECTORS; ti++) {
        let acc = 0,
          wsum = 0;
        for (let ds = -1; ds <= 1; ds++)
          for (let dt = -1; dt <= 1; dt++) {
            const s2 = si + ds;
            if (s2 < 0 || s2 >= nSlices) continue;
            const w = (2 - Math.abs(ds)) * (2 - Math.abs(dt));
            acc += w * t[s2 * SECTORS + ((ti + dt + SECTORS) % SECTORS)]!;
            wsum += w;
          }
        o[si * SECTORS + ti] = acc / wsum;
      }
    return o;
  };
  const lvSlices = {
    cx: lvC.cx,
    cy: lvC.cy,
    rEndo: smoothTable(rawEndo),
    rEpi: smoothTable(rawEpi),
  };
  const rvR = Float64Array.from(rvArea, (a) => Math.sqrt(a / Math.PI));
  // the cavity's tip, where the cap's ramp of the longitudinal stretch starts (decision 362)
  const meanRow = (t: Float64Array, si: number): number => {
    let acc = 0;
    for (let ti = 0; ti < SECTORS; ti++) acc += t[si * SECTORS + ti]!;
    return acc / SECTORS;
  };
  let zTip = L - SLICE_CM;
  for (let si = 1; si < nSlices; si++) {
    const m0 = meanRow(lvSlices.rEndo, si - 1),
      m1 = meanRow(lvSlices.rEndo, si);
    if (m0 >= CAVITY_TIP_CM && m1 < CAVITY_TIP_CM) {
      zTip = Math.min(L - SLICE_CM, (si - 1 + (m0 - CAVITY_TIP_CM) / (m0 - m1)) * SLICE_CM);
      break;
    }
  }
  const capCm = L - zTip;
  // Precompute mean regional LV motion across sectors when RWMA is active so regional contraction preserves case LVEF
  // while genuinely arresting inward excursion and systolic thickening in akinetic segments (Ronda 75).
  let regionalInvMean = 0;
  if (regionalMotionEnabled && heart.regionalMeanFrac > 0) {
    let mSum = 0;
    let mCnt = 0;
    const zSteps = 16;
    for (let zi = 0; zi < zSteps; zi++) {
      const levelFrac = (zi + 0.5) / zSteps;
      for (let ti = 0; ti < SECTORS; ti++) {
        const th = -Math.PI + ((ti + 0.5) * 2 * Math.PI) / SECTORS;
        mSum += lvRegionalMotion(heart.segAmp, th, levelFrac);
        mCnt++;
      }
    }
    const meanM = mCnt > 0 ? mSum / mCnt : 1;
    regionalInvMean = 1 / Math.max(0.25, meanM);
  }
  const regionalActive = regionalInvMean > 0;
  /** The cavity's longitudinal stretch for a base descent s0 and the stretch la at the apex: the LV's end stays at L. */
  const cavityLambda = (s0: number, la: number): number =>
    (L - s0 - (la * capCm) / 2) / (zTip + capCm / 2);
  /** The wall's thickening at height z under the cavity's stretch lc and emptied fraction alpha, mean of the sectors. */
  const wallThickening = (z: number, lc: number, alpha: number): number => {
    const si = Math.min(nSlices - 1, Math.max(0, Math.round(z / SLICE_CM)));
    let acc = 0;
    for (let ti = 0; ti < SECTORS; ti++) {
      const re = lvSlices.rEndo[si * SECTORS + ti]!,
        rp = lvSlices.rEpi[si * SECTORS + ti]!;
      const endo = re * Math.sqrt((1 - alpha) / lc),
        epi = Math.sqrt(Math.max(0, rp * rp - alpha * re * re) / lc);
      acc += rp > re ? (epi - endo) / (rp - re) : 1;
    }
    return acc / SECTORS;
  };
  const slice = (z: number, t: Float64Array): number => {
    const f = Math.min(nSlices - 1, Math.max(0, z / SLICE_CM));
    const i0 = Math.floor(f),
      i1 = Math.min(nSlices - 1, i0 + 1);
    return t[i0]! + (t[i1]! - t[i0]!) * (f - i0);
  };
  /** A sector table at height z and angle th, interpolated in both. */
  const sector = (z: number, th: number, t: Float64Array): number => {
    const f = Math.min(nSlices - 1, Math.max(0, z / SLICE_CM));
    const i0 = Math.floor(f),
      i1 = Math.min(nSlices - 1, i0 + 1);
    const g2 = ((th + Math.PI) / dth - 0.5 + SECTORS) % SECTORS;
    const t0 = Math.floor(g2),
      t1 = (t0 + 1) % SECTORS,
      ft = g2 - t0;
    const at2 = (si: number): number =>
      t[si * SECTORS + t0]! + (t[si * SECTORS + t1]! - t[si * SECTORS + t0]!) * ft;
    return at2(i0) + (at2(i1) - at2(i0)) * (f - i0);
  };
  const smooth = (e0: number, e1: number, x: number): number => {
    const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };
  /** The atrial radial motion's weight at height z and normalised distance d (distance over the atrium's reach). */
  const atrialWeight = (z: number, d: number, r: number): number =>
    smooth(ATRIAL_BAND_CM[0], ATRIAL_BAND_CM[1], z) * (1 - smooth(1, 1 + 1 / r, d));
  /**
   * How much the atrium's cavity grows in cross-section under a radial scale `sc` with the weights the map applies: the
   * mean of the area element's change (1 + (sc − 1)w)(1 + (sc − 1)(w + d·w′)) over a sample of its voxels.
   */
  const atrialSamples = atria.map((a2, i) => {
    const d = atrialDist[i]!,
      z = atrialZ[i]!;
    const stride = Math.max(1, Math.floor(d.length / ATRIAL_SAMPLES));
    const out: [number, number][] = [];
    for (let n = 0; n < d.length; n += stride) out.push([d[n]! / a2.r, z[n]!]);
    return out;
  });
  const areaRatio = (i: number, sc: number): number => {
    const r = atria[i]!.r,
      pts = atrialSamples[i]!;
    if (!pts.length) return 1;
    let m = 0;
    for (const [d, z] of pts) {
      const w = atrialWeight(z, d, r);
      const dw = (atrialWeight(z, d + 1e-3, r) - atrialWeight(z, d - 1e-3, r)) / 2e-3;
      m += (1 + (sc - 1) * w) * (1 + (sc - 1) * (w + d * dw));
    }
    return m / pts.length;
  };
  /** The radial scale that makes the atrium's cross-section grow by `target`, by bisection. */
  const atrialScaleFor = (i: number, target: number): number => {
    let lo = 0.5,
      hi = 2.5;
    for (let it = 0; it < 30; it++) {
      const mid = (lo + hi) / 2;
      if (areaRatio(i, mid) < target) lo = mid;
      else hi = mid;
    }
    return (lo + hi) / 2;
  };
  // right-handed heart frame: positive twist turns from x (lateral) toward y (anterior) seen from the apex
  const det3 = (a: V3, b: V3, c: V3): number => dot(a, cross(b, c));
  const hand = Math.sign(det3(F.ex, F.ey, F.ez)) || 1;

  /** The volume's label at an anatomical point (cm); −1 beyond the grid. */
  const labelAtAnat = (x: number, y: number, z: number): number => {
    const ax = x / k,
      ay = y / k,
      az = z / k;
    const i = Math.floor((M.o[0] + ax * M.ex[0] + ay * M.ey[0] + az * M.ez[0] - h.origin[0]) / vox);
    const j = Math.floor((M.o[1] + ax * M.ex[1] + ay * M.ey[1] + az * M.ez[1] - h.origin[1]) / vox);
    const kk = Math.floor(
      (M.o[2] + ax * M.ex[2] + ay * M.ey[2] + az * M.ez[2] - h.origin[2]) / vox,
    );
    return i < 0 || j < 0 || kk < 0 || i >= nx || j >= ny || kk >= nz ? -1 : label[at(i, j, kk)]!;
  };
  // the atria's scales of each bin of the cycle, solved once (they depend on the phase alone, as their curve does)
  const atrialScaleBins = new Map<number, number[]>();
  let rvGain = 1;
  const motionParams = (pose: HeartPose, ed: HeartPose): MotionParams => {
    const sL = pose.zAnn - ed.zAnn;
    const sR = pose.tvZ - ed.tvZ;
    const alpha = Math.max(0, 1 - pose.state.lvVolumeMl / pose.state.edvMl);
    // the apical cap thickens as the wall before the cavity's tip does (its mean stretch, the ramp's mid value), and the
    // cavity takes the rest of the base's descent
    let lambda = 1 - sL / L,
      capLambda = 1;
    for (let it = 0; it < 4; it++) {
      capLambda = 2 * wallThickening(zTip - CAP_WALL_CM, lambda, alpha) - lambda;
      lambda = cavityLambda(sL, capLambda);
    }
    const twist = pose.state.contraction * hand * (Math.PI / 180);
    const roof = Math.min(-0.5, zRoof);
    // each atrium follows the volume curve of the analytic atrium: the volume's longitudinal step already stretches it
    // by 1 + s/|roof|, and the radial scale does the rest
    const vNow = analyticAtrialVolumes(heart, pose, true),
      vEd = analyticAtrialVolumes(heart, ed, true);
    const ratios = [vNow.la / vEd.la, vNow.ra / vEd.ra];
    const bin = Math.round(pose.state.phase * ATRIAL_PHASE_BINS) % ATRIAL_PHASE_BINS;
    const keptScales = atrialScaleBins.get(bin);
    const atrialScales =
      keptScales ??
      atria.map((a2, i) => {
        // the longitudinal step stretches the atrium above the annular plane by 1 + s/|roof| and compresses what of it lies
        // below the plane (the right atrium reaches below the mitral centre) by 1 − s/L: its mean over the atrium's voxels
        const sA = sL + (sR - sL) * smooth(RV_DESCENT_FROM_CM, RV_DESCENT_TO_CM, a2.cx);
        const pts = atrialSamples[i]!;
        let stretch = 0;
        for (const [, z] of pts) stretch += z < 0 ? 1 + sA / -roof : 1 - sA / L;
        stretch = pts.length ? stretch / pts.length : 1;
        return atrialScaleFor(i, ratios[i]! / stretch);
      });
    if (!keptScales) atrialScaleBins.set(bin, atrialScales);
    const rvRatio = Math.max(MIN_RV_RADIAL_SCALE, 1 - rvGain * (1 - pose.rvScale / ed.rvScale));
    return {
      sL,
      sR,
      sP: pose.pvZ - ed.pvZ,
      lambda,
      capLambda,
      alpha,
      twist,
      roof,
      atrialScales,
      rvRatio,
      raCollapse: pose.raCollapse,
      rvCollapse: pose.rvCollapse,
      septalShiftCm: pose.septalShiftCm,
      ...(remodelLv ? { swingX: pose.swingX } : {}),
    };
  };
  const backward = (
    mp: MotionParams,
    leafletInterior = false,
  ): ((x: number, y: number, z: number, out: ReferencePoint) => void) => {
    const { sL, sR, lambda, capLambda, alpha, twist, roof, atrialScales, rvRatio } = mp;
    /** The longitudinal stretch at reference height zr (decision 362): the cavity's lc, then the cap's ramp to the apex. */
    const stretchAt = (zr: number, lc: number): number =>
      zr <= zTip ? lc : lc + (capLambda - lc) * Math.min(1, (zr - zTip) / capCm);
    return (x, y, z, out) => {
      // the LV's radial motion and twist, in the cross-section, toward the slice's centre
      // (the longitudinal step leaves x and y alone, so the slice is found by undoing it first)
      const s0 = sL + (sR - sL) * smooth(RV_DESCENT_FROM_CM, RV_DESCENT_TO_CM, x);
      // the cavity's stretch where the base descends by s0 (the septum and the RV side descend toward the tricuspid's)
      const lc = cavityLambda(s0, capLambda);
      let zr =
        z >= L || z <= roof
          ? z
          : z >= s0
            ? apicalStretchInverse(z - s0, lc, capLambda, zTip, L)
            : (z - s0) / (1 + s0 / -roof);
      // The native root crosses the LV–RV descent gradient. Carry its sinuses with the
      // aortic hinge, blending into the LVOT, adjacent myocardium and ascending aorta.
      const rootZ = z - ROOT_EXCURSION * sL;
      const dx = x - aorticHinge[0], dy = y - aorticHinge[1], dz = rootZ - aorticHinge[2];
      const radius = aorticHinge[3];
      let aorticWeight = 0;
      if (radius > 0 && Math.abs(dz) < rootReach && Math.abs(dx) < rootReach) {
        const axial = dx * aorticAxis[0] + dy * aorticAxis[1] + dz * aorticAxis[2];
        if (axial > -radius && axial < ROOT_ASC_T + radius) {
          const radial2 = Math.max(0, dx * dx + dy * dy + dz * dz - axial * axial) / (radius * radius);
          aorticWeight = (1 - smooth(CT_ROOT_RADII[0] ** 2, CT_ROOT_RADII[1] ** 2, radial2))
            * smooth(-radius, 0, axial) * (1 - smooth(ROOT_STJ_T, ROOT_ASC_T + radius, axial));
          zr += aorticWeight * (rootZ - zr);
        }
      }
      // The proximal outflow moves with the pulmonary valve. The tricuspid
      // descent across this wall would lift the thin infundibulum into a spike.
      const pr = pulmonaryHinge[3];
      if (pr > 0 && aorticWeight < 1) {
        const pulmonaryZ = z - mp.sP;
        const px = (x - pulmonaryHinge[0]) / pr;
        const py = (y - pulmonaryHinge[1]) / pr;
        const pz = (pulmonaryZ - pulmonaryHinge[2]) / pr;
        const axial = px * pulmonaryAxis[0] + py * pulmonaryAxis[1] + pz * pulmonaryAxis[2];
        const [base, outflow, trunk, distal] = CT_PULMONARY_STEP;
        if (axial > base && axial < distal && py > CT_PULMONARY_FRONT[0]) {
          const radial2 = Math.max(0, px * px + py * py + pz * pz - axial * axial);
          const weight = (1 - smooth(CT_PULMONARY_RADII[0] ** 2, CT_PULMONARY_RADII[1] ** 2, radial2))
            * smooth(base, outflow, axial) * (1 - smooth(trunk, distal, axial));
          const front = smooth(...CT_PULMONARY_FRONT, py);
          zr += (1 - aorticWeight) * front * weight * (pulmonaryZ - zr);
        }
      }
      // the radial step keeps the cross-section's area times its height with the LV's stretch (the base's descent at the
      // mitral annulus). With the descent of each point the map shears where the descent turns toward the tricuspid's,
      // and the wall grew 2.6 % instead of 1.5 % by end systole (decision 363)
      const lz = stretchAt(zr, lambda);
      // Pressure overload indents the middle of the septum. Spread the slice in its
      // anteroposterior axis as it narrows across the septum, preserving cavity area.
      if (mp.septalShiftCm > 0 && zr > 0 && zr < L) {
        const cx = slice(zr, lvSlices.cx),
          cy = slice(zr, lvSlices.cy);
        const radius = Math.max(0.7, sector(zr, Math.PI, lvSlices.rEndo));
        const level = Math.max(0, 1 - ((zr / L - 0.45) / 0.45) ** 2);
        const displacement = mp.septalShiftCm * level;
        const rNow = radius * Math.sqrt(Math.max(0.16, 1 - alpha) / lz);
        const outer = 1 - smooth(1.4, 2.6, Math.hypot(x - cx, y - cy) / rNow);
        y = cy + (y - cy) / (1 + (0.34 * displacement * outer) / rNow);
        const strip = Math.max(0, 1 - ((y - cy) / rNow) ** 2);
        x -= displacement * strip * strip * (1 - smooth(-0.7, 0.25, (x - cx) / rNow)) * outer;
      }
      let px = x,
        py = y,
        rot = 0,
        lvReach = 0;
      const wz = smooth(LV_BAND_CM[0], LV_BAND_CM[1], zr);
      if (wz > 0) {
        const cx = slice(zr, lvSlices.cx),
          cy = slice(zr, lvSlices.cy);
        const dx = x - cx,
          dy = y - cy;
        const rNow = Math.hypot(dx, dy);
        // the sector the point lies in now: the twist turns the tissue by at most a sector or two
        const th0 = Math.atan2(dy, dx);
        const re = sector(zr, th0, lvSlices.rEndo),
          rp = sector(zr, th0, lvSlices.rEpi);
        let alphaLoc = alpha;
        let lzLoc = lz;
        if (regionalActive) {
          const levelFrac = Math.min(1, Math.max(0, zr / Math.max(zTip, 1)));
          const mLoc = lvRegionalMotion(heart.segAmp, th0, levelFrac);
          alphaLoc = Math.max(-0.35, Math.min(0.9, alpha * mLoc * regionalInvMean));
          lzLoc = Math.max(0.55, 1 + (lz - 1) * (1 - rwmaLzCoupling + rwmaLzCoupling * mLoc));
        }
        const A = alphaLoc * re * re;
        const rEpiNow = Math.sqrt(Math.max(0, rp * rp - A) / lzLoc);
        lvReach = 1 - smooth(rEpiNow, rEpiNow + LV_FADE_CM, rNow);
        const w = wz * lvReach;
        if (w > 0) {
          // The incompressible *wall* maps the current endocardium to re. Inside it
          // scale the cavity radius to the same boundary (also guarantees strictly finite,
          // C0-continuous radial extension for negative dyskinetic mLoc < 0).
          const remaining = Math.max(1e-6, 1 - alphaLoc);
          const referenceRadius =
            (leafletInterior || alphaLoc < 0) && lzLoc * rNow * rNow < remaining * re * re
              ? rNow * Math.sqrt(lzLoc / remaining)
              : Math.sqrt(Math.max(0, lzLoc * rNow * rNow + A));
          const r = rNow + (referenceRadius - rNow) * w;
          const zeta = Math.min(1, Math.max(0, zr / L));
          rot = -twist * (TWIST_BASE_DEG + (TWIST_APEX_DEG - TWIST_BASE_DEG) * zeta) * w;
          const th = Math.atan2(dy, dx) + rot;
          const f = rNow > 1e-9 ? r : 0;
          px = cx + f * Math.cos(th);
          py = cy + f * Math.sin(th);
        }
      }
      // The RV inflow follows the tricuspid ring. The anterior body and outflow shorten
      // about the local slice centre, which lies well anterior to the lateral tricuspid hinge.
      if (wz > 0 && (rvRatio !== 1 || mp.rvCollapse > 0) && lvReach < 1) {
        const rcx = slice(zr, rvC.cx),
          rcy = slice(zr, rvC.cy),
          rr = slice(zr, rvR);
        if (rr > 0) {
          const d = Math.hypot(px - rcx, py - rcy) / rr;
          const w = wz * (1 - lvReach) * (1 - smooth(RV_REACH[0], RV_REACH[1], d));
          if (w > 0) {
            const fromRingY = py - rvInlet[1];
            const inflow = 1 - smooth(0, rr, fromRingY);
            const body = smooth(tricuspidZ, tricuspidZ + 0.45 * (rvInlet[3] - tricuspidZ), zr);
            const mobile = 1 - inflow * (1 - body);
            const scale = 1 + (rvRatio - 1) * w * mobile;
            // Preserve anteroposterior motion of the hinge relative to the descending valve plane.
            const anchored = inflow * (1 - smooth(tricuspidZ, rvInlet[3], zr));
            const pivotX = rcx + (rvInlet[0] - rcx) * anchored;
            const inletY = rvInlet[1] + fromRingY * (1 - smooth(0, 0.5 * rr, fromRingY));
            const pivotY = rcy + (inletY - rcy) * anchored;
            if (mp.rvCollapse > 0) {
              const lat = (rcx - px) / rr, ant = (py - rcy) / rr;
              const side = smooth(-0.7, 0.35, lat + 0.32 * ant);
              const base = smooth(-0.08, 0.1, zr / L) * (1 - smooth(0.43, 0.78, zr / L));
              const collapse = 1 - 0.45 * mp.rvCollapse * w * side * base * mobile;
              px = rcx + (px - rcx) / collapse;
              py = rcy + (py - rcy) / collapse;
            }
            px = pivotX + (px - pivotX) / scale;
            py = pivotY + (py - pivotY) / scale;
          }
        }
      }
      // the atria: their reservoir and booster, radial about each atrium's axis, above the annulus. A point belongs to the
      // atrium whose own scaling carries it back onto that atrium's tissue (the left first); elsewhere to the nearer one,
      // by distance over each one's reach. By distance alone the larger right atrium took the left's septal side and
      // scaled it about its own axis: the left grew 1.15 times where 1.26 was asked.
      const wa = smooth(ATRIAL_BAND_CM[0], ATRIAL_BAND_CM[1], zr);
      if (wa > 0 && (atria[0]!.n || atria[1]!.n)) {
        const back = (ai: number): [number, number] => {
          const a2 = atria[ai]!;
          const d = Math.hypot(px - a2.cx, py - a2.cy) / a2.r;
          const w = atrialWeight(zr, d, a2.r);
          const sc = 1 + (atrialScales[ai]! - 1) * w;
          const xRef = a2.cx + (px - a2.cx) / sc;
          const yRef = a2.cy + (py - a2.cy) / sc;
          if (ai === 0 || !mp.raCollapse) return [xRef, yRef];
          const mid = a2.z / a2.n;
          const shift = raFreeWallDisplacement(mp.raCollapse, (a2.cx - xRef) / a2.r,
            (yRef - a2.cy) / a2.r, (zr - mid) / Math.max(0.8, Math.abs(mid)));
          return [xRef - shift, yRef];
        };
        let chosen: [number, number] | null = null;
        for (let ai = 0; ai < atria.length && !chosen; ai++) {
          if (!atria[ai]!.n) continue;
          const c = back(ai);
          if (ATRIAL_TISSUE[ai]!.has(labelAtAnat(c[0], c[1], zr))) chosen = c;
        }
        if (!chosen) {
          let best = Infinity,
            ai = 0;
          for (let a = 0; a < atria.length; a++) {
            if (!atria[a]!.n) continue;
            const d = Math.hypot(px - atria[a]!.cx, py - atria[a]!.cy) / atria[a]!.r;
            if (d < best) {
              best = d;
              ai = a;
            }
          }
          chosen = back(ai);
        }
        px = chosen[0];
        py = chosen[1];
      }
      out.x = px;
      out.y = py;
      out.z = zr;
      out.twist = rot;
    };
  };
  const toReference = (pose: HeartPose, ed: HeartPose) => backward(motionParams(pose, ed));

  // Calibrate the CT free wall once in 3D. The same radial excursion empties different
  // amounts in a crescent with different dimensions. Neither an imaging plane nor a FAC
  // reading is an input. Both renderers subsequently use the same scalar per frame.
  const ejection = heart.rvReferenceEjection;
  if (ejection && ejection.strokeMl > 0 && Number.isFinite(rvMin[0])) {
    const peak = motionParams(computeHeartPose(heart, ejection.state), endDiastole);
    const referenceShortening = 1 - peak.rvRatio;
    if (referenceShortening > 0.001) {
      const blood = (l: number) => l === 32 || l === 8 || l === 41 || l === 42;
      const ref = { x: 0, y: 0, z: 0, twist: 0 };
      const step = 0.36;
      const volume = (params?: MotionParams) => {
        const back = params && backward(params);
        let n = 0;
        for (let z = rvMin[2] - 1; z < rvMax[2] + 1; z += step)
          for (let y = rvMin[1] - 1; y < rvMax[1] + 1; y += step)
            for (let x = rvMin[0] - 1; x < rvMax[0] + 1; x += step) {
              if (back) back(x, y, z, ref);
              const label = back ? labelAtAnat(ref.x, ref.y, ref.z) : labelAtAnat(x, y, z);
              if (blood(label)) n++;
            }
        return n * step ** 3;
      };
      const target = volume() - ejection.strokeMl;
      let lo = MIN_RV_RADIAL_SCALE, hi = 1;
      for (let i = 0; i < 8; i++) {
        const mid = (lo + hi) / 2;
        if (volume({ ...peak, rvRatio: mid }) < target) lo = mid;
        else hi = mid;
      }
      rvGain = (1 - (lo + hi) / 2) / referenceShortening;
    }
  }

  // the anatomical frame (cm) of a heart-frame point, and back
  const toAnat = (hx: number, hy: number, hz: number, o: V3): void => {
    const d: V3 = [hx - F.origin[0], hy - F.origin[1], hz - F.origin[2]];
    o[0] = dot(d, F.ex);
    o[1] = dot(d, F.ey);
    o[2] = dot(d, F.ez);
  };
  const toHeartPoint = (a: ReferencePoint, o: V3): void => {
    for (let c = 0; c < 3; c++)
      o[c] = F.origin[c]! + a.x * F.ex[c]! + a.y * F.ey[c]! + a.z * F.ez[c]!;
  };

  // Invert the material map of this pose at a landmark measured in the reference CT.
  const displayedPoints = (pose: HeartPose) => {
    const back = toReference(pose, endDiastole);
    const sx = remodelLv ? pose.swingX : 0;
    const local: V3 = [0, 0, 0],
      hp: V3 = [0, 0, 0];
    const ref: ReferencePoint = { x: 0, y: 0, z: 0, twist: 0 };
    return (target: V3): V3 | null => {
      const p: V3 = [target[0] + sx, target[1], target[2]];
      for (let k = 0; k < 32; k++) {
        toAnat(p[0] - sx, p[1], p[2], local);
        back(...local, ref);
        toHeartPoint(ref, hp);
        const dx = target[0] - hp[0],
          dy = target[1] - hp[1],
          dz = target[2] - hp[2];
        if (Math.hypot(dx, dy, dz) < 0.004) return p;
        p[0] += 0.6 * dx;
        p[1] += 0.6 * dy;
        p[2] += 0.6 * dz;
      }
      return null;
    };
  };

  const lvotSections = new WeakMap<HeartPose, NonNullable<ReturnType<VolumeHeart['lvotSection']>>>();
  const lvotSection: VolumeHeart['lvotSection'] = (pose) => {
    if (!aorticPlane) return null;
    const cached = lvotSections.get(pose);
    if (cached) return cached;
    const { centre, axis, radius } = aorticPlane;
    const current = displayedPoints(pose);
    const tangent = unit(cross(axis, Math.abs(axis[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0]));
    const across = cross(axis, tangent);
    const ringPoint = (u: V3): V3 => [
      centre[0] + radius * u[0],
      centre[1] + radius * u[1],
      centre[2] + radius * u[2],
    ];
    const c = current(centre),
      a = current(ringPoint(tangent)),
      b = current(ringPoint(across));
    if (!c || !a || !b) return null;
    const u: V3 = [a[0] - c[0], a[1] - c[1], a[2] - c[2]],
      v: V3 = [b[0] - c[0], b[1] - c[1], b[2] - c[2]];
    const perpendicular = cross(u, v),
      areaScale = Math.hypot(...perpendicular);
    if (areaScale < 0.01) return null;
    const normal = unit(perpendicular);
    const section = (x: number, y: number, z: number) => {
      const dx = x - c[0],
        dy = y - c[1],
        dz = z - c[2];
      const axialCm = dx * normal[0] + dy * normal[1] + dz * normal[2];
      return {
        axialCm,
        radialCm: Math.hypot(
          dx - axialCm * normal[0],
          dy - axialCm * normal[1],
          dz - axialCm * normal[2],
        ),
        radiusCm: Math.sqrt(areaScale),
      };
    };
    lvotSections.set(pose, section);
    return section;
  };

  const classifier = (options: VolumeHeartOptions = {}): HeartClassifier => {
    const motion = options.motion && motionParams(options.motion.pose, options.motion.endDiastole);
    const back = motion && backward(motion);
    const leafletBack = motion && options.apparatus && backward(motion, true);
    const cur: V3 = [0, 0, 0],
      refH: V3 = [0, 0, 0];
    const ref: ReferencePoint = { x: 0, y: 0, z: 0, twist: 0 };
    const warp = options.apparatus ? aorticWarp(options.apparatus) : null;
    const registrationPose = options.motion?.pose ?? endDiastole;
    const registered = options.apparatus && aorticContinuation(registrationPose);
    const hasRegisteredAorta = !!registered && registered !== registrationPose.aorta;
    const continuation = hasRegisteredAorta ? registered : options.apparatus?.aorta;
    const pWarp = options.apparatus ? pulmonaryWarp(options.apparatus) : null;
    const mWarp = options.apparatus ? mitralWarp(options.apparatus) : null;
    const tWarp = options.apparatus ? tricuspidWarp(options.apparatus) : null;
    const swingX = motion?.swingX ?? (remodelLv ? (options.apparatus?.swingX ?? 0) : 0);
    const mq: V3 = [0, 0, 0];
    const envelope = options.apparatus?.effusion ? anchorsCached(heart) : null;
    const sac = envelope?.parietal;
    return (hx, hy, hz, q) => {
      const hxBody = hx - swingX;
      let rx = hxBody,
        ry = hy,
        rz = hz;
      if (back) {
        toAnat(hxBody, hy, hz, cur);
        back(cur[0], cur[1], cur[2], ref);
        toHeartPoint(ref, refH);
        rx = refH[0];
        ry = refH[1];
        rz = refH[2];
        normalTwist = -ref.twist;
      } else normalTwist = 0;
      toGrid(rx, ry, rz);
      const { ax, ay, az, fi, fj, fk } = g;
      const i = Math.floor(fi),
        j = Math.floor(fj),
        kk = Math.floor(fk);
      q.segment = 0;
      q.scar = 0;
      q.membraneCm = 0;
      q.transmural = -1;
      q.ctSeptalWeight = 0;
      const outside = i < 0 || j < 0 || kk < 0 || i >= nx || j >= ny || kk >= nz;
      const v = outside ? -1 : at(i, j, kk);
      const l = outside ? 0 : label[v]!;
      if (
        ivcOffset &&
        options.apparatus &&
        (l === 0 || l === FAT || l === 4 || l === 17 || l === 24)
      ) {
        const px = hx - ivcOffset[0], py = hy - ivcOffset[1], pz = hz - ivcOffset[2];
        const station = (px - anchors0.ivcA.x) * ivcAxis[0] +
          (py - anchors0.ivcA.y) * ivcAxis[1] +
          (pz - anchors0.ivcA.z) * ivcAxis[2];
        const follow = 1 - smoothstep(CT_IVC_OSTIUM_FOLLOW_CM, CT_IVC_OSTIUM_FADE_CM, station);
        const x = px + follow * (rx - hx),
          y = py + follow * (ry - hy),
          z = pz + follow * (rz - hz);
        const d = ivcDistance(anchors0, options.apparatus.ivcCollapse, x, y, z);
        if (classifyInferiorCava(anchors0, d, x, y, z, q)) return true;
        if (l === 17 || l === 24) {
          q.sdf = 0.12;
          return false;
        }
      }
      // Keep the native outer wall and root labels. Only a source wall inside the
      // distal fitted lumen becomes blood at the overlap.
      const rootWall = l === ROOT_WALL && hasRegisteredAorta;
      let de = 0;
      if (l === 0) {
        // beyond the grid: its margin plus the way out to it; inside it, the distance beyond the epicardium
        de = outside
          ? (dEpi[at(clampI(i, nx), clampI(j, ny), clampI(kk, nz))]! +
              Math.hypot(
                Math.max(0, -fi, fi - nx),
                Math.max(0, -fj, fj - ny),
                Math.max(0, -fk, fk - nz),
              ) *
                vox) *
            k
          : dEpi[v]! * k;
      }
      if (l === 0 || rootWall) {
        q.sdf = l === 0 ? de - PERICARDIUM_CM : FAR_FROM_HEART_CM;
        if (
          options.apparatus && classifyGreatVessels(heart, options.apparatus, hx, hy, hz, q, continuation) &&
          (l === 0 || (q.structure === Structure.AscendingAorta && q.tissue === Tissue.Blood))
        ) {
          if (rootWall) q.structure = Structure.AorticRoot;
          return true;
        }
      }
      if (l === 0) {
        if (outside || de >= PERICARDIUM_CM) {
          if (!sac || !envelope) return false;
          // Between the moving native epicardium and the fixed parietal sac of the case.
          const { colU: u, colAorta: a, colSpine: s, laPostN: n } = envelope;
          const column = posteriorColumnDistance(hx, hy, hz, u.x, u.y, u.z, a.x, a.y, a.z,
            s.x, s.y, s.z, n.x, n.y, n.z);
          const par = parietalSdf(parietalSacDistance(sac, hx, hy, hz), column);
          q.sdf = Math.min(de, par) - PERICARDIUM_CM;
          if (par >= PERICARDIUM_CM) return false;
          const dx = hx-sac.cx, dy = hy-sac.cy, dz = hz-sac.cz;
          const radius = Math.hypot(dx,dy,dz) || 1;
          q.nx=dx/radius; q.ny=dy/radius; q.nz=dz/radius;
          setMaterial(q,hx,hy,hz);
          q.tissue = par < 0 ? Tissue.Fluid : Tissue.Pericardium;
          q.structure = par < 0 ? Structure.PericardialEffusion : Structure.Pericardium;
          q.sdf = par < 0 ? Math.max(par, PERICARDIUM_CM - de) : -Math.min(par, PERICARDIUM_CM - par);
          return true;
        }
        setMaterial(q, rx, ry, rz);
        q.tissue = Tissue.Pericardium;
        q.structure = Structure.Pericardium;
        q.sdf = -Math.min(de, PERICARDIUM_CM - de);
        fieldNormal(dEpi, i, j, kk, q);
        return true;
      }
      // the analytic leaflets and chords where the analytic heart has them now; the papillary muscles and the moderator
      // band are the volume's own voxels, baked at end diastole and carried with the walls (decision 353). In the root
      // over the CT's annulus, the analytic cusps, carried onto it (decision 373)
      if (options.apparatus) {
        let aortic = false;
        if (warp && l === ROOT_BLOOD) {
          const t =
            (rx - warp.centre[0]) * warp.axis[0] +
            (ry - warp.centre[1]) * warp.axis[1] +
            (rz - warp.centre[2]) * warp.axis[2];
          aortic = t >= AORTIC_CUSP_REACH_CM[0] && t <= AORTIC_CUSP_REACH_CM[1];
        }
        // in the trunk over the CT's pulmonary valve plane, the analytic pulmonary cusps (decision 375)
        let pulmonary = false;
        if (pWarp && l === TRUNK_BLOOD) {
          const t =
            (rx - pWarp.centre[0]) * pWarp.axis[0] +
            (ry - pWarp.centre[1]) * pWarp.axis[1] +
            (rz - pWarp.centre[2]) * pWarp.axis[2];
          pulmonary = t >= AORTIC_CUSP_REACH_CM[0] && t <= AORTIC_CUSP_REACH_CM[1];
        }
        if (aortic || pulmonary || APPARATUS_HOSTS.has(l)) {
          const w = aortic ? warp!.m : pulmonary ? pWarp!.m : [];
          const wo = aortic ? warp!.o : pulmonary ? pWarp!.o : [0, 0, 0];
          // the mitral leaflets and their chords carried onto the CT's annulus (decision 374)
          if (!aortic && !pulmonary && mWarp && LEFT_HOSTS.has(l)) {
            if (leafletBack) {
              leafletBack(...cur, ref);
              toHeartPoint(ref, refH);
            } else {
              refH[0] = hxBody;
              refH[1] = hy;
              refH[2] = hz;
            }
            mitralWarpPoint(mWarp, ...refH, hx, hy, hz, mq);
          } else if (!aortic && !pulmonary && tWarp && RIGHT_HOSTS.has(l)) {
            tricuspidWarpPoint(tWarp, rx, ry, rz, hx, hy, hz, mq);
          } else {
            mq[0] = hx;
            mq[1] = hy;
            mq[2] = hz;
          }
          const semilunar = aortic || pulmonary;
          const px = semilunar ? w[0]! * rx + w[1]! * ry + w[2]! * rz + wo[0]! : mq[0],
            py = semilunar ? w[3]! * rx + w[4]! * ry + w[5]! * rz + wo[1]! : mq[1],
            pz = semilunar ? w[6]! * rx + w[7]! * ry + w[8]! * rz + wo[2]! : mq[2];
          if (
            classifyHeart(heart, options.apparatus, px, py, pz, q) &&
            (aortic
              ? q.structure === Structure.AorticValve
              : pulmonary
                ? q.structure === Structure.PulmonaryValve
                : LEAFLETS.has(q.structure))
          ) {
            if (semilunar) {
              // The inverse registration maps CT positions to analytic valve positions.
              // Transform the surface normal back into the frame of the insonating beam.
              const nx = w[0]! * q.nx + w[3]! * q.ny + w[6]! * q.nz;
              const ny = w[1]! * q.nx + w[4]! * q.ny + w[7]! * q.nz;
              const nz = w[2]! * q.nx + w[5]! * q.ny + w[8]! * q.nz;
              const scale = Math.hypot(nx, ny, nz) || 1;
              q.nx = nx / scale; q.ny = ny / scale; q.nz = nz / scale;
              if (q.membraneCm) q.membraneCm /= scale;
            }
            return true;
          }
        }
      }
      setMaterial(q, rx, ry, rz);
      const lab = l === FAT ? null : LABELS[l];
      if (l !== FAT && !lab) {
        q.sdf = PERICARDIUM_CM;
        return false;
      }
      q.tissue = lab ? lab[0] : Tissue.Fat;
      q.structure = lab ? lab[1] : Structure.EpicardialFat;
      // The CT supplies the fibrous ring itself. The case supplies its mineral content.
      if (q.structure === Structure.MitralAnnulus) q.extraReflect = annularCalcium;
      if (l === 3 || l === 4) q.ctSeptalWeight = ctSeptalWeight[v]! / 255;
      if (l === 1) {
        // the LV wall by its sector around the long axis, the apex beyond 85 % of the length
        const phi = Math.atan2(ay, ax);
        q.structure =
          az > APEX_SHARE * M.far
            ? Structure.LvApex
            : Math.abs(phi) < Math.PI / 4
              ? Structure.LvWallLateral
              : Math.abs(phi) > (3 * Math.PI) / 4
                ? Structure.LvWallSeptal
                : phi > 0
                  ? Structure.LvWallAnterior
                  : Structure.LvWallInferior;
        // The CT motion tables describe both LV surfaces in the reference anatomy (cm).
        const z = az * k;
        const dx = ax * k - slice(z, lvSlices.cx);
        const dy = ay * k - slice(z, lvSlices.cy);
        const angle = Math.atan2(dy, dx);
        const inner = sector(z, angle, lvSlices.rEndo);
        const thickness = sector(z, angle, lvSlices.rEpi) - inner;
        if (thickness > 0) {
          const depth = (Math.hypot(dx, dy) - inner) / thickness;
          q.transmural = Math.min(1, Math.max(0, depth));
        }
        const levelFrac = Math.min(1, Math.max(0, z / Math.max(zTip, 1)));
        q.segment = lvSegmentCode(angle, levelFrac, RV_GROOVE_ANTERIOR_RAD, RV_GROOVE_INFERIOR_RAD);
        const motion = heart.regionalMeanFrac > 0 ? lvRegionalMotion(heart.segAmp, angle, levelFrac) : 1;
        q.scar = Math.min(1, Math.max(0, (0.5 - motion) / 0.4));
      }
      let dIfMm = dIf[v]!;
      const mn = meshNormal(i, j, kk);
      if (subVoxelSdf && dIfMm <= 2.1 * vox) {
        const mLen = Math.hypot(mn[0], mn[1], mn[2]);
        if (mLen > 1e-6) {
          // Sub-voxel tangent-plane distance removes the 0.5*vox discrete floor that collapsed
          // HIGH-tier and Write-Zoom specular highlights, fading smoothly across oblique layer-1 walls.
          const proj =
            ((fi - (i + 0.5)) * mn[0] + (fj - (j + 0.5)) * mn[1] + (fk - (kk + 0.5)) * mn[2]) / mLen;
          const fade = 1 - smoothstep(1.5 * vox, 2.1 * vox, dIfMm);
          dIfMm = Math.max(0, dIfMm + fade * (dIfMm <= vox ? -vox * proj : vox * proj));
        }
      }
      q.sdf = -dIfMm * k;
      toHeart(mn[0], mn[1], mn[2], q);
      return true;
    };
  };
  let gpuData: VolumeGpuData | null = null;
  const gpu = (): VolumeGpuData => {
    if (gpuData) return gpuData;
    const n = label.length;
    const fields = new Float32Array(4 * n);
    const clsLut = new Uint8Array(256);
    for (let l = 0; l < 256; l++) clsLut[l] = cls(l);
    const sliceStride = nx * ny;
    const nOff = NORMAL_OFFSETS.length;
    const offDelta = new Int32Array(nOff >> 2);
    for (let o = 0, oi = 0; o < nOff; o += 4, oi++) {
      offDelta[oi] = NORMAL_OFFSETS[o]! + nx * (NORMAL_OFFSETS[o + 1]! + ny * NORMAL_OFFSETS[o + 2]!);
    }
    const nx1 = nx - 1;
    const ny1 = ny - 1;
    const nz1 = nz - 1;
    const nxIn = nx - NORMAL_REACH;
    const nyIn = ny - NORMAL_REACH;
    const nzIn = nz - NORMAL_REACH;
    for (let kk = 0; kk < nz; kk++) {
      const kBase = kk * sliceStride;
      const kPrev = kk > 0 ? kBase - sliceStride : kBase;
      const kNext = kk < nz1 ? kBase + sliceStride : kBase;
      const kInner = kk >= NORMAL_REACH && kk < nzIn;
      for (let j = 0; j < ny; j++) {
        const jOff = j * nx;
        const jPrev = j > 0 ? jOff - nx : jOff;
        const jNext = j < ny1 ? jOff + nx : jOff;
        const kjInner = kInner && j >= NORMAL_REACH && j < nyIn;
        const rowBase = kBase + jOff;
        for (let i = 0; i < nx; i++) {
          const v = rowBase + i;
          const dIfV = dIf[v]!;
          let gx = 0;
          let gy = 0;
          let gz = 0;
          if (dIfV > vox) {
            gx = dIf[rowBase + (i < nx1 ? i + 1 : nx1)]! - dIf[rowBase + (i > 0 ? i - 1 : 0)]!;
            gy = dIf[kBase + jNext + i]! - dIf[kBase + jPrev + i]!;
            gz = dIf[kNext + jOff + i]! - dIf[kPrev + jOff + i]!;
          } else {
            const c = clsLut[label[v]!]!;
            if (kjInner && i >= NORMAL_REACH && i < nxIn) {
              for (let o = 0, oi = 0; o < nOff; o += 4, oi++) {
                if (clsLut[label[v + offDelta[oi]!]!] === c) continue;
                const wt = NORMAL_OFFSETS[o + 3]!;
                gx += wt * NORMAL_OFFSETS[o]!;
                gy += wt * NORMAL_OFFSETS[o + 1]!;
                gz += wt * NORMAL_OFFSETS[o + 2]!;
              }
            } else {
              for (let o = 0; o < nOff; o += 4) {
                const t = NORMAL_OFFSETS[o]!;
                const u = NORMAL_OFFSETS[o + 1]!;
                const w = NORMAL_OFFSETS[o + 2]!;
                const ii = i + t;
                const jj = j + u;
                const k2 = kk + w;
                const l =
                  label[
                    (ii < 0 ? 0 : ii >= nx ? nx1 : ii) +
                      nx * ((jj < 0 ? 0 : jj >= ny ? ny1 : jj) + ny * (k2 < 0 ? 0 : k2 >= nz ? nz1 : k2))
                  ]!;
                if (clsLut[l] === c) continue;
                const wt = NORMAL_OFFSETS[o + 3]!;
                gx += wt * t;
                gy += wt * u;
                gz += wt * w;
              }
            }
          }
          // octahedral code of the unit normal: (2, 2) sentinel for zero gradient (|ox|+|oy| > 1.5),
          // so GLSL decodes vec3(0.0) identically to CPU instead of a spurious +z unit normal.
          const l1 = Math.abs(gx) + Math.abs(gy) + Math.abs(gz);
          let ox = 2;
          let oy = 2;
          if (l1 > 0) {
            ox = gx / l1;
            oy = gy / l1;
            if (gz < 0) {
              const tx = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
              const ty = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
              ox = tx;
              oy = ty;
            }
          }
          const f4 = v << 2;
          fields[f4] = ctSeptalWeight[v] ? -ctSeptalWeight[v]! / 255 : dEpi[v]!;
          fields[f4 + 1] = dIfV;
          fields[f4 + 2] = ox;
          fields[f4 + 3] = oy;
        }
      }
    }
    const slices = new Float32Array(nSlices * GPU_SLICE_COLUMNS);
    for (let si = 0; si < nSlices; si++) {
      const o = si * GPU_SLICE_COLUMNS;
      slices[o] = lvSlices.cx[si]!;
      slices[o + 1] = lvSlices.cy[si]!;
      slices[o + 2] = rvC.cx[si]!;
      slices[o + 3] = rvC.cy[si]!;
      slices[o + 4] = rvR[si]!;
      for (let t = 0; t < SECTORS; t++) {
        slices[o + 5 + t] = lvSlices.rEndo[si * SECTORS + t]!;
        slices[o + 5 + SECTORS + t] = lvSlices.rEpi[si * SECTORS + t]!;
      }
    }
    gpuData = {
      dims,
      labels: label,
      fields,
      slices,
      nSlices,
      gridOrigin: h.origin,
      voxelMm: vox,
      mesh: M,
      frame: { origin: F.origin, ex: F.ex, ey: F.ey, ez: F.ez },
      k,
      lvLength: L,
      hand,
      raMidZ: atria[1]!.z / Math.max(1, atria[1]!.n),
      rvInlet,
      aorticHinge,
      aorticAxis,
      pulmonaryHinge,
      pulmonaryAxis,
      atria: atria.flatMap((a2) => [a2.cx, a2.cy, a2.r, a2.n ? 1 : 0]),
      apicalRamp: [zTip, L],
      regional: [regionalInvMean, rwmaLzCoupling],
      subVoxelSdf,
    };
    return gpuData;
  };
  let cruxPoint: [number, number, number] | null = null;
  const crux = (): [number, number, number] => {
    if (cruxPoint) return cruxPoint;
    // the interatrial septum (atrial wall near both atrial cavities) within CRUX_REACH_MM of the atrioventricular planes
    const reach = CRUX_REACH_MM / vox,
      septum = SEPTUM_REACH_MM / vox;
    const dAv = edtBounded(
      h.dims,
      (v) => label[v] === 7 || label[v] === 8 || label[v] === 37 || label[v] === 38,
      reach + 1,
    );
    const dLa = edtBounded(h.dims, (v) => label[v] === 33, septum + 1);
    const dRa = edtBounded(h.dims, (v) => label[v] === 34, septum + 1);
    let n = 0;
    const a: V3 = [0, 0, 0];
    for (let kk = 0; kk < nz; kk++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const v = at(i, j, kk);
          if (
            !ATRIAL_WALLS.has(label[v]!) ||
            dAv[v]! > reach ||
            dLa[v]! > septum ||
            dRa[v]! > septum
          )
            continue;
          const m: V3 = [
            h.origin[0] + (i + 0.5) * vox - M.o[0],
            h.origin[1] + (j + 0.5) * vox - M.o[1],
            h.origin[2] + (kk + 0.5) * vox - M.o[2],
          ];
          a[0] += dot(m, M.ex) * k;
          a[1] += dot(m, M.ey) * k;
          a[2] += dot(m, M.ez) * k;
          n++;
        }
    if (!n) throw new Error('volume heart: no interatrial septum near the atrioventricular planes');
    const c: V3 = [a[0] / n, a[1] / n, a[2] / n];
    if (remodelLv) {
      c[1] = Math.max(-CT4D_CRUX_MAX_ABS_Y_CM, Math.min(CT4D_CRUX_MAX_ABS_Y_CM, c[1]));
    }
    cruxPoint = [0, 1, 2].map(
      (q) => F.origin[q]! + c[0] * F.ex[q]! + c[1] * F.ey[q]! + c[2] * F.ez[q]!,
    ) as [number, number, number];
    return cruxPoint;
  };
  const aorticWarp = (pose: HeartPose): AorticWarp | null => {
    if (!aorticPlane) return null;
    const A = anchorsCached(heart);
    const sx = remodelLv ? pose.swingX : 0;
    return semilunarWarp(
      aorticPlane,
      [A.avCenter.x + sx, A.avCenter.y, A.avCenter.z + pose.zAnn * ROOT_EXCURSION],
      [A.avAxis.x, A.avAxis.y, A.avAxis.z],
      rootRadiusAt(pose.valves.root, 0, 0),
    );
  };
  /** Sample the native lumen in the ED frame, above the sinuses but still inside the complete segmentation. */
  const rootSection = (heightCm: number): { centre: V3; radiusCm: number } | null => {
    if (!aorticPlane) return null;
    const { centre, axis, radius } = aorticPlane;
    const scale = rootRadiusAt(endDiastole.valves.root, 0, 0) / radius;
    const plane = centre.map((c, i) => c + axis[i]! * heightCm / scale) as V3;
    const { u, v } = orthonormalBasis(v3(...axis));
    const step = k * h.voxelMm;
    const reach = Math.ceil(2 * radius / step);
    let count = 0, sumU = 0, sumV = 0;
    for (let i = -reach; i <= reach; i++) {
      for (let j = -reach; j <= reach; j++) {
        const x = i * step, y = j * step;
        if (labelAt(
          plane[0] + u.x * x + v.x * y,
          plane[1] + u.y * x + v.y * y,
          plane[2] + u.z * x + v.z * y,
        ) !== ROOT_BLOOD) continue;
        count++;
        sumU += x;
        sumV += y;
      }
    }
    if (!count) return null;
    return {
      centre: [
        plane[0] + (u.x * sumU + v.x * sumV) / count,
        plane[1] + (u.y * sumU + v.y * sumV) / count,
        plane[2] + (u.z * sumU + v.z * sumV) / count,
      ],
      radiusCm: step * Math.sqrt(count / Math.PI),
    };
  };
  // Both tangent samples and the inlet lie in the last complete portion of the native
  // lumen. The farther oblique end of the segmentation would bias the fit to one side.
  const inlet = rootSection(ROOT_STJ_T + 0.65);
  const upstream = rootSection(ROOT_STJ_T + 0.25);
  const downstream = rootSection(ROOT_STJ_T + 0.9);
  const continuations = new WeakMap<HeartPose, AorticExtension>();
  const aorticContinuation: VolumeHeart['aorticContinuation'] = pose => {
    if (!inlet || !upstream || !downstream) return pose.aorta;
    const cached = continuations.get(pose);
    if (cached) return cached;
    const displayed = displayedPoints(pose);
    const centre = displayed(inlet.centre);
    const proximal = displayed(upstream.centre);
    const distal = displayed(downstream.centre);
    if (!centre || !proximal || !distal) return pose.aorta;
    const extension = registerAorticExtension(
      pose.aorta, { p: v3(...centre), radiusCm: inlet.radiusCm }, normalize(v3(...sub(distal, proximal))),
    );
    continuations.set(pose, extension);
    return extension;
  };
  const aorticTipFrame: VolumeHeart['aorticTipFrame'] = (pose, tipHeightCm) => {
    const warp = aorticWarp(pose);
    if (!warp) return null;
    const { centre, axis, m } = warp;
    const scale = Math.hypot(m[0]!, m[1]!, m[2]!);
    if (!(scale > 0)) return null;
    const current = displayedPoints(pose);
    // The cusp classifier subtracts swingX after applying the CT-to-valve similarity;
    // when remodelLv is active, aorticWarp already adds swingX so the axis stays centered.
    const swingUndo = remodelLv ? 0 : pose.swingX;
    const at = (t: number) => current([0, 1, 2].map(i =>
      centre[i]! + axis[i]! * t / scale + m[i]! * swingUndo / (scale * scale),
    ) as V3);
    const tip = at(tipHeightCm), below = at(tipHeightCm - 0.35);
    if (!tip || !below) return null;
    const dir = unit([tip[0] - below[0], tip[1] - below[1], tip[2] - below[2]]);
    return { centre: { x: tip[0], y: tip[1], z: tip[2] }, axis: { x: dir[0], y: dir[1], z: dir[2] } };
  };
  const pulmonaryWarp = (pose: HeartPose): AorticWarp | null => {
    if (!pulmonaryPlane) return null;
    const A = anchorsCached(heart);
    const sx = remodelLv ? pose.swingX : 0;
    const pvR = pose.valves.pvHalf / (Math.sin(Math.PI / 3) * 0.95);
    return semilunarWarp(
      pulmonaryPlane,
      [A.rvotB.x + sx, A.rvotB.y, A.rvotB.z + pose.pvZ],
      [A.paDir.x, A.paDir.y, A.paDir.z],
      pvR,
    );
  };
  /** A CT valve plane taken onto an analytic valve centred at `ca`, on axis `na`, of annulus radius `ra`. */
  const semilunarWarp = (
    plane: { centre: V3; axis: V3; radius: number },
    ca: V3,
    na: V3,
    ra: number,
  ): AorticWarp => {
    const nr = plane.axis;
    // the shortest turn from the CT's axis onto the analytic one (Rodrigues), scaled to the analytic annulus
    const v: V3 = [
      nr[1] * na[2] - nr[2] * na[1],
      nr[2] * na[0] - nr[0] * na[2],
      nr[0] * na[1] - nr[1] * na[0],
    ];
    const c = dot(nr, na);
    const f = 1 / (1 + c);
    const sc = ra / plane.radius;
    const R = [
      1 - f * (v[1] * v[1] + v[2] * v[2]),
      -v[2] + f * v[0] * v[1],
      v[1] + f * v[0] * v[2],
      v[2] + f * v[0] * v[1],
      1 - f * (v[0] * v[0] + v[2] * v[2]),
      -v[0] + f * v[1] * v[2],
      -v[1] + f * v[0] * v[2],
      v[0] + f * v[1] * v[2],
      1 - f * (v[0] * v[0] + v[1] * v[1]),
    ];
    const m = R.map((x) => x * sc);
    const C = plane.centre;
    const o: V3 = [0, 1, 2].map(
      (r) => ca[r]! - (m[3 * r]! * C[0] + m[3 * r + 1]! * C[1] + m[3 * r + 2]! * C[2]),
    ) as V3;
    return { centre: C, axis: nr, m, o };
  };

  const mitralWarp = (pose: HeartPose): MitralWarp | null => {
    if (!mitralRing) return null;
    const mv = pose.valves.mitral;
    const sectors = new Float64Array(4 * MITRAL_SECTORS);
    let nativeZ = 0;
    let analyticZ = 0;
    for (let t = 0; t < MITRAL_SECTORS; t++) {
      const a = -Math.PI + ((t + 0.5) * 2 * Math.PI) / MITRAL_SECTORS;
      const dx = Math.cos(a),
        dy = Math.sin(a);
      // the D-shaped annulus: the circle of radius R cut by the straight curtain at D toward the aortic valve
      const c = dx * mv.ux + dy * mv.uy;
      const r = c > 0 && mv.D / c < mv.R ? mv.D / c : mv.R;
      const v = r * c,
        u = r * (dx * -mv.uy + dy * mv.ux);
      sectors[4 * t] = mitralRing.radius[t]!;
      sectors[4 * t + 1] = mitralRing.height[t]!;
      sectors[4 * t + 2] = r;
      sectors[4 * t + 3] = mv.cz + hingeHeight(mv.R, mv.D, mv.saddle, mv.lift, u, v);
      nativeZ += sectors[4 * t + 1]!;
      analyticZ += sectors[4 * t + 3]!;
    }
    const sx = remodelLv ? pose.swingX : 0;
    return {
      sectors,
      centre: [mitralRing.cx, mitralRing.cy, mv.cx + sx, mv.cy],
      centreHeights: [nativeZ / MITRAL_SECTORS, analyticZ / MITRAL_SECTORS],
    };
  };

  const tricuspidWarp = (pose: HeartPose): TricuspidWarp | null => {
    if (!tricuspidRing) return null;
    const tv = pose.valves.tv;
    const A = anchorsCached(heart);
    const sx = remodelLv ? pose.swingX : 0;
    return {
      ctCentre: tricuspidRing.centre,
      anCentre: [tv.cx + sx, tv.cy, A.tvCenter.z + pose.tvZ],
      scale: Math.max(0.72, Math.min(1.38, tv.R / tricuspidRing.radius)),
    };
  };

  const mitralImagingPoint = (pose: HeartPose, point: V3): V3 => {
    const warp = mitralWarp(pose);
    if (!warp) return point;
    const sx = remodelLv ? pose.swingX : 0;
    const back = backward(motionParams(pose, endDiastole), true),
      cur: V3 = [point[0], point[1], point[2]],
      local: V3 = [0, 0, 0],
      refH: V3 = [0, 0, 0],
      mapped: V3 = [0, 0, 0];
    const ref: ReferencePoint = { x: 0, y: 0, z: 0, twist: 0 };
    // The CT-to-leaflet radial scale varies around the native ring. Backtrack
    // when the trial step crosses the solution on the narrow posterior side.
    const residual = (p: V3): V3 => {
      toAnat(p[0] - sx, p[1], p[2], local);
      back(...local, ref);
      toHeartPoint(ref, refH);
      mitralWarpPoint(warp, ...refH, ...p, mapped);
      return [point[0] - mapped[0], point[1] - mapped[1], point[2] - mapped[2]];
    };
    let delta = residual(cur);
    let error = Math.hypot(...delta);
    let step = 0.6;
    for (let i = 0; i < 64 && error > 0.002; i++) {
      const trial: V3 = [cur[0] + step * delta[0], cur[1] + step * delta[1], cur[2] + step * delta[2]];
      const next = residual(trial);
      const nextError = Math.hypot(...next);
      if (nextError < error) {
        [cur[0], cur[1], cur[2]] = trial;
        delta = next;
        error = nextError;
        step = Math.min(0.6, 1.25 * step);
      } else {
        step *= 0.5;
        if (step < 0.001) break;
      }
    }
    return cur;
  };
  const chamberCentre = (a: typeof atria[number]): V3 => {
    const p: V3 = [0, 0, 0];
    toHeartPoint({ x: a.cx, y: a.cy, z: a.z / Math.max(1, a.n), twist: 0 }, p);
    return p;
  };
  const tricuspidCentre: V3 = [0, 0, 0];
  toHeartPoint({ x: rvInlet[0], y: rvInlet[1], z: rvInlet[2], twist: 0 }, tricuspidCentre);
  return {
    referenceHeart: heart,
    endDiastole,
    classifier,
    toReference,
    motionParams,
    gpu,
    lvSlices,
    labelAt,
    cmPerMm: k,
    leftAtrialCentre: chamberCentre(atria[0]!),
    rightAtrialCentre: chamberCentre(atria[1]!),
    swings: remodelLv,
    tricuspidCentre,
    ivcOffset,
    crux,
    aorticWarp,
    aorticTipFrame,
    aorticContinuation,
    pulmonaryWarp,
    mitralWarp,
    tricuspidWarp,
    mitralImagingPoint,
    lvotSection,
  };
}
