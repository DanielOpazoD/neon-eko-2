import type { HeartModel, HeartPose } from './heartModel';
import type { HeartClassifier } from './sceneClassifier';
import { classifyHeart } from './heartModel';
import { lvRegionalMotion } from './lvGeometry';
import { heartToTorso, torsoToHeart } from './heartFrame';
import {
  classifyThorax,
  descAortaScale,
  diaphragmY,
  DESC_AORTA_X,
  DESC_AORTA_Z,
  type ThoraxModel,
} from './thoraxModel';
import { makeSample, Structure, Tissue } from './tissue';
import { buildCoronaryMeshes } from './coronaryMesh';

/**
 * Surface meshes of the heart, extracted from the same implicit model the ultrasound beam cuts
 * (`classifyHeart`). The 3D navigator therefore cannot drift from the image: both read one anatomy.
 *
 * Extraction uses surface nets over an occupancy grid with volume-preserving Taubin smoothing,
 * geometric concavity + inter-group sulcus ambient occlusion, physiological separation of arteries,
 * veins, and atria, and epicardial coronary vessels snapped onto the active surface.
 */
export interface MeshGroup {
  id: string;
  label: string;
  color: number;
  opacity: number;
  positions: Float32Array;
  /** Per-vertex normals, area-weighted from the triangles: the only rule that survives a one-cell wall. */
  normals: Float32Array;
  indices: Uint32Array;
  /**
   * Per-vertex ambient occlusion factor (~0.55–1.05): darkens anatomical sulci, inter-chamber creases,
   * and great-vessel roots so surfaces read with sculptural 3D depth instead of flat uniform shading.
   */
  ao?: Float32Array;
  /**
   * Per-vertex inter-structure sulcus proximity (0..1) on myocardium: identifies the interventricular
   * and atrioventricular grooves for subtle subepicardial tissue tinting.
   */
  groove?: Float32Array;
  /**
   * LV myocardium only: the segment code (`lvSegments.ts`, decision 152) of the tissue each vertex bounds, from the
   * classifier at this phase's grid (0 on the papillary muscles). Each phase is classified anew, so the colour follows
   * the tissue without assuming that vertex indices match between phases.
   */
  segments?: Uint8Array;
}

export interface HeartMeshOptions {
  /** Classifier of the active volume at this phase. Defaults to the analytic heart. */
  heartClassifier?: HeartClassifier;
  /** Grid spacing in cm (0.26–0.30 is crisp and fast enough for a navigator). */
  stepCm?: number;
  /** Extraction bounds in the heart frame (cm). */
  bounds?: { min: [number, number, number]; max: [number, number, number] };
  smoothing?: number;
  /** Shared thorax supplies the descending segment, trimmed neatly to the cardiac silhouette. */
  thorax?: ThoraxModel;
  /** Set false on secondary cardiac phases to reuse the thoracic aorta mesh from phase 0. */
  includeAorta?: boolean;
  /** Set false to omit epicardial coronary vessels (defaults to true). */
  includeCoronaries?: boolean;
}

type GroupSpec = {
  id: string;
  label: string;
  color: number;
  opacity: number;
  has: (s: Structure, t: Tissue) => boolean;
  /**
   * For a wall thinner than the grid: the structures the mesh may grow into, `cells` deep, from the side facing them.
   * The extracted surface on that side moves inward by as much; the outer (epicardial) surface stays where it is.
   */
  thicken?: { into: (s: Structure) => boolean; cells: number };
  /** Laplacian passes for this group, over the default. */
  smoothing?: number;
};

const isLvWall = (s: Structure): boolean =>
  s === Structure.LvWallSeptal ||
  s === Structure.LvWallLateral ||
  s === Structure.LvWallAnterior ||
  s === Structure.LvWallInferior ||
  s === Structure.LvApex;

/** Groups the navigator can show or hide independently (solid, natural anatomical palette). */
export const MESH_GROUPS: GroupSpec[] = [
  {
    // LV + RV myocardium fused into ONE continuous biventricular surface using a Gaussian-blurred
    // exterior smooth-union density field + interpolated Surface Nets. Eliminates both the detached
    // RV "cape" seam and the steep anterior RV–LV step while keeping interior cavities hollow for
    // cut views and preserving exact AHA 17-segment tagging on LV wall vertices.
    id: 'lv-myocardium',
    label: 'Miocardio (VI + VD)',
    color: 0x8e242a,
    opacity: 1,
    has: (s) =>
      isLvWall(s) ||
      s === Structure.PapillaryMuscle ||
      s === Structure.RvWall ||
      s === Structure.ModeratorBand ||
      s === Structure.RvPapillary,
    smoothing: 2,
  },
  {
    id: 'lv-cavity',
    label: 'Cavidad VI',
    color: 0x7c1a24,
    opacity: 0.55,
    has: (s) => s === Structure.LvCavity || s === Structure.Lvot,
  },
  {
    id: 'rv-cavity',
    label: 'Cavidad VD',
    color: 0x2c4788,
    opacity: 0.52,
    has: (s) => s === Structure.RvCavity || s === Structure.Rvot,
  },
  {
    id: 'left-atrium',
    label: 'Aurícula izquierda',
    color: 0x7d2633,
    opacity: 1,
    has: (s) =>
      s === Structure.LaCavity || s === Structure.LaWall || s === Structure.LaAppendage,
  },
  {
    // The outer shell includes the appendage. In a clipped view the blood cap is drawn after
    // that shell, leaving the actual wall thickness, annulus and pulmonary ostia visible.
    id: 'la-cavity',
    label: 'Cavidad de la aurícula izquierda',
    color: 0x50151e,
    opacity: 0.55,
    has: (s, tissue) => s === Structure.LaCavity || (s === Structure.LaAppendage && tissue === Tissue.Blood),
  },
  {
    id: 'right-atrium',
    label: 'Aurícula derecha',
    color: 0x514166,
    opacity: 1,
    has: (s) =>
      s === Structure.RaCavity || s === Structure.RaWall || s === Structure.RaAppendage,
  },
  {
    id: 'ra-cavity',
    label: 'Cavidad de la aurícula derecha',
    color: 0x243859,
    opacity: 0.55,
    has: (s, tissue) => s === Structure.RaCavity || (s === Structure.RaAppendage && tissue === Tissue.Blood),
  },
  {
    id: 'valves',
    label: 'Válvulas',
    color: 0xe3d4a3,
    opacity: 1,
    has: (s, t) =>
      t === Tissue.Valve ||
      s === Structure.Chordae ||
      s === Structure.MitralAnnulus ||
      s === Structure.TricuspidAnnulus,
  },
  {
    id: 'aortic-root',
    label: 'Raíz aórtica',
    color: 0xb03036,
    opacity: 1,
    has: (s) => s === Structure.AorticRoot,
  },
  {
    id: 'pulmonary-artery',
    label: 'Arteria pulmonar',
    color: 0x455b85,
    opacity: 1,
    has: (s) => s === Structure.PulmonaryArtery,
  },
  {
    id: 'venae-cavae',
    label: 'Venas cavas',
    color: 0x36507a,
    opacity: 1,
    has: (s) => s === Structure.Svc || s === Structure.Ivc || s === Structure.CoronarySinus,
  },
  {
    id: 'pulmonary-veins',
    label: 'Venas pulmonares',
    color: 0xa03842,
    opacity: 1,
    has: (s) => s === Structure.PulmonaryVein,
  },
];

export const AORTA_GROUP: GroupSpec = {
  id: 'thoracic-aorta',
  label: 'Arco y aorta torácica',
  color: 0xb03036,
  opacity: 1,
  // the arch and its branches by name: `s >= AscendingAorta` took in every structure added after them (the right atrial
  // appendage, the esophagus, the mediastinum)
  has: (s) =>
    s === Structure.DescendingAorta ||
    (s >= Structure.AscendingAorta && s <= Structure.LeftSubclavian),
};

const DEFAULT_BOUNDS = {
  min: [-8, -7, -7] as [number, number, number],
  max: [7, 8, 12] as [number, number, number],
};

export function buildHeartMeshes(
  heart: HeartModel,
  pose: HeartPose,
  opts: HeartMeshOptions = {},
): MeshGroup[] {
  const ivcFloorY = heart.frame.origin.y - 4.8;
  const groups = extractMeshes(heart, pose, opts, MESH_GROUPS, ivcFloorY);
  const out: MeshGroup[] = [...groups];

  if (opts.includeAorta !== false) {
    // Explicit caller bounds remain authoritative (tests and offline crops).
    const min = { ...pose.aorta.tube.min },
      max = { ...pose.aorta.tube.max };
    const aortaFloorY = heart.frame.origin.y - 5.4;
    if (opts.thorax) {
      const z = DESC_AORTA_Z + opts.thorax.columnShiftCm;
      const bottom = Math.max(diaphragmY(opts.thorax, DESC_AORTA_X, z), aortaFloorY);
      for (const x of [DESC_AORTA_X - 1.5, DESC_AORTA_X + 1.5])
        for (const zz of [z - 1.5, z + 1.5])
          for (const y of [bottom, opts.thorax.descAortaTopY]) {
            const p = torsoToHeart(heart.frame, { x, y, z: zz });
            min.x = Math.min(min.x, p.x);
            min.y = Math.min(min.y, p.y);
            min.z = Math.min(min.z, p.z);
            max.x = Math.max(max.x, p.x);
            max.y = Math.max(max.y, p.y);
            max.z = Math.max(max.z, p.z);
          }
    }
    const aortaStep = Math.max(opts.stepCm ?? 0.35, 0.42);
    const pad = aortaStep * 2;
    const vascular = extractMeshes(
      heart,
      pose,
      {
        ...opts,
        stepCm: aortaStep,
        bounds: opts.bounds ?? {
          min: [min.x - pad, min.y - pad, min.z - pad],
          max: [max.x + pad, max.y + pad, max.z + pad],
        },
      },
      [AORTA_GROUP],
      aortaFloorY,
    );
    out.push(...vascular);
  }

  if (opts.includeCoronaries !== false) {
    const myoTargets = groups.filter((g) => g.id === 'lv-myocardium');
    out.push(...buildCoronaryMeshes(heart, pose, myoTargets));
  }
  return out;
}

function extractMeshes(
  heart: HeartModel,
  pose: HeartPose,
  opts: HeartMeshOptions,
  specs: GroupSpec[],
  inferiorTrimTorsoY?: number,
): MeshGroup[] {
  const step = opts.stepCm ?? 0.35;
  // A dilated right heart can cross the old x = −8 cm edge. Leave a layer of
  // exterior cells for the surface net, retaining the original sampling lattice.
  const b = opts.bounds ?? { ...DEFAULT_BOUNDS,
    min: [DEFAULT_BOUNDS.min[0] - Math.ceil(2.5 / step) * step, DEFAULT_BOUNDS.min[1], DEFAULT_BOUNDS.min[2]] as [number, number, number] };
  const nx = Math.ceil((b.max[0] - b.min[0]) / step) + 1;
  const ny = Math.ceil((b.max[1] - b.min[1]) / step) + 1;
  const nz = Math.ceil((b.max[2] - b.min[2]) / step) + 1;
  // one classification pass for every group: the structure id per grid point
  const ids = new Uint8Array(nx * ny * nz);
  const tissues = new Uint8Array(nx * ny * nz);
  const segs = new Uint8Array(nx * ny * nz);
  const s = makeSample();
  const bc = heart.boundCenter;
  const br2 = (heart.boundRadius + 0.6) * (heart.boundRadius + 0.6);
  const wantDescAorta = Boolean(opts.thorax) && specs.some((g) => g.id === 'thoracic-aorta');
  const descScale = opts.thorax ? descAortaScale(opts.thorax, pose.state.aorticPressure) : 1;

  // Dampen just the RV radial contraction on its exterior mesh. The actual TV
  // excursion also sets the RA floor, its sleeve, and both annular insertions.
  const classifyPose: HeartPose = pose.tvZ > 1e-4 ? { ...pose, rvRadialTvZ: pose.tvZ * 0.2 } : pose;

  for (let k = 0; k < nz; k++) {
    const z = b.min[2] + k * step;
    const dz = z - bc.z;
    const dz2 = dz * dz;
    for (let j = 0; j < ny; j++) {
      const y = b.min[1] + j * step;
      const dy = y - bc.y;
      const dyz2 = dy * dy + dz2;
      for (let i = 0; i < nx; i++) {
        const x = b.min[0] + i * step;
        const dx = x - bc.x;
        let hit = false;
        if (dx * dx + dyz2 <= br2) {
          hit = opts.heartClassifier ? opts.heartClassifier(x, y, z, s) : classifyHeart(heart, classifyPose, x, y, z, s);
        }
        if (hit && s.structure === Structure.Ivc && inferiorTrimTorsoY !== undefined) {
          const p = heartToTorso(heart.frame, { x, y, z });
          if (p.y < inferiorTrimTorsoY) hit = false;
        }
        if (!hit) {
          if (!wantDescAorta || !opts.thorax) continue;
          const p = heartToTorso(heart.frame, { x, y, z });
          if (inferiorTrimTorsoY !== undefined && p.y < inferiorTrimTorsoY) continue;
          if (
            !classifyThorax(opts.thorax, p.x, p.y, p.z, s, s.sdf, descScale) ||
            s.structure !== Structure.DescendingAorta
          )
            continue;
        }
        const o = (k * ny + j) * nx + i;
        ids[o] = s.structure;
        tissues[o] = s.tissue;
        segs[o] = s.segment;
      }
    }
  }
  return specs.map((g) =>
    surfaceNet(
      g,
      ids,
      tissues,
      nx,
      ny,
      nz,
      b.min,
      step,
      g.smoothing ?? opts.smoothing ?? 2,
      g.id === 'lv-myocardium' ? segs : null,
      heart,
      opts.heartClassifier ? undefined : pose,
    ),
  );
}

/** Whether a neighboring structure constitutes a meaningful anatomical sulcus against the ventricles. */
function isSulcusNeighbour(groupId: string, other: Structure): boolean {
  if (
    other === Structure.None ||
    other === Structure.Pericardium ||
    other === Structure.EpicardialFat ||
    other === Structure.PericardialFat
  )
    return false;
  if (groupId === 'lv-myocardium') {
    return (
      other === Structure.LaWall ||
      other === Structure.LaCavity ||
      other === Structure.LaAppendage ||
      other === Structure.RaWall ||
      other === Structure.RaCavity ||
      other === Structure.RaAppendage ||
      other === Structure.AorticRoot ||
      other === Structure.PulmonaryArtery
    );
  }
  return false;
}

const VENTRICLE_ISO = 0.36;

/**
 * Builds a C²-continuous exterior smooth-union density field for the fused biventricular myocardium:
 * 1. Thickens the thin RV free wall 2 cells inward into RV cavity/RVOT so the epicardium stays watertight.
 * 2. Runs 5 fast separable 1D Gaussian blur passes (`[0.25, 0.5, 0.25]` along X, Y, Z) while strictly
 *    clamping interior blood cavities (`LvCavity`, `Lvot`, `RvCavity`, `Rvot`) back to 0 so `navCut`
 *    retains sharp hollow chambers.
 *
 * The resulting smooth-union isosurface (`density >= 0.42`) blends the anterior RV wall seamlessly into
 * the LV wall and apex without blocky steps, ridges, or detached ledges.
 */
function buildUnifiedVentricleField(
  ids: Uint8Array,
  nx: number,
  ny: number,
  nz: number,
): Float32Array {
  const n = ids.length;
  const lvZone = new Uint8Array(n);
  const rvZone = new Uint8Array(n);
  const cavityLock = new Uint8Array(n);
  for (let o = 0; o < n; o++) {
    const s = ids[o] as Structure;
    if (isLvWall(s) || s === Structure.PapillaryMuscle) lvZone[o] = 1;
    else if (
      s === Structure.RvWall ||
      s === Structure.ModeratorBand ||
      s === Structure.RvPapillary
    )
      rvZone[o] = 1;
    else if (
      s === Structure.LvCavity ||
      s === Structure.Lvot ||
      s === Structure.RvCavity ||
      s === Structure.Rvot
    )
      cavityLock[o] = 1;
  }

  // 1. Watertight RV wall: grow RV 2 cells inward into its own cavity/RVOT only
  const grow = new Uint8Array(n);
  for (let pass = 0; pass < 2; pass++) {
    grow.fill(0);
    for (let k = 1; k < nz - 1; k++)
      for (let j = 1; j < ny - 1; j++)
        for (let i = 1; i < nx - 1; i++) {
          const o = (k * ny + j) * nx + i;
          if (rvZone[o]) continue;
          const s = ids[o] as Structure;
          if (s !== Structure.RvCavity && s !== Structure.Rvot) continue;
          if (
            rvZone[o - 1] ||
            rvZone[o + 1] ||
            rvZone[o - nx] ||
            rvZone[o + nx] ||
            rvZone[o - nx * ny] ||
            rvZone[o + nx * ny]
          )
            grow[o] = 1;
        }
    for (let o = 0; o < n; o++) {
      if (grow[o]) {
        rvZone[o] = 1;
        cavityLock[o] = 0;
      }
    }
  }

  const base = new Uint8Array(n);
  const field = new Float32Array(n);
  for (let o = 0; o < n; o++) {
    if (lvZone[o] || rvZone[o]) {
      base[o] = 1;
      field[o] = 1;
    }
  }

  // 2. Separable 3D Gaussian smooth-union (5 passes with core preservation on first 3 passes so thin
  //    diastolic apical walls never erode while exterior RV–LV steps melt into a smooth C² transition)
  const tmp = new Float32Array(n);
  const strideZ = nx * ny;
  for (let pass = 0; pass < 5; pass++) {
    // X pass
    tmp.set(field);
    for (let k = 0; k < nz; k++) {
      const kOff = k * strideZ;
      for (let j = 0; j < ny; j++) {
        const row = kOff + j * nx;
        for (let i = 1; i < nx - 1; i++) {
          const o = row + i;
          tmp[o] = 0.25 * field[o - 1]! + 0.5 * field[o]! + 0.25 * field[o + 1]!;
        }
      }
    }
    // Y pass
    field.set(tmp);
    for (let k = 0; k < nz; k++) {
      const kOff = k * strideZ;
      for (let j = 1; j < ny - 1; j++) {
        const row = kOff + j * nx;
        for (let i = 0; i < nx; i++) {
          const o = row + i;
          field[o] = 0.25 * tmp[o - nx]! + 0.5 * tmp[o]! + 0.25 * tmp[o + nx]!;
        }
      }
    }
    // Z pass
    tmp.set(field);
    for (let k = 1; k < nz - 1; k++) {
      const kOff = k * strideZ;
      for (let j = 0; j < ny; j++) {
        const row = kOff + j * nx;
        for (let i = 0; i < nx; i++) {
          const o = row + i;
          tmp[o] = 0.25 * field[o - strideZ]! + 0.5 * field[o]! + 0.25 * field[o + strideZ]!;
        }
      }
    }
    // Enforce hollow interior blood cavities; reinforce wall core on early passes to prevent thinning
    const keepCore = pass < 3;
    for (let o = 0; o < n; o++) {
      if (cavityLock[o]) field[o] = 0;
      else field[o] = keepCore && base[o] ? Math.max(tmp[o]!, 0.92) : tmp[o]!;
    }
  }

  return field;
}

/**
 * Applies balanced 3D physiological systolic epicardial deformation (distributed radial & anterior-inferior
 * contraction, apical inward shortening instead of outward thickening bulge, and authentic systolic
 * ventricular twist/torsion) scaled by the case's ejection fraction and regional wall motion.
 */
function applyPhysiologicalVentricularBeat(
  positions: Float32Array,
  heart: HeartModel,
  pose: HeartPose,
): void {
  const c = pose.state.contraction;
  if (c <= 1e-4) return;
  const edv = Math.max(20, heart.physiology.edvMl);
  const esv = Math.max(5, heart.physiology.esvMl);
  const caseEf = Math.max(0.12, Math.min(0.85, (edv - esv) / edv));
  const efScale = Math.max(0.25, Math.min(1.35, caseEf / 0.6));
  const rvScale = Math.max(0.25, Math.min(1.15, (heart.physiology.tapseCm || 2.0) / 2.2));
  const L = heart.lv.lengthCm;
  const zAnn = pose.zAnn;
  const effL = Math.max(4, L - zAnn);
  const hasRwma = heart.regionalMeanFrac > 0;
  const smoothstep = (e0: number, e1: number, v: number) => {
    const t = Math.max(0, Math.min(1, (v - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };

  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i]!;
    const y = positions[i + 1]!;
    const z = positions[i + 2]!;
    const zeta = Math.max(0, Math.min(1, (z - zAnn) / effL));
    const azRaw = Math.atan2(y, x);
    const azPos = azRaw < 0 ? azRaw + Math.PI * 2 : azRaw;
    // Smooth weight: 1 on the RV free-wall sector (1.5..3.8 rad), 0 on the LV walls
    const rvMask =
      smoothstep(1.3, 1.9, azPos) * (1 - smoothstep(3.4, 4.0, azPos)) * (1 - smoothstep(0.72, 0.95, zeta));
    const reg = hasRwma ? lvRegionalMotion(heart.segAmp, azRaw, zeta) : 1;
    const lvAmp = c * efScale * reg;
    const rvAmp = c * rvScale;
    const amp = lvAmp * (1 - rvMask) + rvAmp * rvMask;
    if (amp <= 1e-4) continue;

    const apicalW = zeta * zeta * (3 - 2 * zeta);
    // Ventricular centroid tapers smoothly from biventricular base toward the LV apex
    const cx = -1.1 * (1 - 0.88 * zeta);
    const cy = 0.15 * (1 - 0.88 * zeta);

    // 1. Balanced radial + anterior-inferior contraction; avoid double-squeezing the RV body
    const radialDamp = 1 - 0.65 * rvMask;
    const sx = 1 - 0.145 * amp * apicalW * radialDamp;
    const sy = 1 - (0.095 + 0.08 * apicalW) * amp * (1 - 0.5 * rvMask);
    const x1 = cx + (x - cx) * sx;
    const y1 = cy + (y - cy) * sy;

    // 2. Systolic apical inward longitudinal shortening (replaces the unphysiological outward apical bulge)
    const z1 = z - 0.85 * Math.pow(zeta, 1.35) * amp;

    // 3. Physiological systolic torsion: subtle clockwise base (-3°) to counter-clockwise apex (+11°) twist
    const twistRad = (((-3 + 14 * zeta) * Math.PI) / 180) * amp;
    const ct = Math.cos(twistRad);
    const st = Math.sin(twistRad);
    positions[i] = x1 * ct - y1 * st;
    positions[i + 1] = x1 * st + y1 * ct;
    positions[i + 2] = z1;
  }
}

function surfaceNet(
  g: GroupSpec,
  ids: Uint8Array,
  tissues: Uint8Array,
  nx: number,
  ny: number,
  nz: number,
  min: [number, number, number],
  step: number,
  smoothing: number,
  segs: Uint8Array | null = null,
  heart?: HeartModel,
  pose?: HeartPose,
): MeshGroup {
  const field = g.id === 'lv-myocardium' ? buildUnifiedVentricleField(ids, nx, ny, nz) : null;
  const inside = new Uint8Array(nx * ny * nz);
  if (field) {
    for (let o = 0; o < ids.length; o++) inside[o] = field[o]! >= VENTRICLE_ISO ? 1 : 0;
  } else {
    for (let o = 0; o < ids.length; o++)
      inside[o] = g.has(ids[o] as Structure, tissues[o] as Tissue) ? 1 : 0;
    if (g.thicken) {
      const grow = new Uint8Array(inside.length);
      for (let pass = 0; pass < g.thicken.cells; pass++) {
        grow.fill(0);
        for (let k = 1; k < nz - 1; k++)
          for (let j = 1; j < ny - 1; j++)
            for (let i = 1; i < nx - 1; i++) {
              const o = (k * ny + j) * nx + i;
              if (inside[o] || !g.thicken.into(ids[o] as Structure)) continue;
              if (
                inside[o - 1] ||
                inside[o + 1] ||
                inside[o - nx] ||
                inside[o + nx] ||
                inside[o - nx * ny] ||
                inside[o + nx * ny]
              )
                grow[o] = 1;
            }
        for (let o = 0; o < inside.length; o++) if (grow[o]) inside[o] = 1;
      }
    }
  }
  const at = (i: number, j: number, k: number): number => inside[(k * ny + j) * nx + i] ?? 0;
  const valAt = (i: number, j: number, k: number): number =>
    field ? (field[(k * ny + j) * nx + i] ?? 0) : at(i, j, k);
  const edgeFrac = (d0: number, d1: number): number => {
    if (!field) return 0.5;
    const denom = d1 - d0;
    if (Math.abs(denom) < 1e-6) return 0.5;
    return Math.max(0.05, Math.min(0.95, (VENTRICLE_ISO - d0) / denom));
  };
  const cellVertex = new Int32Array((nx - 1) * (ny - 1) * (nz - 1)).fill(-1);
  const pos: number[] = [];
  const vertexSeg: number[] = [];
  const trackGroove = g.id === 'lv-myocardium';
  const vertexGroove: number[] = [];
  const votes = new Uint8Array(21);
  const cellIndex = (i: number, j: number, k: number): number => (k * (ny - 1) + j) * (nx - 1) + i;
  for (let k = 0; k < nz - 1; k++)
    for (let j = 0; j < ny - 1; j++)
      for (let i = 0; i < nx - 1; i++) {
        let count = 0;
        for (let dk = 0; dk < 2; dk++)
          for (let dj = 0; dj < 2; dj++)
            for (let di = 0; di < 2; di++) if (at(i + di, j + dj, k + dk)) count++;
        if (count === 0 || count === 8) continue;
        let cx = 0,
          cy = 0,
          cz = 0,
          crossings = 0;
        for (let dk = 0; dk < 2; dk++)
          for (let dj = 0; dj < 2; dj++)
            for (let di = 0; di < 2; di++) {
              const here = at(i + di, j + dj, k + dk);
              const d0 = field ? valAt(i + di, j + dj, k + dk) : here;
              if (di === 0 && here !== at(i + 1, j + dj, k + dk)) {
                cx += edgeFrac(d0, valAt(i + 1, j + dj, k + dk));
                cy += dj;
                cz += dk;
                crossings++;
              }
              if (dj === 0 && here !== at(i + di, j + 1, k + dk)) {
                cx += di;
                cy += edgeFrac(d0, valAt(i + di, j + 1, k + dk));
                cz += dk;
                crossings++;
              }
              if (dk === 0 && here !== at(i + di, j + dj, k + 1)) {
                cx += di;
                cy += dj;
                cz += edgeFrac(d0, valAt(i + di, j + dj, k + 1));
                crossings++;
              }
            }
        if (!crossings) continue;
        if (segs) {
          votes.fill(0);
          for (let dk = 0; dk < 2; dk++)
            for (let dj = 0; dj < 2; dj++)
              for (let di = 0; di < 2; di++)
                if (at(i + di, j + dj, k + dk)) {
                  const c = segs[(k + dk) * ny * nx + (j + dj) * nx + i + di]!;
                  if (c > 0 && c < 21) votes[c]!++;
                }
          let best = 0;
          for (let c = 1; c < 21; c++) if (votes[c]! > votes[best]!) best = c;
          vertexSeg.push(best);
        }
        if (trackGroove) {
          let sulcus = 0;
          const k0 = Math.max(0, k - 1),
            k1 = Math.min(nz - 1, k + 2);
          const j0 = Math.max(0, j - 1),
            j1 = Math.min(ny - 1, j + 2);
          const i0 = Math.max(0, i - 1),
            i1 = Math.min(nx - 1, i + 2);
          outer: for (let kk = k0; kk <= k1; kk++)
            for (let jj = j0; jj <= j1; jj++)
              for (let ii = i0; ii <= i1; ii++) {
                const st = ids[(kk * ny + jj) * nx + ii] as Structure;
                if (isSulcusNeighbour(g.id, st)) {
                  sulcus = 1;
                  break outer;
                }
              }
          vertexGroove.push(sulcus);
        }
        cellVertex[cellIndex(i, j, k)] = pos.length / 3;
        pos.push(
          min[0] + (i + cx / crossings) * step,
          min[1] + (j + cy / crossings) * step,
          min[2] + (k + cz / crossings) * step,
        );
      }
  const idx: number[] = [];
  const vertexAt = (i: number, j: number, k: number): number => {
    if (i < 0 || j < 0 || k < 0 || i >= nx - 1 || j >= ny - 1 || k >= nz - 1) return -1;
    const v = cellVertex[cellIndex(i, j, k)];
    return v === undefined ? -1 : v;
  };
  const quad = (a: number, b2: number, c: number, d: number, flip: boolean): void => {
    if (a < 0 || b2 < 0 || c < 0 || d < 0) return;
    if (flip) idx.push(a, c, b2, a, d, c);
    else idx.push(a, b2, c, a, c, d);
  };
  for (let k = 1; k < nz - 1; k++)
    for (let j = 1; j < ny - 1; j++)
      for (let i = 1; i < nx - 1; i++) {
        const here = at(i, j, k);
        if (here !== at(i + 1, j, k))
          quad(
            vertexAt(i, j - 1, k - 1),
            vertexAt(i, j, k - 1),
            vertexAt(i, j, k),
            vertexAt(i, j - 1, k),
            here === 0,
          );
        if (here !== at(i, j + 1, k))
          quad(
            vertexAt(i - 1, j, k - 1),
            vertexAt(i, j, k - 1),
            vertexAt(i, j, k),
            vertexAt(i - 1, j, k),
            here !== 0,
          );
        if (here !== at(i, j, k + 1))
          quad(
            vertexAt(i - 1, j - 1, k),
            vertexAt(i, j - 1, k),
            vertexAt(i, j, k),
            vertexAt(i - 1, j, k),
            here === 0,
          );
      }
  const positions = new Float32Array(pos);
  smoothTaubin(positions, idx, smoothing);
  if (
    heart &&
    pose &&
    (g.id === 'lv-myocardium' || g.id === 'lv-cavity' || g.id === 'rv-cavity')
  ) {
    applyPhysiologicalVentricularBeat(positions, heart, pose);
  }
  const normals = vertexNormals(positions, idx);
  smoothNormals(normals, idx, 2);
  const groove = trackGroove ? smoothScalar(Float32Array.from(vertexGroove), idx, 3) : undefined;
  const ao = computeAmbientOcclusion(positions, normals, idx, step, groove);
  return {
    id: g.id,
    label: g.label,
    color: g.color,
    opacity: g.opacity,
    positions,
    normals,
    indices: new Uint32Array(idx),
    ao,
    ...(groove ? { groove } : {}),
    ...(segs ? { segments: Uint8Array.from(vertexSeg) } : {}),
  };
}

/**
 * Area-weighted normals from the triangles themselves.
 *
 * These used to come from the gradient of the occupancy field, which is well defined only where the
 * structure is several cells thick. Across a wall one or two cells wide the smoothed field rises and falls
 * again, so the central difference subtracts two samples on the *same* side of the wall and collapses.
 * Measured on the normal case at 0.28 cm, the median gradient magnitude was 0.71 on the LV wall (median 6
 * cells thick) but 0.50 on the RV wall (2 cells) and 0.12 on the valves (1 cell), with a quarter of the RV
 * vertices under 0.32 — those normals are ridge noise, and they shaded as a lattice of dark patches on
 * exactly the thin groups. Sampling the gradient at the vertex's true position rather than the nearest grid
 * point does not help; the ridge is real, not a rounding artefact.
 *
 * Geometric normals do not care how thick the wall is. They do inherit the winding of each quad, which is
 * why the field was used at first, but the winding has since been measured against the gradient wherever
 * the gradient is trustworthy: 100% agreement over 16 790 vertices, in all six groups that have any. The
 * handful of vertices whose triangles cancel exactly are folds of a one-cell sheet, where no normal is
 * meaningful anyway.
 */
function vertexNormals(positions: Float32Array, indices: number[]): Float32Array {
  const out = new Float32Array(positions.length);
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t]! * 3,
      b = indices[t + 1]! * 3,
      c = indices[t + 2]! * 3;
    const ux = positions[b]! - positions[a]!,
      uy = positions[b + 1]! - positions[a + 1]!,
      uz = positions[b + 2]! - positions[a + 2]!;
    const vx = positions[c]! - positions[a]!,
      vy = positions[c + 1]! - positions[a + 1]!,
      vz = positions[c + 2]! - positions[a + 2]!;
    // the cross product is twice the triangle area, so accumulating it unnormalised weights by area
    const nx = uy * vz - uz * vy,
      ny = uz * vx - ux * vz,
      nz = ux * vy - uy * vx;
    for (const o of [a, b, c]) {
      out[o] = out[o]! + nx;
      out[o + 1] = out[o + 1]! + ny;
      out[o + 2] = out[o + 2]! + nz;
    }
  }
  for (let v = 0; v < out.length; v += 3) {
    const len = Math.hypot(out[v]!, out[v + 1]!, out[v + 2]!);
    if (len < 1e-12) {
      out[v + 2] = 1; // a fold with no surface: any unit vector will do, and there are ~19 of them
      continue;
    }
    out[v] = out[v]! / len;
    out[v + 1] = out[v + 1]! / len;
    out[v + 2] = out[v + 2]! / len;
  }
  return out;
}

/**
 * Two passes of neighbourhood averaging over the normals.
 *
 * Surface nets gives one vertex per straddling cell, so where a wall is as thin as the cell that vertex
 * serves *both* of its surfaces: the triangles of the outer and the inner face meet there with opposing
 * normals, which cancel, and the result shades as a black facet. Measured on the normal case, the fraction
 * of vertices whose triangle normals cancel is 2.3% of the RV wall and 11.4% of the valves at 0.28 cm, and
 * a finer grid does not remove it — 1.2% at 0.22 cm, 0.9% at 0.15 cm for four times the extraction cost,
 * with the valves flat at 11-15% because a 0.18 cm leaflet is one cell thick at every step. The folds are
 * few and isolated, though, so each one is surrounded by vertices whose normals are sound; averaging over
 * the neighbourhood pulls it back to the local surface, which is what the eye expects on a thin shell.
 * The cost is slightly softer creases, which a navigator can afford.
 */
function smoothNormals(normals: Float32Array, indices: number[], passes: number): void {
  if (!passes || !indices.length) return;
  const n = normals.length / 3;
  const sum = new Float32Array(n * 3);
  for (let p = 0; p < passes; p++) {
    sum.set(normals);
    for (let t = 0; t < indices.length; t += 3)
      for (let e = 0; e < 3; e++) {
        const a = indices[t + e]!,
          b = indices[t + ((e + 1) % 3)]!;
        for (const [from, to] of [
          [a, b],
          [b, a],
        ] as const) {
          const fi = from * 3,
            ti = to * 3;
          sum[fi] = sum[fi]! + normals[ti]!;
          sum[fi + 1] = sum[fi + 1]! + normals[ti + 1]!;
          sum[fi + 2] = sum[fi + 2]! + normals[ti + 2]!;
        }
      }
    for (let v = 0; v < n; v++) {
      const len = Math.hypot(sum[v * 3]!, sum[v * 3 + 1]!, sum[v * 3 + 2]!);
      if (len < 1e-12) continue; // a whole neighbourhood that cancels: keep what it had
      for (let c = 0; c < 3; c++) normals[v * 3 + c] = sum[v * 3 + c]! / len;
    }
  }
}

/**
 * Volume-preserving Taubin smoothing (alternating shrink λ = 0.52 and inflate μ = -0.54 passes).
 * Removes voxel stair-stepping without ballooning/shrinking chambers or erasing anatomical sulci.
 */
function smoothTaubin(positions: Float32Array, indices: number[], passes: number): void {
  if (!passes || !indices.length) return;
  const n = positions.length / 3;
  const sum = new Float32Array(n * 3);
  const deg = new Uint16Array(n);
  const stepPass = (weight: number) => {
    sum.fill(0);
    deg.fill(0);
    for (let t = 0; t < indices.length; t += 3)
      for (let e = 0; e < 3; e++) {
        const a = indices[t + e]!,
          b = indices[t + ((e + 1) % 3)]!;
        for (const [from, to] of [
          [a, b],
          [b, a],
        ] as const) {
          const fi = from * 3,
            ti = to * 3;
          sum[fi] = (sum[fi] ?? 0) + (positions[ti] ?? 0);
          sum[fi + 1] = (sum[fi + 1] ?? 0) + (positions[ti + 1] ?? 0);
          sum[fi + 2] = (sum[fi + 2] ?? 0) + (positions[ti + 2] ?? 0);
          deg[from] = (deg[from] ?? 0) + 1;
        }
      }
    for (let v = 0; v < n; v++) {
      const d = deg[v]!;
      if (!d) continue;
      for (let c = 0; c < 3; c++) {
        const cur = positions[v * 3 + c]!;
        const avg = sum[v * 3 + c]! / d;
        positions[v * 3 + c] = cur + weight * (avg - cur);
      }
    }
  };
  for (let p = 0; p < passes; p++) {
    stepPass(0.52);
    stepPass(-0.535);
  }
}

/** Smooths a per-vertex scalar attribute over triangle adjacency. */
function smoothScalar(values: Float32Array, indices: number[], passes: number): Float32Array {
  if (!passes || !indices.length) return values;
  const n = values.length;
  const sum = new Float32Array(n);
  const deg = new Uint16Array(n);
  for (let p = 0; p < passes; p++) {
    sum.fill(0);
    deg.fill(0);
    for (let t = 0; t < indices.length; t += 3)
      for (let e = 0; e < 3; e++) {
        const a = indices[t + e]!,
          b = indices[t + ((e + 1) % 3)]!;
        sum[a] = sum[a]! + values[b]!;
        deg[a] = deg[a]! + 1;
        sum[b] = sum[b]! + values[a]!;
        deg[b] = deg[b]! + 1;
      }
    for (let v = 0; v < n; v++) {
      const d = deg[v]!;
      if (d) values[v] = values[v]! * 0.45 + (sum[v]! / d) * 0.55;
    }
  }
  return values;
}

/**
 * Per-vertex ambient occlusion from local surface concavity (Laplacian displacement projected onto the
 * outward normal) combined with inter-structure sulcus contact (`groove`). Darkens crevices, sulci, and
 * vessel roots while giving convex domes a crisp sculptural lift.
 */
function computeAmbientOcclusion(
  positions: Float32Array,
  normals: Float32Array,
  indices: number[],
  step: number,
  groove?: Float32Array,
): Float32Array {
  const n = positions.length / 3;
  const ao = new Float32Array(n).fill(1);
  if (!indices.length) return ao;
  const sum = new Float32Array(n * 3);
  const deg = new Uint16Array(n);
  for (let t = 0; t < indices.length; t += 3)
    for (let e = 0; e < 3; e++) {
      const a = indices[t + e]!,
        b = indices[t + ((e + 1) % 3)]!;
      for (const [from, to] of [
        [a, b],
        [b, a],
      ] as const) {
        const fi = from * 3,
          ti = to * 3;
        sum[fi] = sum[fi]! + positions[ti]!;
        sum[fi + 1] = sum[fi + 1]! + positions[ti + 1]!;
        sum[fi + 2] = sum[fi + 2]! + positions[ti + 2]!;
        deg[from] = deg[from]! + 1;
      }
    }
  const invStep = 1 / Math.max(0.1, step);
  const concavity = new Float32Array(n);
  for (let v = 0; v < n; v++) {
    const d = deg[v]!;
    if (!d) continue;
    const o = v * 3;
    const lx = sum[o]! / d - positions[o]!;
    const ly = sum[o + 1]! / d - positions[o + 1]!;
    const lz = sum[o + 2]! / d - positions[o + 2]!;
    // Positive projection onto outward normal = concave valley/sulcus
    concavity[v] = (lx * normals[o]! + ly * normals[o + 1]! + lz * normals[o + 2]!) * invStep;
  }
  smoothScalar(concavity, indices, 2);
  for (let v = 0; v < n; v++) {
    const c = concavity[v]!;
    let factor = c > 0 ? 1.01 - c * 0.32 : 1.01 + Math.min(0.09, -c * 0.12);
    if (groove) factor *= 1 - 0.18 * groove[v]!;
    ao[v] = Math.max(0.68, Math.min(1.05, factor));
  }
  return ao;
}
