import { classifyHeart } from '@/simulator/anatomy/heartModel';
import {
  classifyThorax,
  descAortaScale,
  EFFUSION_CHEST_WALL_SHARE,
  isAnteriorLung,
  leftPosteriorPleuralRecess,
  skinNormal,
  skinZ,
} from '@/simulator/anatomy/thoraxModel';
import { anchorsCached } from './anchors';
import {
  enterSkipSurfaceNormals,
  exitSkipSurfaceNormals,
  setSurfaceNormal,
  Surface,
} from './classify/surfaceGradient';
import { torsoToHeart } from './heartFrame';
import { PERICARDIUM_CM, sacSurface } from '@/simulator/anatomy/classify/pericardium';
import { Structure, Tissue, type TissueSample } from '@/simulator/anatomy/tissue';
import type { HeartModel, HeartPose } from './heartModel';
import type { ThoraxModel } from './thoraxModel';

/** Same precedence for imaging and Doppler propagation: anterior lung, heart, surrounding thorax. */
export function sceneClassifier(
  scene: {
    heart: HeartModel;
    heartPose: HeartPose;
    thorax: ThoraxModel;
    testHeartClassifier?: (hx: number, hy: number, hz: number, out: TissueSample) => boolean;
  },
  options?: { skipNormals?: boolean },
) {
  const { heart, heartPose, thorax, testHeartClassifier } = scene;
  const skipNormals = Boolean(options?.skipNormals);
  const hf = heart.frame;
  const daScale = descAortaScale(thorax, heartPose.state.aorticPressure);
  // Called only when the diaphragm follows the cardiac sac instead of the
  // liver dome. Keep the gradient magnitude until the contact fade is applied.
  const contactGradient = testHeartClassifier || skipNormals ? undefined : (out: TissueSample) => {
    const p = torsoToHeart(hf, { x: out.mx, y: out.my, z: out.mz });
    const length = setSurfaceNormal({
      m: heart, A: anchorsCached(heart), hp: heartPose, aaOuter: 99,
      x: p.x - heartPose.swingX, y: p.y, z: p.z, out,
    }, sacSurface, heartPose.effusion > 0 ? Surface.Parietal : Surface.Epicardium);
    const { nx, ny, nz } = out;
    out.nx = length * (hf.ex.x * nx + hf.ey.x * ny + hf.ez.x * nz);
    out.ny = length * (hf.ex.y * nx + hf.ey.y * ny + hf.ez.y * nz);
    out.nz = length * (hf.ex.z * nx + hf.ey.z * ny + hf.ez.z * nz);
  };
  return (px: number, py: number, pz: number, q: TissueSample): number => {
    q.mineralFraction = 0;
    if (q.myo) q.myo.u = -1;
    if (isAnteriorLung(thorax, px, py, pz)) {
      q.tissue = Tissue.Lung;
      q.structure = Structure.Lung;
      q.sdf = -1;
      q.nx = 0;
      q.ny = 0;
      q.nz = 1;
      q.mx = px;
      q.my = py;
      q.mz = pz;
      q.extraReflect = 0;
      q.segment = 0;
      return 1;
    }
    const hx =
      (px - hf.origin.x) * hf.ex.x + (py - hf.origin.y) * hf.ex.y + (pz - hf.origin.z) * hf.ex.z;
    const hy =
      (px - hf.origin.x) * hf.ey.x + (py - hf.origin.y) * hf.ey.y + (pz - hf.origin.z) * hf.ey.z;
    const hz =
      (px - hf.origin.x) * hf.ez.x + (py - hf.origin.y) * hf.ez.y + (pz - hf.origin.z) * hf.ez.z;
    let inHeart: boolean;
    if (testHeartClassifier) {
      inHeart = testHeartClassifier(hx, hy, hz, q);
    } else if (skipNormals) {
      const prevSkip = enterSkipSurfaceNormals();
      try {
        inHeart = classifyHeart(heart, heartPose, hx, hy, hz, q);
      } finally {
        exitSkipSurfaceNormals(prevSkip);
      }
    } else {
      inHeart = classifyHeart(heart, heartPose, hx, hy, hz, q);
    }
    if (
      inHeart &&
      heartPose.effusion > 0 &&
      (q.structure === Structure.PericardialEffusion || q.structure === Structure.Pericardium)
    ) {
      const wallCap = thorax.chestWall * EFFUSION_CHEST_WALL_SHARE;
      const sn = skinNormal(thorax, px, py);
      const dSkin = (skinZ(thorax, px, py) - pz) * sn.z;
      if (dSkin < wallCap) {
        q.sdf = wallCap - dSkin;
        inHeart = false;
      } else if (q.structure === Structure.PericardialEffusion && dSkin < wallCap + PERICARDIUM_CM) {
        const t = dSkin - wallCap;
        q.tissue = Tissue.Pericardium;
        q.structure = Structure.Pericardium;
        q.sdf = -Math.min(t, PERICARDIUM_CM - t);
        q.nx = sn.x * hf.ex.x + sn.y * hf.ex.y + sn.z * hf.ex.z;
        q.ny = sn.x * hf.ey.x + sn.y * hf.ey.y + sn.z * hf.ey.z;
        q.nz = sn.x * hf.ez.x + sn.y * hf.ez.y + sn.z * hf.ez.z;
        q.mx = hx;
        q.my = hy;
        q.mz = hz;
      }
    }
    if (inHeart) return 2;
    const recess = leftPosteriorPleuralRecess(hx, hy, hz, heart.lv.lengthCm);
    return classifyThorax(thorax, px, py, pz, q, q.sdf, daScale, recess, contactGradient) ? 1 : 0;
  };
}
