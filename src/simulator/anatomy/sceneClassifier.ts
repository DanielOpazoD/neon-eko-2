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
import { PERICARDIUM_CM } from '@/simulator/anatomy/classify/pericardium';
import { Structure, Tissue, type TissueSample } from '@/simulator/anatomy/tissue';
import type { HeartModel, HeartPose } from './heartModel';
import type { ThoraxModel } from './thoraxModel';

/**
 * Classifies a heart-frame point (cm) into `q` and returns whether it lies in the heart. On a miss it leaves in `q.sdf` the
 * distance to the outside of the pericardial sac, which the thorax needs to wrap the lungs around the heart, as
 * `classifyHeart` does.
 */
export type HeartClassifier = (hx: number, hy: number, hz: number, q: TissueSample) => boolean;

/** Same precedence for imaging and Doppler propagation: anterior lung, heart, surrounding thorax. */
export function sceneClassifier(scene: {
  heart: HeartModel;
  heartPose: HeartPose;
  thorax: ThoraxModel;
  heartClassifier?: HeartClassifier;
}) {
  const { heart, heartPose, thorax, heartClassifier } = scene;
  const hf = heart.frame;
  const daScale = descAortaScale(thorax, heartPose.state.aorticPressure);
  return (px: number, py: number, pz: number, q: TissueSample): number => {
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
    let inHeart = heartClassifier
      ? heartClassifier(hx, hy, hz, q)
      : classifyHeart(heart, heartPose, hx, hy, hz, q);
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
    return classifyThorax(thorax, px, py, pz, q, q.sdf, daScale, recess) ? 1 : 0;
  };
}
