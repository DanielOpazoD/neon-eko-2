import { scale } from '@/core/vec3';
import { Structure } from '../anatomy/tissue';
import { sampleTable } from '../cardiac-cycle/cycleState';
import type { CineFrame } from '../core/cineBuffer';
import type { ColorSettings } from '../doppler/color/colorDoppler';
import { aorticRegurgitantFrame } from '../doppler/flow-primitives/regurgitantJets';
import type { SectorMapping } from '../renderer/scanConvert';
import { visibleJetNeck, type MitralNeck } from './mitralVenaContracta';

// PLAX labels the blood just below the closed cusps aortic root; the jet runs on into the LVOT and the LV
const AORTIC_NECK_BLOOD = [Structure.AorticRoot, Structure.Lvot, Structure.LvCavity];

/**
 * The AR neck 2 mm below the cusp tips, graded like the mitral one, on a colour frame taken while the valve leaks: the
 * forward systolic flow fills the same spot of the root.
 */
export function visibleAorticNeck(f: CineFrame, sector: SectorMapping, color: ColorSettings): MitralNeck | null {
  if (!(f.flow.arEroCm2 > 0) || !(sampleTable(f.tables.arFlowMlps, f.phase) > 1)) return null;
  const jet = aorticRegurgitantFrame(f.flow, f.scene.heartPose);
  return jet && visibleJetNeck(f, sector, color, jet.centre, scale(jet.axis, -1), f.flow.arEroCm2, AORTIC_NECK_BLOOD);
}
