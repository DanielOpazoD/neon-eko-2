import { lv16FromCode } from './lvSegments';
import { Structure, Tissue } from './tissue';

/**
 * One colour per structure of the model, shared by the live cut map of the navigator (`CutMapView`) and the
 * offline slice maps (`tools/offline/render/slice-map.ts`), so a structure looks the same wherever the model
 * is drawn without acoustics. Left-heart blood is dark red, right-heart blood dark blue; the myocardium keeps
 * the same split (LV walls warm, RV wall cool); valves are yellow (mitral), green (tricuspid), magenta (aortic)
 * and cyan (pulmonary); bone is near white and lung olive.
 */
export type Rgb = readonly [number, number, number];

export const STRUCTURE_RGB: Partial<Record<Structure, Rgb>> = {
  [Structure.LvCavity]: [58, 22, 28],
  [Structure.LvWallSeptal]: [200, 80, 80],
  [Structure.LvWallLateral]: [230, 120, 120],
  [Structure.LvWallAnterior]: [210, 100, 100],
  [Structure.LvWallInferior]: [190, 90, 90],
  [Structure.LvApex]: [250, 150, 150],
  [Structure.PapillaryMuscle]: [255, 200, 120],
  [Structure.RvCavity]: [24, 34, 74],
  [Structure.RvWall]: [90, 110, 220],
  [Structure.Rvot]: [36, 40, 92],
  [Structure.LaCavity]: [78, 30, 40],
  [Structure.RaCavity]: [32, 44, 92],
  [Structure.MitralAnterior]: [255, 255, 120],
  [Structure.MitralPosterior]: [255, 230, 80],
  [Structure.TricuspidValve]: [160, 255, 160],
  [Structure.AorticValve]: [255, 140, 255],
  [Structure.AorticRoot]: [150, 48, 48],
  [Structure.Lvot]: [70, 30, 36],
  [Structure.PulmonaryValve]: [120, 255, 255],
  [Structure.InteratrialSeptum]: [200, 200, 120],
  [Structure.MitralAnnulus]: [255, 255, 255],
  [Structure.TricuspidAnnulus]: [220, 255, 220],
  [Structure.Chordae]: [255, 255, 200],
  [Structure.Pericardium]: [130, 130, 130],
  [Structure.PericardialEffusion]: [40, 90, 130],
  [Structure.ModeratorBand]: [255, 170, 60],
  [Structure.LaAppendage]: [110, 44, 70],
  [Structure.RaAppendage]: [40, 46, 110],
  [Structure.AortomitralCurtain]: [235, 225, 200],
  [Structure.Esophagus]: [170, 110, 90],
  [Structure.PosteriorMediastinum]: [215, 195, 125],
  [Structure.SuperiorMediastinum]: [200, 185, 150],
  [Structure.PericardialFat]: [240, 215, 110],
  [Structure.PulmonaryVein]: [96, 34, 42],
  [Structure.CoronarySinus]: [60, 30, 80],
  [Structure.PulmonaryArtery]: [50, 56, 130],
  [Structure.RvPapillary]: [255, 170, 100],
  [Structure.Svc]: [38, 50, 100],
  [Structure.Ivc]: [40, 66, 110],
  [Structure.HepaticVein]: [60, 80, 120],
  [Structure.Diaphragm]: [236, 226, 196],
  [Structure.EpicardialFat]: [205, 175, 95],
  [Structure.Stomach]: [150, 160, 175],
  [Structure.AscendingAorta]: [210, 100, 90],
  [Structure.AorticArch]: [210, 100, 90],
  [Structure.BrachiocephalicArtery]: [210, 100, 90],
  [Structure.LeftCommonCarotid]: [210, 100, 90],
  [Structure.LeftSubclavian]: [210, 100, 90],
  [Structure.LaWall]: [200, 90, 140],
  [Structure.RaWall]: [120, 90, 160],
  [Structure.DescendingAorta]: [150, 48, 48],
  [Structure.ChestWall]: [150, 118, 92],
  [Structure.Rib]: [235, 235, 240],
  [Structure.Sternum]: [220, 220, 230],
  [Structure.Lung]: [72, 76, 52],
  [Structure.Liver]: [118, 72, 52],
  [Structure.Spine]: [240, 240, 240],
};

/** Colour of a thorax sample that carries no structure id (offline maps classify tissue too). */
export const TISSUE_RGB: Partial<Record<Tissue, Rgb>> = {
  [Tissue.Bone]: [240, 240, 240],
  [Tissue.Cartilage]: [200, 200, 220],
  [Tissue.Lung]: [72, 76, 52],
  [Tissue.Liver]: [118, 72, 52],
  [Tissue.Muscle]: [150, 70, 70],
  [Tissue.Fat]: [220, 200, 120],
  [Tissue.Skin]: [230, 190, 160],
  [Tissue.Spine]: [255, 255, 255],
  [Tissue.VesselWall]: [170, 60, 60],
  [Tissue.Blood]: [20, 20, 20],
  [Tissue.Fluid]: [30, 60, 90],
};

/**
 * The console's short names of the structures (Spanish, as the HUD): one table for the anatomy pills on the image and the
 * names on the cut map, so a structure carries the same name on both («Ao asc», never «aorta ascendente» beside it). The
 * hover line keeps the full name (`STRUCTURE_LABELS`). Context outside the heart (ribs, lung, mediastinal fat) has none.
 */
export const IMAGE_ANATOMY_LABELS: Partial<Record<Structure, string>> = {
  [Structure.LvCavity]: 'VI',
  [Structure.LvWallSeptal]: 'Septo',
  [Structure.LvWallLateral]: 'P. lat',
  [Structure.LvWallAnterior]: 'P. ant',
  [Structure.LvWallInferior]: 'P. inf',
  [Structure.LvApex]: 'Ápex',
  [Structure.RvCavity]: 'VD',
  [Structure.RvWall]: 'Pared VD',
  [Structure.LaCavity]: 'AI',
  [Structure.RaCavity]: 'AD',
  [Structure.MitralAnterior]: 'VM ant',
  [Structure.MitralPosterior]: 'VM post',
  [Structure.AorticValve]: 'VAo',
  [Structure.TricuspidValve]: 'VT',
  [Structure.PulmonaryValve]: 'VP',
  [Structure.AorticRoot]: 'Ao',
  [Structure.Lvot]: 'TSVI',
  [Structure.Rvot]: 'TSVD',
  [Structure.PapillaryMuscle]: 'MP',
  [Structure.InteratrialSeptum]: 'TIA',
  [Structure.Pericardium]: 'Pericardio',
  [Structure.PericardialEffusion]: 'Derrame',
  [Structure.DescendingAorta]: 'Ao desc',
  [Structure.AscendingAorta]: 'Ao asc',
  [Structure.AorticArch]: 'Arco Ao',
  [Structure.Ivc]: 'VCI',
  [Structure.Svc]: 'VCS',
  [Structure.PulmonaryArtery]: 'AP',
  [Structure.PulmonaryVein]: 'V. pulm',
  [Structure.CoronarySinus]: 'SC',
  [Structure.HepaticVein]: 'V. hep',
  [Structure.Liver]: 'Hígado',
  [Structure.Diaphragm]: 'Diafragma',
  [Structure.ModeratorBand]: 'Banda mod.',
  [Structure.LaAppendage]: 'Orejuela',
};

/**
 * Display-only id of the inferolateral wall for the image pills. The structure map folds the inferolateral wall into
 * `LvWallInferior` (one label per wall quadrant), so in PLAX and A3C the wall facing the septum — AHA 5 and 11, which
 * ASE 2015 calls inferolateral — read «P. inf». The frame's segment channel names it: 33 % of the LV-wall pill-frames
 * in PLAX and A3C and 12 % in PSAX-PM named the wrong wall, 0 % with this id (10 cases, one beat). 255 is the cut map's
 * air shadow; the structure ids end below 60.
 */
export const IMAGE_INFEROLATERAL_ID: number = 250;

/** The pill name of an id of `imageAnatomyIds` (the structure's short name, or «P. inferolat»). */
export const imageAnatomyLabel = (id: number): string | undefined =>
  id === IMAGE_INFEROLATERAL_ID ? 'P. inferolat' : IMAGE_ANATOMY_LABELS[id as Structure];

/**
 * The structure ids of a frame for the image pills: `LvWallInferior` samples on an inferolateral segment (5, 11) take
 * `IMAGE_INFEROLATERAL_ID`. Without a segment channel (empty, or all zero as on the imported Rodero heart) the
 * structure map is returned as it is. Reuses `out` when it has the size.
 */
export function imageAnatomyIds(
  structure: Uint8Array,
  segment: Uint8Array,
  out?: Uint8Array,
): Uint8Array {
  if (segment.length !== structure.length) return structure;
  const ids = out && out.length === structure.length ? out : new Uint8Array(structure.length);
  for (let k = 0; k < structure.length; k++) {
    const s = structure[k]!;
    const seg = s === Structure.LvWallInferior ? lv16FromCode(segment[k]!) : 0;
    ids[k] = seg === 5 || seg === 11 ? IMAGE_INFEROLATERAL_ID : s;
  }
  return ids;
}
