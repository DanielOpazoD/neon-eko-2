import { makeMyoFrame, type MyoFrame } from './myoFrame';

/**
 * Tissue classes with approximate acoustic properties (spec 7.3). Values are educational
 * approximations, not measured constants: reflectivity is a relative diffuse backscatter level,
 * `specular` how strongly an interface reflects when perpendicular to the beam, `attenuation`
 * in dB/cm/MHz-ish relative scale, speckle grain frequency in cycles/cm.
 */
export const enum Tissue {
  None = 0,
  Blood = 1,
  Myocardium = 2,
  Valve = 3,
  Pericardium = 4,
  Fat = 5,
  Muscle = 6,
  Bone = 7,
  Cartilage = 8,
  Lung = 9,
  Fluid = 10,
  VesselWall = 11,
  Calcium = 12,
  Skin = 13,
  Liver = 14,
  Spine = 15,
  Fibrous = 16,
  Chordae = 17,
}

export interface TissueProps {
  reflect: number;
  specular: number;
  attenuation: number;
  /** Lattice frequency (cycles/cm) of the coherent grains of myocardium, muscle and liver (decision 145); the PSF sets the speckle cell. */
  grain: number;
  name: string;
}

export const TISSUE_PROPS: Record<number, TissueProps> = {
  [Tissue.None]: { reflect: 0.0, specular: 0, attenuation: 0.5, grain: 2, name: 'none' },
  [Tissue.Blood]: { reflect: 0.0082, specular: 0, attenuation: 0.18, grain: 7, name: 'blood' },
  [Tissue.Myocardium]: {
    reflect: 0.21,
    // Closer to physical blood–myocardium impedance contrast (echoOverLung ≈ 0.022), eliminating
    // artificial double-rail wireframe highlights on curved walls while retaining natural endocardial definition.
    specular: 0.05,
    attenuation: 0.9,
    grain: 6.5,
    name: 'myocardium',
  },
  [Tissue.Valve]: { reflect: 0.5, specular: 0.75, attenuation: 0.8, grain: 5, name: 'valve' },
  // The interface echo of the sac is that of collagen against fat, which lies on both sides of it in the model (the
  // epicardial fat inside, the pericardial fat pad between it and the lung outside, PERICARDIAL_FAT_CM): the
  // pressure reflection coefficient with fat over the one with lung, the interface the specular scale of 1.0 stands
  // for (TISSUE_IMPEDANCE_MRAYL; decision 333). At 1.0 it read as a lung interface: across the beam behind the left
  // atrium, a white line whose spread lifted the atrial wall and the fat behind it 0.2–0.4 myocardial medians.
  [Tissue.Pericardium]: {
    reflect: 0.85,
    specular: 0.26,
    attenuation: 0.9,
    grain: 3,
    name: 'pericardium',
  },
  [Tissue.Fat]: { reflect: 0.12, specular: 0.1, attenuation: 0.6, grain: 2.5, name: 'fat' },
  // 0.2 until decision 156: under the apical probe the chest-wall muscle read grey 145 at 1–2 cm against 119 for the
  // myocardium below it, and the 0–2 cm band of the sector 148 against 105 [84–124] in CAMUS Good. At 0.05 — the
  // myocardium's own backscatter spans 0.21 × MYO_ANISO_FLOOR (0.03) to 0.21 with the fibre angle — the band reads 112.
  // What keeps the muscle's mean grey above the myocardium's (101 against 94, medium tier at end-systole) is the skin
  // and fascia echoes the PSF spreads into it and the near-field clutter, not its backscatter. The subcutaneous fat
  // stays: it is also the epicardial fat of the heart.
  [Tissue.Muscle]: { reflect: 0.05, specular: 0.2, attenuation: 1.0, grain: 3, name: 'muscle' },
  [Tissue.Bone]: { reflect: 1.0, specular: 1.0, attenuation: 20, grain: 3, name: 'bone' },
  [Tissue.Cartilage]: {
    reflect: 0.45,
    specular: 0.5,
    attenuation: 3.5,
    grain: 3,
    name: 'cartilage',
  },
  [Tissue.Lung]: { reflect: 1.0, specular: 1.0, attenuation: 40, grain: 3, name: 'lung' },
  // serous fluid is cell-free: plasma and saline give no backscatter above noise, so 30 dB under blood (decision 263)
  [Tissue.Fluid]: { reflect: 0.0004, specular: 0, attenuation: 0.05, grain: 4, name: 'fluid' },
  [Tissue.VesselWall]: {
    reflect: 0.55,
    specular: 0.6,
    attenuation: 0.9,
    grain: 3,
    name: 'vessel wall',
  },
  [Tissue.Calcium]: { reflect: 1.0, specular: 1.0, attenuation: 25, grain: 3, name: 'calcium' },
  [Tissue.Skin]: { reflect: 0.5, specular: 0.4, attenuation: 1.2, grain: 4, name: 'skin' },
  // normal liver is homogeneous and finely grained (lobules 1-2 mm): at 3 cycles/cm its bright grains ran 2.1 mm and
  // covered 4.6 % of a subcostal-4c (myocardium 0.9 mm, 2.1 %), a coarse texture that read as diffuse disease
  [Tissue.Liver]: { reflect: 0.35, specular: 0.1, attenuation: 0.7, grain: 6.5, name: 'liver' },
  [Tissue.Spine]: { reflect: 1.0, specular: 1.0, attenuation: 20, grain: 3, name: 'spine' },
  [Tissue.Fibrous]: {
    reflect: 0.65,
    specular: 0.72,
    attenuation: 1.0,
    grain: 4,
    name: 'fibrous annulus',
  },
  [Tissue.Chordae]: { reflect: 0.48, specular: 0.72, attenuation: 0.8, grain: 5, name: 'chordae' },
};

/**
 * Characteristic acoustic impedance of each tissue (MRayl), from which an interface echo between two tissues follows
 * (decision 333: the pericardium's). Published values (Duck, Physical Properties of Tissue, 1990, as tabulated in
 * radiology physics references): air 0.0004, lung 0.18, fat 1.34–1.38, water 1.48, blood 1.65, liver 1.65, muscle 1.71,
 * bone 7.8. No value was found for the pericardium or the other dense collagenous tissues (valves, annulus, cords,
 * vessel wall, cartilage): they take 1.75, above muscle, and the pericardium's echo against fat moves from 0.16 to 0.24 of
 * its echo against lung between 1.75 and 2.0. Skin takes the soft-tissue value.
 */
export const TISSUE_IMPEDANCE_MRAYL: Record<number, number> = {
  [Tissue.None]: 0.0004,
  [Tissue.Blood]: 1.65,
  [Tissue.Myocardium]: 1.71,
  [Tissue.Valve]: 1.75,
  [Tissue.Pericardium]: 1.75,
  [Tissue.Fat]: 1.36,
  [Tissue.Muscle]: 1.71,
  [Tissue.Bone]: 7.8,
  [Tissue.Cartilage]: 1.75,
  [Tissue.Lung]: 0.18,
  [Tissue.Fluid]: 1.48,
  [Tissue.VesselWall]: 1.75,
  [Tissue.Calcium]: 7.8,
  [Tissue.Skin]: 1.71,
  [Tissue.Liver]: 1.65,
  [Tissue.Spine]: 7.8,
  [Tissue.Fibrous]: 1.75,
  [Tissue.Chordae]: 1.75,
};

/** Result of classifying a 3D point. Reused per sample to avoid allocation. */
export interface TissueSample {
  tissue: Tissue;
  /** Signed distance to the nearest relevant interface (cm), negative inside the structure. */
  sdf: number;
  /** Interface normal (unit) for the specular term. */
  nx: number;
  ny: number;
  nz: number;
  /** Material coordinates (cm) for tissue-attached speckle. */
  mx: number;
  my: number;
  mz: number;
  /** Local modifiers: extra reflectivity (e.g. calcification), 0 = none */
  extraReflect: number;
  /** Local mineral volume fraction [0, 1]. A ray crossing dr cm traverses dr × mineralFraction cm of calcium. */
  mineralFraction: number;
  /** Structure id for landmark/visibility analysis. */
  structure: Structure;
  /** Depth across the LV wall, 0 at the endocardium and 1 at the epicardium (fibre helix, decision 144); −1 elsewhere. */
  transmural: number;
  /** Material and transported fibre frames on ventricular walls. u < 0 outside. */
  myo?: MyoFrame;
  /** Contribution of the native shared interatrial wall to the local diffuse return. */
  ctSeptalWeight?: number;
  /** The lobulated appendage scatters as myocardium, while retaining its LA wall label. */
  isLaaWall?: boolean;
  /** Physical thickness of a resolved membrane in cm, when known from its geometry. */
  membraneCm?: number;
  /** Geometric thickness or cord diameter, independent of the mineral/contrast thickness.
   * In adjacent blood, retain the nearest sheet without relabelling the sample. */
  thinCm?: number;
  sheetGap?: number;
  sheetNx?: number;
  sheetNy?: number;
  sheetNz?: number;
  /** Bit i marks chordal segment i within the acoustic support of this sample. */
  cordMask?: number;
  /**
   * LV myocardial segment code of `lvSegments.ts` (decision 152): 1–16 AHA segments, 17–20 the apical cap in the quadrant
   * of 13–16, 0 when the point is not LV compact myocardium (cavity, papillary muscles, valves and every other tissue).
   */
  segment: number;
  /**
   * Share of chronic scar of LV compact myocardium, 0–1, from its regional motion: 1 where the wall is akinetic, 0 from
   * half the normal excursion up. The renderer reads it only where `segment` > 0.
   */
  scar: number;
}

export const enum Structure {
  None = 0,
  LvCavity,
  LvWallSeptal,
  LvWallLateral,
  LvWallAnterior,
  LvWallInferior,
  LvApex,
  RvCavity,
  RvWall,
  LaCavity,
  LaWall,
  RaCavity,
  RaWall,
  MitralAnterior,
  MitralPosterior,
  AorticValve,
  TricuspidValve,
  AorticRoot,
  Lvot,
  Rvot,
  PapillaryMuscle,
  Pericardium,
  PericardialEffusion,
  DescendingAorta,
  Ivc,
  ChestWall,
  Rib,
  Sternum,
  Lung,
  Liver,
  Spine,
  InteratrialSeptum,
  PulmonaryValve,
  MitralAnnulus,
  TricuspidAnnulus,
  Chordae,
  ModeratorBand,
  LaAppendage,
  PulmonaryVein,
  CoronarySinus,
  PulmonaryArtery,
  RvPapillary,
  Svc,
  HepaticVein,
  Diaphragm,
  EpicardialFat,
  /** The gastric fundus under the left hemidiaphragm, its air bubble at the top (decision 271). */
  Stomach,
  AscendingAorta,
  AorticArch,
  BrachiocephalicArtery,
  LeftCommonCarotid,
  LeftSubclavian,
  /** The right atrial appendage (decision 323). */
  RaAppendage,
  /** The aortomitral curtain, the fibrous continuity between the anterior mitral hinge and the outflow tract. */
  AortomitralCurtain,
  /** The esophagus in the posterior mediastinum, behind the left atrium (decision 377). */
  Esophagus,
  /**
   * The posterior mediastinum's soft tissue around the descending aorta, the esophagus and the front of the spine
   * (decision 377). The mediastinum's tissue was one structure, «grasa del mediastino», the leftover of the thorax wherever
   * no organ was: its outline came out as disjoint blocks. It is named by region now, as it is in the body.
   */
  PosteriorMediastinum,
  /** The superior mediastinum's soft tissue around the great vessels above the base: the suprasternal window. */
  SuperiorMediastinum,
  /**
   * The pericardial fat outside the parietal layer: in front of the heart under the chest wall, where the anterior lung
   * leaves the acoustic windows, at the cardiophrenic contact over the diaphragm, and the film between sac and pleura.
   */
  PericardialFat,
}

export function makeSample(): TissueSample {
  return {
    tissue: Tissue.None,
    sdf: 1e9,
    nx: 0,
    ny: 0,
    nz: 1,
    mx: 0,
    my: 0,
    mz: 0,
    extraReflect: 0,
    mineralFraction: 0,
    membraneCm: 0,
    thinCm: 0,
    sheetGap: 0,
    sheetNx: 0,
    sheetNy: 0,
    sheetNz: 0,
    cordMask: 0,
    isLaaWall: false,
    structure: Structure.None,
    transmural: -1,
    myo: makeMyoFrame(),
    segment: 0,
    scar: 0,
    ctSeptalWeight: 0,
  };
}
