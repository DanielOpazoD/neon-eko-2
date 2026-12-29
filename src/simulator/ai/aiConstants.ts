import type { SectorMapping } from '@/simulator/renderer/scanConvert';

/** 6-class segmentation indices (jointly trained on all 500 real human CAMUS patients + EchoTwin HIGH). */
export const AI_CLASS_BG = 0;
export const AI_CLASS_LV = 1;
export const AI_CLASS_MYO = 2;
export const AI_CLASS_LA = 3;
export const AI_CLASS_RV = 4;
export const AI_CLASS_RA = 5;

export const AI_NUM_SEG_CLASSES = 6 as const;
export const AI_NUM_VIEW_CLASSES = 14;
export const AI_NUM_QUAL_OUTPUTS = 3;
export const AI_INPUT_SIZE = 128;

export type AiViewClass =
  | 'plax'
  | 'psax-av'
  | 'psax-mv'
  | 'psax-pm'
  | 'psax-apex'
  | 'a4c'
  | 'a5c'
  | 'a2c'
  | 'a3c'
  | 'rv-focused'
  | 'subcostal-4c'
  | 'subcostal-ivc'
  | 'suprasternal-arch'
  | 'other';

/** Concise Spanish clinical labels for the 14 pixel-only neural view classes. */
export const AI_VIEW_LABELS: Readonly<Record<AiViewClass, string>> = {
  plax: 'PLAX',
  'psax-av': 'PSAX Ao',
  'psax-mv': 'PSAX VM',
  'psax-pm': 'PSAX pap.',
  'psax-apex': 'PSAX ápex',
  a4c: 'A4C',
  a5c: 'A5C',
  a2c: 'A2C',
  a3c: 'A3C',
  'rv-focused': 'Apical VD',
  'subcostal-4c': 'Subcostal 4C',
  'subcostal-ivc': 'Subcostal VCI',
  'suprasternal-arch': 'Supraesternal',
  other: 'Indeterminada',
};

export type AiSegmentationMode = 'apical-bi' | 'apical-lv' | 'rv-focused' | 'psax' | 'view-only';

/** Map the neural pixel-only view class to its anatomically valid segmentation display mode. */
export function aiSegModeForView(view: AiViewClass): AiSegmentationMode {
  switch (view) {
    case 'a4c':
    case 'a5c':
    case 'a3c':
      return 'apical-bi';
    case 'a2c':
      return 'apical-lv';
    case 'rv-focused':
      return 'rv-focused';
    case 'psax-pm':
    case 'psax-mv':
    case 'psax-apex':
      return 'psax';
    default:
      return 'view-only';
  }
}

/** Analytical tight bounding box of the active ultrasound sector fan in canvas pixels. */
export interface SectorCropBox {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
}

/** Optional display sector arc geometry (strictly display screen coordinates, zero ground truth). */
export interface SectorArcGeometry {
  apexX: number;
  apexY: number;
  depthCm: number;
  pxPerCm: number;
}

/** Analytical visible fraction of the ultrasound sector fan inside `crop` in [0, 1] (detects heavy HD zoom). */
export function sectorVisibleFraction(
  sector: SectorMapping & { x?: number; y?: number },
  crop: SectorCropBox,
): number {
  const half = Math.max(0.05, Math.min(Math.PI * 0.49, sector.sectorRad * 0.5));
  const fullR = Math.max(8, sector.depthCm * sector.pxPerCm);
  const fullW = Math.max(8, 2 * fullR * Math.sin(half));
  return Math.max(0, Math.min(1, Math.min(crop.sh / fullR, crop.sw / fullW)));
}

/** Compute the tight display-canvas bounding box enclosing the ultrasound sector (zero ground-truth anatomy). */
export function sectorCropBox(sector: SectorMapping & { x?: number; y?: number }): SectorCropBox {
  const ox = sector.x ?? 0;
  const oy = sector.y ?? 0;
  const half = Math.max(0.05, Math.min(Math.PI * 0.49, sector.sectorRad * 0.5));
  const rPx = Math.max(8, sector.depthCm * sector.pxPerCm);
  const halfW = rPx * Math.sin(half);
  const sx = Math.max(ox, Math.floor(ox + sector.apexX - halfW));
  const ex = Math.min(ox + sector.width, Math.ceil(ox + sector.apexX + halfW));
  const sy = Math.max(oy, Math.floor(oy + sector.apexY));
  const ey = Math.min(oy + sector.height, Math.ceil(oy + sector.apexY + rPx));
  return {
    sx,
    sy,
    sw: Math.max(8, ex - sx),
    sh: Math.max(8, ey - sy),
  };
}
