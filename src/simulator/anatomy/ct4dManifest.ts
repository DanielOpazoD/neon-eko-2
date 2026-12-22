/**
 * Multi-patient 4D CT heart manifest (Ronda 75): four real human CC BY 4.0 four-chamber CT hearts
 * voxelised at 1 mm isotropic resolution on NVIDIA A100 from Rodero et al. 2021 (Zenodo 4590294)
 * and Strocchi et al. 2020 (Zenodo 3890034), automatically matched by clinical phenotype while
 * preserving the shipped `rodero-mean` asset untouched for legacy compatibility.
 */
import type { AnatomyConfig } from '@/cases/schema';

export const CT4D_ASSET_IDS = ['ct4d-normal', 'ct4d-hfref', 'ct4d-lvh', 'ct4d-rv'] as const;
export type Ct4dAssetId = (typeof CT4D_ASSET_IDS)[number];

export interface Ct4dAssetEntry {
  readonly id: Ct4dAssetId;
  readonly headerPath: string;
  readonly runsPath: string;
  readonly shortLabel: string;
  readonly phenotypeLabel: string;
  readonly source: string;
  readonly licence: 'CC BY 4.0';
}

export const CT4D_MANIFEST: Record<Ct4dAssetId, Ct4dAssetEntry> = {
  'ct4d-normal': {
    id: 'ct4d-normal',
    headerPath: 'anatomy/ct4d-normal.json',
    runsPath: 'anatomy/ct4d-normal.runs',
    shortLabel: 'TC 4D · Sano',
    phenotypeLabel: 'Corazón adulto sano (Rodero 2021, malla 17)',
    source: 'Rodero C, Strocchi M, Marciniak M, et al. PLoS Comput Biol 2021;17:e1008851 (Zenodo 4590294, Mesh 17).',
    licence: 'CC BY 4.0',
  },
  'ct4d-hfref': {
    id: 'ct4d-hfref',
    headerPath: 'anatomy/ct4d-hfref.json',
    runsPath: 'anatomy/ct4d-hfref.runs',
    shortLabel: 'TC 4D · Dilatado',
    phenotypeLabel: 'Miocardiopatía dilatada IC-FEr (Strocchi 2020, malla 16)',
    source: 'Strocchi M, Augustin CM, Neic A, et al. PLoS ONE 2020;15(6):e0235145 (Zenodo 3890034, Mesh 16).',
    licence: 'CC BY 4.0',
  },
  'ct4d-lvh': {
    id: 'ct4d-lvh',
    headerPath: 'anatomy/ct4d-lvh.json',
    runsPath: 'anatomy/ct4d-lvh.runs',
    shortLabel: 'TC 4D · HVI',
    phenotypeLabel: 'Hipertrofia ventricular izquierda (Rodero 2021, malla 04)',
    source: 'Rodero C, Strocchi M, Marciniak M, et al. PLoS Comput Biol 2021;17:e1008851 (Zenodo 4590294, Mesh 04).',
    licence: 'CC BY 4.0',
  },
  'ct4d-rv': {
    id: 'ct4d-rv',
    headerPath: 'anatomy/ct4d-rv.json',
    runsPath: 'anatomy/ct4d-rv.runs',
    shortLabel: 'TC 4D · Sobrecarga VD',
    phenotypeLabel: 'Sobrecarga y dilatación del VD (Rodero 2021, malla 20)',
    source: 'Rodero C, Strocchi M, Marciniak M, et al. PLoS Comput Biol 2021;17:e1008851 (Zenodo 4590294, Mesh 20).',
    licence: 'CC BY 4.0',
  },
};

/**
 * Selects the closest real human CT base strictly from morphometric case targets:
 * - Dilated eccentric HFrEF (`eddCm >= 6.0` and non-thick wall `ivsdCm <= 0.95`) -> Strocchi HFrEF CT
 * - Hypertrophic LV (`ivsdCm >= 1.25` or `lvpwdCm >= 1.2`) -> thick-walled Rodero CT (HFpEF, AS, HOCM)
 * - Dilated / pressure-overloaded RV (`rv.basalDiameterCm >= 4.4`) -> RV-enlarged Rodero CT (PH)
 * - Otherwise -> healthy adult Rodero CT (Normal, Inferior RWMA, MVP, AR, MS, Tamponade)
 */
export function selectCt4dAssetId(anatomy: AnatomyConfig): Ct4dAssetId {
  const { lv, rv } = anatomy;
  if (lv.eddCm >= 6.0 && lv.ivsdCm <= 0.95) return 'ct4d-hfref';
  if (lv.ivsdCm >= 1.25 || lv.lvpwdCm >= 1.2) return 'ct4d-lvh';
  if (rv.basalDiameterCm >= 4.4) return 'ct4d-rv';
  return 'ct4d-normal';
}
