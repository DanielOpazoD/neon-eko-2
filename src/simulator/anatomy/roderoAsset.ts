/**
 * The Rodero mean heart the app ships (decision 352): `public/anatomy/rodero-mean.json` (header: source, licence, grid
 * and the landmarks of the anatomical frame) and `rodero-mean.runs` (the 1 mm label volume, run-length coded), derived
 * from the CC BY 4.0 mean shape of Rodero et al. 2021 by `tools/offline/anatomy2/rodero-voxelize.ts` and
 * `rodero-asset.ts`. Fetched only when the experimental anatomy is chosen; the fetch is the caller's (the worker's
 * `fetch`, the tests' file system).
 */
import { CT4D_MANIFEST, type Ct4dAssetId } from './ct4dManifest';
import { decodeLabelRuns } from './labelVolumeCodec';
import type { LabelVolume, LabelVolumeHeader } from './volumeHeart';

/** The asset's paths under the app's base URL. */
export const RODERO_HEADER_PATH = 'anatomy/rodero-mean.json';
export const RODERO_RUNS_PATH = 'anatomy/rodero-mean.runs';

/** Fetches one of the asset's files (a path under the app's base URL) as bytes. */
export type AssetFetcher = (path: string) => Promise<ArrayBuffer>;

/** Same-origin public assets, accessible from the simulation and navigation workers. */
export const fetchFromAppBase: AssetFetcher = async (path) => {
  const r = await fetch(`${import.meta.env.BASE_URL}${path}`);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.arrayBuffer();
};

const LANDMARKS = ['mitral', 'tricuspid', 'aortic', 'pulmonary', 'apex'] as const;

/** Shared validated loader for any 1 mm RLE four-chamber CT label volume (legacy Rodero or multi-patient TC 4D). */
export async function loadLabelVolume(
  fetchAsset: AssetFetcher,
  headerPath: string,
  runsPath: string,
  tag = 'ct asset',
): Promise<LabelVolume> {
  const [headerBytes, runs] = await Promise.all([fetchAsset(headerPath), fetchAsset(runsPath)]);
  const header = JSON.parse(new TextDecoder().decode(headerBytes)) as LabelVolumeHeader;
  const d = header.dims;
  if (!Array.isArray(d) || d.length !== 3 || d.some((n) => !(Number.isInteger(n) && n > 0)))
    throw new Error(`${tag}: bad grid`);
  if (!(header.voxelMm > 0)) throw new Error(`${tag}: bad voxel size`);
  for (const k of LANDMARKS)
    if (!Array.isArray(header.landmarks?.[k]) || header.landmarks[k].length !== 3)
      throw new Error(`${tag}: missing landmark ${k}`);
  return { header, labels: decodeLabelRuns(new Uint8Array(runs), d[0] * d[1] * d[2]) };
}

/** The shipped legacy Rodero mean label volume. */
export async function loadRoderoVolume(fetchAsset: AssetFetcher): Promise<LabelVolume> {
  return loadLabelVolume(fetchAsset, RODERO_HEADER_PATH, RODERO_RUNS_PATH, 'rodero asset');
}

/** Loads one of the four real human CC BY 4.0 multi-patient CT hearts on demand. */
export async function loadCt4dVolume(
  fetchAsset: AssetFetcher,
  assetId: Ct4dAssetId,
): Promise<LabelVolume> {
  const entry = CT4D_MANIFEST[assetId];
  return loadLabelVolume(fetchAsset, entry.headerPath, entry.runsPath, assetId);
}
