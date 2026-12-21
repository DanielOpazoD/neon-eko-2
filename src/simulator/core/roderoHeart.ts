/**
 * What the simulator core loads on demand for volumetric CT anatomies (decisions 352, 353 and Ronda 75):
 * the shipped legacy Rodero volume loader, the multi-patient TC 4D manifest/loader, the volume heart and its GPU side,
 * in the core's layer, which may import both the anatomy and the renderer. A chunk of its own, so the simulation worker
 * does not carry them while the analytic heart is in use.
 */
export { CT4D_MANIFEST, selectCt4dAssetId, type Ct4dAssetId } from '@/simulator/anatomy/ct4dManifest';
export { loadCt4dVolume, loadRoderoVolume } from '@/simulator/anatomy/roderoAsset';
export { volumeHeart, type VolumeHeartBuildOptions } from '@/simulator/anatomy/volumeHeart';
export { volumeHeartGpu } from '@/simulator/renderer/gpu/volumeHeartGpu';
