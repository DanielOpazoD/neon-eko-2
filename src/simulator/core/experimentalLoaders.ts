import { CT4D_MANIFEST, selectCt4dAssetId, type Ct4dAssetId } from '@/simulator/anatomy/ct4dManifest';
import { fitMovingDiaphragm } from '@/simulator/anatomy/diaphragm';
import { computeHeartPose, type HeartModel, type HeartPose } from '@/simulator/anatomy/heartModel';
import type { AssetFetcher } from '@/simulator/anatomy/roderoAsset';
import type { DiaphragmMap, ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import type { LabelVolume, VolumeHeart } from '@/simulator/anatomy/volumeHeart';
import { cycleStateAt, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import type * as ColeImageModule from '@/simulator/core/coleImage';
import type * as RoderoHeartModule from '@/simulator/core/roderoHeart';
import type { HeartVolumeGpu } from '@/simulator/renderer/types';
import {
  ANATOMY_LOAD_FAILED,
  isVolumeAnatomy,
  type AnatomyChoice,
  type ImageFormationChoice,
} from './protocol';

type VolumeAssetKey = 'rodero-mean' | Ct4dAssetId;

export interface BoundRoderoHeart {
  diaphragm: DiaphragmMap;
  heart: HeartModel;
  anatomy: 'rodero' | 'ct4d';
  assetKey: VolumeAssetKey;
  vh: VolumeHeart;
  gpu: HeartVolumeGpu;
  endDiastole: HeartPose;
}

/**
 * Lazy on-demand loader and cache for volumetric CT anatomies (legacy Rodero mean and multi-patient TC 4D, Ronda 75)
 * and the experimental Cole convolution image formation (decision 354).
 * Keeps decoded RLE label volumes cached by asset key (~2-3 MB each) while holding only ONE bound `VolumeHeart`
 * (and its ~20-30 MiB GPU textures) resident at a time.
 */
export class ExperimentalLoaders {
  private roderoLib: typeof RoderoHeartModule | null = null;
  private libLoad: Promise<typeof RoderoHeartModule> | null = null;
  private volumes = new Map<VolumeAssetKey, LabelVolume>();
  private volumeLoads = new Map<VolumeAssetKey, Promise<void>>();
  private volumeFailures = new Map<VolumeAssetKey, string>();
  private activeAnatomy: AnatomyChoice = 'analytic';
  private activeAssetKey: VolumeAssetKey = 'rodero-mean';
  private roderoBound: BoundRoderoHeart | null = null;

  private coleLib: typeof ColeImageModule | null = null;
  private coleLoad: Promise<void> | null = null;
  private coleFailure: string | null = null;

  constructor(
    private readonly fetchAsset: AssetFetcher,
    private readonly onLoaded: (kind: 'volume' | 'cole') => void,
  ) {}

  /** Updates the currently selected anatomy so stale async CT fetches cache silently without disrupting live strips. */
  setActiveAnatomy(anatomy: AnatomyChoice | undefined): void {
    this.activeAnatomy = anatomy ?? 'analytic';
  }

  private assetKeyFor(anatomy: 'rodero' | 'ct4d', heart: HeartModel): VolumeAssetKey {
    return anatomy === 'ct4d' ? selectCt4dAssetId(heart.anatomy) : 'rodero-mean';
  }

  private ensureVolumeLoad(assetKey: VolumeAssetKey): Promise<void> {
    if (this.volumes.has(assetKey)) return Promise.resolve();
    const existing = this.volumeLoads.get(assetKey);
    if (existing) return existing;
    const libPromise =
      this.libLoad ??
      (this.libLoad = import('@/simulator/core/roderoHeart').catch((e: unknown) => {
        this.libLoad = null;
        throw e;
      }));
    const p = libPromise
      .then(async (lib) => {
        this.roderoLib = lib;
        const vol =
          assetKey === 'rodero-mean'
            ? await lib.loadRoderoVolume(this.fetchAsset)
            : await lib.loadCt4dVolume(this.fetchAsset, assetKey);
        this.volumes.set(assetKey, vol);
        this.volumeFailures.delete(assetKey);
        // Notify core ONLY if this exact CT asset is still the active selection (prevents stale loads resetting live PW).
        if (isVolumeAnatomy(this.activeAnatomy) && this.activeAssetKey === assetKey) {
          this.onLoaded('volume');
        }
      })
      .catch((e: unknown) => {
        // Evict failed in-flight promise so switching back or retrying can attempt a fresh fetch.
        this.volumeLoads.delete(assetKey);
        this.volumeFailures.set(assetKey, e instanceof Error ? e.message : String(e));
      });
    this.volumeLoads.set(assetKey, p);
    return p;
  }

  /**
   * The volumetric CT heart bound to the current heart model, when `'ct4d'` or legacy `'rodero'` is chosen and its
   * volume has arrived; starts lazy-loading the phenotype-matched asset on first request. Null otherwise.
   */
  roderoHeart(
    anatomy: AnatomyChoice | undefined,
    heart: HeartModel,
    tables: BeatTables,
    thorax: ThoraxModel,
  ): BoundRoderoHeart | null {
    this.activeAnatomy = anatomy ?? 'analytic';
    if (!isVolumeAnatomy(anatomy)) return null;
    const assetKey = this.assetKeyFor(anatomy, heart);
    this.activeAssetKey = assetKey;
    void this.ensureVolumeLoad(assetKey);
    const vol = this.volumes.get(assetKey);
    if (!this.roderoLib || !vol) return null;
    if (
      this.roderoBound?.heart !== heart ||
      this.roderoBound.anatomy !== anatomy ||
      this.roderoBound.assetKey !== assetKey
    ) {
      const caseEd = computeHeartPose(heart, cycleStateAt(tables, 0));
      const isCt4d = anatomy === 'ct4d';
      // Legacy 'rodero' stays 100% untouched as a stable visual/mechanical regression reference;
      // 'ct4d' enables padded phenotypic LV remodeling, sub-voxel dSpec specular recovery, and 4D regional RWMA.
      const vh = this.roderoLib.volumeHeart(vol, heart, caseEd, {
        remodelLv: isCt4d,
        subVoxelSdf: isCt4d,
        regionalMotion: isCt4d,
      });
      const { referenceHeart, endDiastole } = vh;
      const endSystole = computeHeartPose(
        referenceHeart,
        cycleStateAt(tables, tables.timings.ejectionEndS / tables.rrS),
      );
      this.roderoBound = {
        heart,
        anatomy,
        assetKey,
        vh,
        // The liver meets this registered heart at its own diaphragmatic surface.
        diaphragm: fitMovingDiaphragm(referenceHeart, thorax, endDiastole, endSystole, (pose) =>
          vh.classifier({
            apparatus: pose,
            ...(pose === endDiastole ? {} : { motion: { pose, endDiastole } }),
          }),
        ),
        gpu: this.roderoLib.volumeHeartGpu(vh, endDiastole),
        endDiastole,
      };
    }
    return this.roderoBound;
  }

  /**
   * The convolution image formation, when the experimental image is chosen and its chunk has arrived; starts loading it
   * the first time it is asked for. Null otherwise (the lattice image forms meanwhile).
   */
  coleImage(imageFormation: ImageFormationChoice | undefined): typeof ColeImageModule | null {
    if (imageFormation !== 'cole') return null;
    if (!this.coleLoad) {
      this.coleLoad = import('@/simulator/core/coleImage')
        .then((lib) => {
          this.coleLib = lib;
          this.onLoaded('cole');
        })
        .catch((e: unknown) => {
          this.coleLoad = null;
          this.coleFailure = e instanceof Error ? e.message : String(e);
        });
    }
    return this.coleLib;
  }

  /** Resolves when the experimental image formation has arrived or failed (tests and tools). */
  async coleReady(imageFormation: ImageFormationChoice | undefined): Promise<void> {
    this.coleImage(imageFormation);
    await this.coleLoad;
  }

  /** Resolves when the active CT anatomy's volume has arrived or failed (tests and tools). */
  async roderoReady(
    anatomy: AnatomyChoice | undefined,
    heart: HeartModel,
    tables: BeatTables,
    thorax: ThoraxModel,
  ): Promise<void> {
    if (!isVolumeAnatomy(anatomy)) return;
    const assetKey = this.assetKeyFor(anatomy, heart);
    this.roderoHeart(anatomy, heart, tables, thorax);
    await this.volumeLoads.get(assetKey);
  }

  /** How the frames form the image, for the Dev panel. */
  imageFormationStatus(imageFormation: ImageFormationChoice | undefined): string {
    if (imageFormation !== 'cole') return 'red';
    if (this.coleFailure) return `convolución: error (${this.coleFailure})`;
    return this.coleLib ? 'convolución' : 'convolución (cargando…)';
  }

  /** What heart the frames draw, for the top bar and Dev panel. */
  anatomyStatus(anatomy: AnatomyChoice | undefined, isCpuBackend: boolean): string {
    if (!isVolumeAnatomy(anatomy)) return 'analítica';
    const key = anatomy === 'rodero' ? 'rodero-mean' : this.activeAssetKey;
    const failure = this.volumeFailures.get(key);
    if (failure) return `${ANATOMY_LOAD_FAILED} (${failure})`;
    if (!this.roderoLib || !this.volumes.has(key)) {
      return anatomy === 'ct4d' ? 'TC 4D (cargando…)' : 'Rodero (cargando…)';
    }
    const engine = isCpuBackend ? 'CPU' : 'GPU';
    if (anatomy === 'ct4d' && key !== 'rodero-mean') {
      return `${CT4D_MANIFEST[key].shortLabel} (${engine})`;
    }
    return `Rodero (${engine})`;
  }
}
