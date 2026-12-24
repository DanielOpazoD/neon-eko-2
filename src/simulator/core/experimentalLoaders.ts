import type * as ColeImageModule from '@/simulator/core/coleImage';
import type { ImageFormationChoice } from './protocol';

/**
 * Lazy on-demand loader for the experimental Cole convolution image formation (decision 354).
 */
export class ExperimentalLoaders {
  private coleLib: typeof ColeImageModule | null = null;
  private coleLoad: Promise<void> | null = null;
  private coleFailure: string | null = null;

  constructor(private readonly onLoaded: (kind: 'cole') => void) {}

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

  /** How the frames form the image, for the Dev panel. */
  imageFormationStatus(imageFormation: ImageFormationChoice | undefined): string {
    if (imageFormation !== 'cole') return 'red';
    if (this.coleFailure) return `convolución: error (${this.coleFailure})`;
    return this.coleLib ? 'convolución' : 'convolución (cargando…)';
  }

  /** What heart the frames draw, for the Dev panel. */
  anatomyStatus(): string {
    return 'analítica';
  }
}
