import type { BeamFrame } from '@/simulator/probe/pose';
import { COMPOUND_LOOKS } from '../acoustic/acoustics';
import { bmodeEchoGain } from '../acoustic/acousticOutput';
import {
  axialFwhmMm,
  buildPsfKernels,
  effectiveBeamWidthBoost,
  effectiveSideLobeDb,
  psfKey,
} from '../acoustic/psf';
import { receiverNoisePosition, type ConsoleState } from '../postprocess/consolePipeline';
import {
  computeRefinerFilm,
  createRefinerFilmParams,
  createRefinerHistory,
  ensureRefinerHistorySize,
  getRefinerWeightsTexels,
  GLSL_REFINER_C1_FRAG,
  GLSL_REFINER_CONV16_FRAG,
  GLSL_REFINER_DOWN_FRAG,
  GLSL_REFINER_FUSE_FRAG,
  GLSL_REFINER_HEAD_FRAG,
  REFINER_C1_UNIFORMS,
  REFINER_CONV16_UNIFORMS,
  REFINER_DOWN_UNIFORMS,
  REFINER_FUSE_UNIFORMS,
  REFINER_HEAD_UNIFORMS,
  REFINER_ROW_BOT1,
  REFINER_ROW_BOT2,
  REFINER_ROW_BOT3,
  REFINER_ROW_BOT4,
  REFINER_WEIGHT_TEX_H,
  REFINER_WEIGHT_TEX_W,
  resetRefinerHistory,
  type RefinerHistory,
} from '../postprocess/neuralRefiner';
import { colorPaletteIndex } from '../postprocess/colorMap';
import { tintMapIndex } from '../postprocess/tintMap';
import type { ScanLut } from '../scanConvert';
import { packedDopplerCode, STRUCTURE_STRIDE, TISSUE_STRIDE, TRANS_DECODE } from '../transmissionCode';
import type {
  AcquisitionSettings,
  ColorPresentSettings,
  DisplayConsole,
  PolarFrame,
  PolarFrameSpec,
  RendererBackend,
  RenderHints,
  Scene,
  TintMapId,
} from '../types';
import {
  buildNoiseKernelsCached,
  buildProgram,
  CONSOLE_UNIFORMS,
  initPassAUniforms,
  uploadTissueProps,
  LOG_UNIFORMS,
  makeTexture2D,
  NOISE_AXIAL_UNIFORMS,
  NOISE_LATERAL_UNIFORMS,
  PRESENT_UNIFORMS,
  SOFTWARE_GL,
  SRI_UNIFORMS,
  uniformLocations,
  UPLOAD_UNIT,
  uploadKernelTable,
  uploadNoiseLattice3D,
  webglRendererName,
  type Locations,
} from './glHelpers';
import { GLSL_COMMON, GLSL_PREAMBLE } from './glslCommon';
import { GLSL_HEART } from './glslHeart';
import {
  GLSL_CONSOLE_FRAG,
  GLSL_LOG_FRAG,
  GLSL_NOISE_AXIAL_FRAG,
  GLSL_NOISE_LATERAL_FRAG,
  GLSL_PRESENT_FRAG,
  GLSL_SRI_FRAG,
} from './glslImage';
import {
  GLSL_PASS_A_MAIN,
  GLSL_PASS_A_SIDE_MAIN,
  GLSL_PASS_B_MAIN,
  GLSL_PASS_C_MAIN,
  GLSL_PASS_D_MAIN,
  GLSL_PASS_L_MAIN,
  GLSL_PASS_P_MAIN,
  GLSL_PASS_R_MAIN,
  GLSL_VERT,
} from './glslPasses';
import { GLSL_THORAX, GLSL_PLEURAL_RANGE } from './glslThorax';
import {
  DeferredDopplerPipeline,
  type DeferredDopplerRequest,
  type DeferredDopplerSettings,
  type DeferredDopplerStats,
  type PolarGBuffer,
} from './deferredDoppler';
import { GlPresentUploads } from './glPresentUploads';
import { GlRenderTargets } from './glTargets';
import { allocPacked, packScene, PARAM_TEXELS, type PackedScene } from './paramLayout';

export { webglRendererName };
export type {
  DeferredDopplerRequest,
  DeferredDopplerSettings,
  DeferredDopplerStats,
  PolarGBuffer,
};

/** Colour field uploaded from CPU buffers (fallback / frozen / parity path). */
export interface PresentColorCpu {
  deferred?: false;
  vel: Float32Array;
  variance: Float32Array;
  power?: Float32Array;
  /** Changes whenever the field is recomputed, so an unchanged field is not uploaded again. */
  version: number;
  settings: ColorPresentSettings;
}

/** GPU-resident deferred Doppler colour target shaded directly against the Polar G-Buffer (zero CPU upload). */
export interface PresentColorDeferred {
  deferred: true;
  settings: ColorPresentSettings;
}

/** Colour field blended by the present pass: either CPU-uploaded or GPU-resident deferred Doppler. */
export type PresentColor = PresentColorCpu | PresentColorDeferred;

export interface PresentRequest {
  lut: ScanLut;
  width: number;
  height: number;
  color: PresentColor | null;
  tintMap?: TintMapId;
  /** Equivalence checks: read the drawn RGBA (top row first) into this array instead of returning an ImageBitmap. */
  readback?: Uint8Array;
}

/**
 * WebGL2 procedural renderer: the same scanline model and image formation as ProceduralSliceRenderer,
 * evaluated in four fragment passes — classification and local acoustics in parallel (A), per-line
 * transmission march into a complex signal (B), axial PSF (C), lateral PSF and envelope (D) — and read back
 * into the CPU PolarFrame (`render`), or continued on the GPU through the console into a packed display, read back
 * with the ids of pass B for the LV segment map (decision 152), and a present pass that scan-converts it into the
 * canvas (`renderDisplay`, `present`, decision 54).
 */
export class Webgl2Renderer implements RendererBackend {
  readonly id = 'webgl2-procedural' as const;
  private gl: WebGL2RenderingContext;
  private progA: WebGLProgram;
  private progASide: WebGLProgram;
  private passAVariants = new Map<string, WebGLProgram>();
  private uLooksD: WebGLUniformLocation | null;
  private common = '';
  private progB: WebGLProgram;
  private progL: WebGLProgram;
  private progP: WebGLProgram;
  private progR: WebGLProgram;
  private progC: WebGLProgram;
  private progD: WebGLProgram;
  private progLog: WebGLProgram;
  private progSri: WebGLProgram;
  private refinerReady = false;
  private refinerFailed = false;
  private progRefC1: WebGLProgram | null = null;
  private progRefConv16: WebGLProgram | null = null;
  private progRefDown: WebGLProgram | null = null;
  private progRefFuse: WebGLProgram | null = null;
  private progRefHead: WebGLProgram | null = null;
  private progConsole: WebGLProgram;
  private progPresent: WebGLProgram;
  private progNoiseA: WebGLProgram;
  private progNoiseL: WebGLProgram;
  private una: Locations<typeof NOISE_AXIAL_UNIFORMS>;
  private unl: Locations<typeof NOISE_LATERAL_UNIFORMS>;
  private ul: Locations<typeof LOG_UNIFORMS>;
  private us: Locations<typeof SRI_UNIFORMS>;
  private ur1: Locations<typeof REFINER_C1_UNIFORMS> | null = null;
  private ur16: Locations<typeof REFINER_CONV16_UNIFORMS> | null = null;
  private urd: Locations<typeof REFINER_DOWN_UNIFORMS> | null = null;
  private urf: Locations<typeof REFINER_FUSE_UNIFORMS> | null = null;
  private urh: Locations<typeof REFINER_HEAD_UNIFORMS> | null = null;
  private uc: Locations<typeof CONSOLE_UNIFORMS>;
  private up: Locations<typeof PRESENT_UNIFORMS>;
  private refWeightsTex: WebGLTexture | null = null;
  private refFilm = createRefinerFilmParams();
  private noiseKernelTex: WebGLTexture;
  private noiseKernelKey = '';
  private paramsTex: WebGLTexture;
  private noiseTex: WebGLTexture;
  private psfTex: WebGLTexture;
  private psfKeyUploaded = '';
  private noiseSeed = NaN;
  private targets: GlRenderTargets;
  private uploads: GlPresentUploads;
  private doppler: DeferredDopplerPipeline;
  private gbufferReady = false;
  private gbufferVersion = 0;
  private histCurrent: 0 | 1 = 0;
  private histUpload = new Float32Array(0);
  private preRefCursor: 0 | 1 | 2 | 3 = 0;
  private preRefValidCount: 0 | 1 | 2 | 3 = 0;
  private preRefEpoch = -1;
  private preRefUpload = new Float32Array(0);
  private lastRefinerRan = false;
  private disposed = false;
  private lostByEvent = false;
  private restoredByEvent = false;
  private onContextLost: ((e: Event) => void) | null = null;
  private onContextRestored: (() => void) | null = null;
  private histValid = false;
  private packedFresh = false;
  private lastPresentMs = 0;
  private lastOutput: 'float' | 'display' = 'float';
  private lastSegRead = true;
  private packed: PackedScene = allocPacked();
  private lastMs = 0;
  private lastGpuMs = 0;
  private lastReadMs = 0;
  private uElevK: WebGLUniformLocation | null;
  private uElevKSide: WebGLUniformLocation | null;
  private vao: WebGLVertexArrayObject;

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl;
    const ext = gl.getExtension('EXT_color_buffer_float');
    if (!ext) throw new Error('EXT_color_buffer_float unavailable');
    const common = `#version 300 es\n${GLSL_COMMON}`;
    const preamble = `#version 300 es\n${GLSL_PREAMBLE}`;
    this.common = common;
    this.progA = buildProgram(
      gl,
      GLSL_VERT,
      `${common}${GLSL_HEART}${GLSL_THORAX}${GLSL_PASS_A_MAIN}`,
    );
    this.progASide = buildProgram(
      gl,
      GLSL_VERT,
      `${common}${GLSL_HEART}${GLSL_THORAX}${GLSL_PASS_A_SIDE_MAIN}`,
    );
    this.progB = buildProgram(gl, GLSL_VERT, `${common}${GLSL_PASS_B_MAIN}`);
    this.progL = buildProgram(gl, GLSL_VERT, `${common}${GLSL_PASS_L_MAIN}`);
    this.progP = buildProgram(gl, GLSL_VERT, `${common}${GLSL_PASS_P_MAIN}`);
    this.progR = buildProgram(gl, GLSL_VERT,
      `${common}${GLSL_HEART}${GLSL_THORAX}${GLSL_PLEURAL_RANGE}${GLSL_PASS_R_MAIN}`);
    this.progC = buildProgram(gl, GLSL_VERT, `${preamble}${GLSL_PASS_C_MAIN}`);
    this.progD = buildProgram(gl, GLSL_VERT, `${preamble}${GLSL_PASS_D_MAIN}`);
    this.progLog = buildProgram(gl, GLSL_VERT, GLSL_LOG_FRAG);
    this.progSri = buildProgram(gl, GLSL_VERT, GLSL_SRI_FRAG);
    this.progConsole = buildProgram(gl, GLSL_VERT, GLSL_CONSOLE_FRAG);
    this.progPresent = buildProgram(gl, GLSL_VERT, GLSL_PRESENT_FRAG);
    this.progNoiseA = buildProgram(gl, GLSL_VERT, GLSL_NOISE_AXIAL_FRAG);
    this.progNoiseL = buildProgram(gl, GLSL_VERT, GLSL_NOISE_LATERAL_FRAG);
    this.una = uniformLocations(gl, this.progNoiseA, NOISE_AXIAL_UNIFORMS);
    this.unl = uniformLocations(gl, this.progNoiseL, NOISE_LATERAL_UNIFORMS);
    this.ul = uniformLocations(gl, this.progLog, LOG_UNIFORMS);
    this.us = uniformLocations(gl, this.progSri, SRI_UNIFORMS);
    this.uc = uniformLocations(gl, this.progConsole, CONSOLE_UNIFORMS);
    this.up = uniformLocations(gl, this.progPresent, PRESENT_UNIFORMS);
    this.targets = new GlRenderTargets(gl);
    this.uploads = new GlPresentUploads(gl);
    this.doppler = new DeferredDopplerPipeline(gl);
    this.noiseKernelTex = makeTexture2D(gl);
    this.vao = gl.createVertexArray()!;
    this.paramsTex = makeTexture2D(gl);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, PARAM_TEXELS, 1, 0, gl.RGBA, gl.FLOAT, null);
    this.noiseTex = gl.createTexture()!;
    this.psfTex = makeTexture2D(gl);
    this.uElevK = gl.getUniformLocation(this.progA, 'uElevK');
    this.uElevKSide = gl.getUniformLocation(this.progASide, 'uElevK');
    initPassAUniforms(gl, this.progA);
    initPassAUniforms(gl, this.progASide);
    for (const prog of [this.progL, this.progP, this.progR, this.progB, this.progC, this.progD]) {
      gl.useProgram(prog);
      gl.uniform1i(gl.getUniformLocation(prog, 'uParams'), 0);
      gl.uniform1i(gl.getUniformLocation(prog, 'uNoise'), 1);
    }
    gl.useProgram(this.progB);
    for (const [name, unit] of [
      ['uPassA', 2],
      ['uPassB', 3],
      ['uSideA', 4],
      ['uSideB', 5],
      ['uPassC', 6],
      ['uDead', 7],
      ['uPassD', 8],
      ['uMineral', 9],
      ['uPsf', 10],
      ['uPleuralRay', 11],
      ['uPleuralPath', 12],
    ] as const) {
      gl.uniform1i(gl.getUniformLocation(this.progB, name), unit);
    }
    gl.useProgram(this.progR);
    for (const [name, unit] of [
      ['uPassA', 2], ['uPassB', 3], ['uDead', 7], ['uMineral', 9], ['uPencilMineral', 4],
    ] as const) gl.uniform1i(gl.getUniformLocation(this.progR, name), unit);
    gl.useProgram(this.progL);
    uploadTissueProps(gl, this.progL);
    gl.uniform1i(gl.getUniformLocation(this.progL, 'uPassA'), 2);
    gl.uniform1i(gl.getUniformLocation(this.progL, 'uPassB'), 3);
    gl.useProgram(this.progP);
    gl.uniform1i(gl.getUniformLocation(this.progP, 'uPassA'), 2);
    gl.uniform1i(gl.getUniformLocation(this.progP, 'uDead'), 3);
    gl.uniform1i(gl.getUniformLocation(this.progP, 'uPencilMineral'), 4);
    gl.useProgram(this.progC);
    gl.uniform1i(gl.getUniformLocation(this.progC, 'uSig'), 2);
    gl.uniform1i(gl.getUniformLocation(this.progC, 'uPsf'), 3);
    gl.uniform1i(gl.getUniformLocation(this.progC, 'uSig2'), 4);
    gl.useProgram(this.progD);
    gl.uniform1i(gl.getUniformLocation(this.progD, 'uAx'), 2);
    gl.uniform1i(gl.getUniformLocation(this.progD, 'uPsf'), 3);
    gl.uniform1i(gl.getUniformLocation(this.progD, 'uAx2'), 4);
    this.uLooksD = gl.getUniformLocation(this.progD, 'uLooks');
    gl.useProgram(this.progLog);
    gl.uniform1i(this.ul.uEnv, 2);
    gl.uniform1i(this.ul.uComp, 3);
    gl.uniform1i(this.ul.uNoise, 4);
    gl.uniform1i(this.ul.uIds, 5);
    gl.useProgram(this.progSri);
    gl.uniform1i(this.us.uLog, 2);
    gl.useProgram(this.progConsole);
    gl.uniform1i(this.uc.uLog, 2);
    gl.uniform1i(this.uc.uEnv, 3);
    gl.uniform1i(this.uc.uIds, 4);
    gl.uniform1i(this.uc.uHist, 5);
    gl.uniform1i(this.uc.uPath, 6);
    gl.useProgram(this.progNoiseA);
    gl.uniform1i(this.una.uKernels, 2);
    gl.useProgram(this.progNoiseL);
    gl.uniform1i(this.unl.uNoiseAx, 2);
    gl.uniform1i(this.unl.uKernels, 3);
    gl.useProgram(this.progPresent);
    gl.uniform1i(this.up.uPacked, 2);
    gl.uniform1i(this.up.uLut, 3);
    gl.uniform1i(this.up.uColor, 4);
    gl.uniform1i(this.up.uPolar, 5);
    // Registered last, so a constructor that throws (no float targets, a shader that does not compile on a restored
    // context) leaves no listener on the canvas; both events are dispatched as tasks, never during this constructor.
    // preventDefault() asks the browser to restore the context. The restoration only flags it here: this renderer's
    // programs and textures died with the lost context, and its owner builds a new renderer on `canvas`
    // (core/gpuRecovery.ts). Nothing listened for the restoration before, and a lost context (a suspended laptop, a
    // restarted GPU process) left the session on the CPU tracer, at medium quality, until the case was reloaded.
    const canvas = gl.canvas as EventTarget | undefined;
    if (canvas && typeof canvas.addEventListener === 'function') {
      this.onContextLost = (e: Event) => {
        e.preventDefault();
        this.lostByEvent = true;
        this.restoredByEvent = false;
      };
      this.onContextRestored = () => {
        this.restoredByEvent = true;
      };
      canvas.addEventListener('webglcontextlost', this.onContextLost);
      canvas.addEventListener('webglcontextrestored', this.onContextRestored);
    }
  }

  get contextLost(): boolean {
    return this.disposed || this.lostByEvent || this.gl.isContextLost();
  }

  /** The canvas of this renderer's context: where a new renderer is built once the browser restores a lost context. */
  get canvas(): OffscreenCanvas | HTMLCanvasElement {
    return this.gl.canvas;
  }

  /**
   * The browser restored the context this renderer lost (webglcontextrestored). The renderer stays unusable
   * (`contextLost`), since its objects died with the loss; a new one can be built on `canvas`.
   */
  get contextRestored(): boolean {
    return this.lostByEvent && this.restoredByEvent && !this.gl.isContextLost();
  }

  /**
   * WEBGL_lose_context of this context, to lose and restore it as a browser would (the core's `gpuContext` dev request).
   * Null once the context is lost: it must be taken while the context is alive.
   */
  loseContextExtension(): WEBGL_lose_context | null {
    return this.contextLost ? null : this.gl.getExtension('WEBGL_lose_context');
  }

  /** GPU-resident Polar G-Buffer produced by the latest B-mode reconstruction pass. */
  get gbuffer(): PolarGBuffer {
    return this.targets.gbuffer(this.gbufferReady && !this.contextLost, this.gbufferVersion);
  }

  /** Whether a GPU-resident deferred Doppler texture is ready for zero-upload presentation. */
  get hasDeferredDoppler(): boolean {
    return !this.contextLost && this.doppler.valid;
  }

  /** Whether the deferred Doppler pipeline holds a cached raw flow box for settings-only re-shading. */
  get canReshadeDoppler(): boolean {
    return !this.contextLost && this.gbufferReady && this.doppler.hasRawFlow;
  }

  get deferredDopplerVersion(): number {
    return this.doppler.version;
  }

  stats(): Record<string, number | string> {
    const ds = this.doppler.stats();
    return {
      renderMs: Number(this.lastMs.toFixed(2)),
      gpuMs: Number(this.lastGpuMs.toFixed(2)),
      readMs: Number(this.lastReadMs.toFixed(2)),
      presentMs: Number(this.lastPresentMs.toFixed(2)),
      output: this.lastOutput,
      segRead: this.lastSegRead ? 1 : 0,
      gbufferVersion: this.gbufferVersion,
      doppler: ds.active ? 'gpu-deferred' : 'idle',
      dopplerMs: ds.lastMs,
      dopplerBoxPct: ds.boxPct,
      dopplerIndependent: ds.independentPasses,
      gpu: 'webgl2',
    };
  }

  dopplerStats(): DeferredDopplerStats {
    return this.doppler.stats();
  }

  /**
   * Independent Deferred Doppler Shading Stage: executes physical Color Doppler calculations
   * (acoustic shadow gate, gain blooming, 8-pulse Kasai packet autocorrelation, regression wall filter,
   * resolution-cell averaging, Nyquist aliasing, and circular phasor persistence) directly on GPU
   * against the resident Polar G-Buffer WITHOUT re-running B-mode anatomical reconstruction.
   */
  shadeDoppler(req: DeferredDopplerRequest): boolean {
    if (this.disposed || this.contextLost) return false;
    return this.doppler.shade(this.gbuffer, this.vao, req);
  }

  /** Reset GPU-resident deferred Doppler circular phasor history (e.g. modality change). */
  resetDopplerHistory(): void {
    this.doppler.resetHistory();
  }

  /** Reset transient history/present state so a shared QA renderer starts each parity check cleanly. */
  resetSessionState(): void {
    this.histValid = false;
    this.preRefCursor = 0;
    this.preRefValidCount = 0;
    this.preRefEpoch = -1;
    this.lastRefinerRan = false;
    this.packedFresh = false;
    this.gbufferReady = false;
    this.doppler.onGBufferResize();
    this.doppler.clearCine();
  }

  /** Synchronize the WebGL2 command queue for accurate hardware GPU timing in QA benchmarks. */
  finishGpu(): void {
    if (!this.disposed && !this.contextLost) this.gl.finish();
  }

  /**
   * Direct FP32 readback of the last EchoRealNet-GL v11 output (`fbRefOut`, R32F) for hardware parity QA.
   * Returns false if the refiner did not execute on the last frame or context is unavailable.
   */
  readLastRefinerOutput(out: Float32Array): boolean {
    const gl = this.gl;
    const t = this.targets;
    if (this.disposed || this.contextLost || !this.lastRefinerRan || !t.fbRefOut) return false;
    const n = t.w * t.h;
    if (out.length < n) return false;
    if (this.histUpload.length !== n * 4) this.histUpload = new Float32Array(n * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbRefOut);
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    gl.readPixels(0, 0, t.w, t.h, gl.RGBA, gl.FLOAT, this.histUpload);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (gl.isContextLost()) return false;
    for (let i = 0; i < n; i++) out[i] = this.histUpload[i * 4]!;
    return true;
  }

  captureDopplerCine(frameId: number): void {
    if (!this.disposed && !this.contextLost) this.doppler.captureCineBox(frameId);
  }

  /**
   * Optional on-demand readback of the shaded Doppler ROI box for verification or freeze snapshots
   * (`ColorFieldDriver.readbackDeferredGpu`); `powOut` takes the colour power the CPU overlay blends like the present pass.
   */
  readbackDopplerBox(
    spec: PolarFrameSpec,
    scaleMps: number,
    baselineShiftMps: number,
    velOut: Float32Array,
    varOut: Float32Array,
    powOut?: Float32Array,
    frameId?: number,
  ): boolean {
    if (this.disposed || this.contextLost) return false;
    return this.doppler.readbackBox(spec, scaleMps, baselineShiftMps, velOut, varOut, powOut, frameId);
  }

  /**
   * Lets go of the GPU: a live renderer deletes its objects and gives its context back (decision 172). A lost one took
   * every object with it, and deleting them once the context is restored only raises INVALID_OPERATION ("object does not
   * belong to this context"): it gives back the context alone, unless the recovery has built the next renderer on it,
   * restored (`keepContext`).
   */
  dispose(keepContext = false): void {
    if (this.disposed) return;
    this.disposed = true;
    const gl = this.gl;
    const canvas = gl.canvas as EventTarget | undefined;
    if (canvas && typeof canvas.removeEventListener === 'function') {
      if (this.onContextLost) canvas.removeEventListener('webglcontextlost', this.onContextLost);
      if (this.onContextRestored)
        canvas.removeEventListener('webglcontextrestored', this.onContextRestored);
    }
    this.onContextLost = this.onContextRestored = null;
    this.gbufferReady = false;
    this.histValid = false;
    this.preRefCursor = 0;
    this.preRefValidCount = 0;
    this.preRefEpoch = -1;
    this.lastRefinerRan = false;
    this.packedFresh = false;
    if (this.lostByEvent || gl.isContextLost()) {
      if (!keepContext) giveBackLostContext(gl);
      return;
    }
    for (const p of [
      ...this.passAVariants.values(),
      this.progA,
      this.progASide,
      this.progL,
      this.progP,
      this.progR,
      this.progB,
      this.progC,
      this.progD,
      this.progLog,
      this.progSri,
      this.progRefC1,
      this.progRefConv16,
      this.progRefDown,
      this.progRefFuse,
      this.progRefHead,
      this.progConsole,
      this.progPresent,
      this.progNoiseA,
      this.progNoiseL,
    ]) {
      if (p) gl.deleteProgram(p);
    }
    this.doppler.dispose();
    this.uploads.dispose();
    gl.deleteTexture(this.paramsTex);
    gl.deleteTexture(this.noiseTex);
    gl.deleteTexture(this.psfTex);
    gl.deleteTexture(this.noiseKernelTex);
    if (this.refWeightsTex) {
      gl.deleteTexture(this.refWeightsTex);
      this.refWeightsTex = null;
    }
    this.progRefC1 =
      this.progRefConv16 =
      this.progRefDown =
      this.progRefFuse =
      this.progRefHead =
        null;
    this.ur1 = this.ur16 = this.urd = this.urf = this.urh = null;
    this.refinerReady = false;
    this.refinerFailed = false;
    this.targets.dispose();
    this.psfKeyUploaded = this.noiseKernelKey = '';
    this.noiseSeed = NaN;
    (gl.getExtension('WEBGL_lose_context') as { loseContext: () => void } | null)?.loseContext();
  }

  private clearGlErrors(): void {
    const gl = this.gl as WebGL2RenderingContext & { getError?: () => number; NO_ERROR?: number };
    if (typeof gl.getError !== 'function') return;
    const noErr = gl.NO_ERROR ?? 0;
    for (let i = 0; i < 8 && gl.getError() !== noErr; i++) {
      // drain queued errors before transactional readback / upload
    }
  }

  private glHasError(): boolean {
    const gl = this.gl as WebGL2RenderingContext & { getError?: () => number; NO_ERROR?: number };
    if (typeof gl.getError !== 'function') return false;
    return gl.getError() !== (gl.NO_ERROR ?? 0);
  }

  /**
   * Lazily checks 4-MRT + texture unit limits, allocates the 4-MRT RGBA32F feature banks, compiles the 5
   * EchoRealNet-GL v11 programs, and uploads the 37x97 RGBA32F conv weights texture on the first HD frame.
   * Cleanly falls back to physical B-mode (`false`) on capability shortfalls or mid-frame context loss.
   */
  private ensureRefinerInitialized(): boolean {
    if (this.refinerReady && this.targets.refinerAllocated) return true;
    if (this.refinerFailed || this.contextLost) return false;
    const gl = this.gl;
    try {
      const maxDrawBuffers = gl.getParameter(gl.MAX_DRAW_BUFFERS) as number;
      const maxColorAttachments = gl.getParameter(gl.MAX_COLOR_ATTACHMENTS) as number;
      const maxTexUnits = gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS) as number;
      if (maxDrawBuffers < 4 || maxColorAttachments < 4 || maxTexUnits < 12) {
        this.refinerFailed = true;
        return false;
      }
      if (!this.targets.ensureRefiner()) {
        // Transient feature-bank allocation failure falls back cleanly for this frame without
        // permanently disabling HD if resources become available later.
        return false;
      }
      if (!this.refinerReady) {
        if (!this.progRefC1) this.progRefC1 = buildProgram(gl, GLSL_VERT, GLSL_REFINER_C1_FRAG);
        if (!this.progRefConv16)
          this.progRefConv16 = buildProgram(gl, GLSL_VERT, GLSL_REFINER_CONV16_FRAG);
        if (!this.progRefDown) this.progRefDown = buildProgram(gl, GLSL_VERT, GLSL_REFINER_DOWN_FRAG);
        if (!this.progRefFuse) this.progRefFuse = buildProgram(gl, GLSL_VERT, GLSL_REFINER_FUSE_FRAG);
        if (!this.progRefHead) this.progRefHead = buildProgram(gl, GLSL_VERT, GLSL_REFINER_HEAD_FRAG);
        const ur1 = uniformLocations(gl, this.progRefC1, REFINER_C1_UNIFORMS);
        const ur16 = uniformLocations(gl, this.progRefConv16, REFINER_CONV16_UNIFORMS);
        const urd = uniformLocations(gl, this.progRefDown, REFINER_DOWN_UNIFORMS);
        const urf = uniformLocations(gl, this.progRefFuse, REFINER_FUSE_UNIFORMS);
        const urh = uniformLocations(gl, this.progRefHead, REFINER_HEAD_UNIFORMS);
        this.ur1 = ur1;
        this.ur16 = ur16;
        this.urd = urd;
        this.urf = urf;
        this.urh = urh;

        if (!this.refWeightsTex) {
          this.clearGlErrors();
          gl.activeTexture(gl.TEXTURE0 + UPLOAD_UNIT);
          const weightsTex = makeTexture2D(gl);
          if (!weightsTex) throw new Error('failed to create refiner weights texture');
          gl.texImage2D(
            gl.TEXTURE_2D,
            0,
            gl.RGBA32F,
            REFINER_WEIGHT_TEX_W,
            REFINER_WEIGHT_TEX_H,
            0,
            gl.RGBA,
            gl.FLOAT,
            getRefinerWeightsTexels(),
          );
          gl.bindTexture(gl.TEXTURE_2D, null);
          if (this.contextLost || this.glHasError()) {
            gl.deleteTexture(weightsTex);
            return false;
          }
          this.refWeightsTex = weightsTex;
        }
        if (this.contextLost || !this.refWeightsTex) return false;

        // Texture unit ownership strictly avoids units 0 (uParams), 1 (uNoise), and UPLOAD_UNIT (9).
        gl.useProgram(this.progRefC1);
        gl.uniform1i(ur1.uLog, 2);
        gl.uniform1i(ur1.uPrev1, 3);
        gl.uniform1i(ur1.uPrev2, 4);
        gl.uniform1i(ur1.uPrev3, 5);
        gl.uniform1i(ur1.uWeights, 6);

        gl.useProgram(this.progRefConv16);
        gl.uniform1i(ur16.uH0, 2);
        gl.uniform1i(ur16.uH1, 3);
        gl.uniform1i(ur16.uH2, 4);
        gl.uniform1i(ur16.uH3, 5);
        gl.uniform1i(ur16.uWeights, 6);

        gl.useProgram(this.progRefDown);
        gl.uniform1i(urd.uH0, 2);
        gl.uniform1i(urd.uH1, 3);
        gl.uniform1i(urd.uH2, 4);
        gl.uniform1i(urd.uH3, 5);

        gl.useProgram(this.progRefFuse);
        gl.uniform1i(urf.uSkip0, 2);
        gl.uniform1i(urf.uSkip1, 3);
        gl.uniform1i(urf.uSkip2, 4);
        gl.uniform1i(urf.uSkip3, 5);
        gl.uniform1i(urf.uCoarse0, 6);
        gl.uniform1i(urf.uCoarse1, 7);
        gl.uniform1i(urf.uCoarse2, 8);
        gl.uniform1i(urf.uCoarse3, 10);
        gl.uniform1i(urf.uWeights, 11);

        gl.useProgram(this.progRefHead);
        gl.uniform1i(urh.uLog, 2);
        gl.uniform1i(urh.uH0, 3);
        gl.uniform1i(urh.uH1, 4);
        gl.uniform1i(urh.uH2, 5);
        gl.uniform1i(urh.uH3, 6);
        gl.uniform1i(urh.uWeights, 7);
        this.refinerReady = true;
      }
      return true;
    } catch {
      if (this.contextLost) return false;
      this.refinerFailed = true;
      this.targets.disposeRefiner();
      for (const p of [
        this.progRefC1,
        this.progRefConv16,
        this.progRefDown,
        this.progRefFuse,
        this.progRefHead,
      ]) {
        if (p) gl.deleteProgram(p);
      }
      if (this.refWeightsTex) {
        gl.deleteTexture(this.refWeightsTex);
        this.refWeightsTex = null;
      }
      this.progRefC1 =
        this.progRefConv16 =
        this.progRefDown =
        this.progRefFuse =
        this.progRefHead =
          null;
      this.ur1 = this.ur16 = this.urd = this.urf = this.urh = null;
      return false;
    }
  }

  private setFilmUniforms(
    u: {
      uFilmG0: WebGLUniformLocation | null;
      uFilmG1: WebGLUniformLocation | null;
      uFilmG2: WebGLUniformLocation | null;
      uFilmG3: WebGLUniformLocation | null;
      uFilmB0: WebGLUniformLocation | null;
      uFilmB1: WebGLUniformLocation | null;
      uFilmB2: WebGLUniformLocation | null;
      uFilmB3: WebGLUniformLocation | null;
    },
    layerIdx: number,
  ): void {
    const gl = this.gl;
    const g = this.refFilm.gamma;
    const b = this.refFilm.beta;
    const o = layerIdx * 16;
    gl.uniform4f(u.uFilmG0, g[o]!, g[o + 1]!, g[o + 2]!, g[o + 3]!);
    gl.uniform4f(u.uFilmG1, g[o + 4]!, g[o + 5]!, g[o + 6]!, g[o + 7]!);
    gl.uniform4f(u.uFilmG2, g[o + 8]!, g[o + 9]!, g[o + 10]!, g[o + 11]!);
    gl.uniform4f(u.uFilmG3, g[o + 12]!, g[o + 13]!, g[o + 14]!, g[o + 15]!);
    gl.uniform4f(u.uFilmB0, b[o]!, b[o + 1]!, b[o + 2]!, b[o + 3]!);
    gl.uniform4f(u.uFilmB1, b[o + 4]!, b[o + 5]!, b[o + 6]!, b[o + 7]!);
    gl.uniform4f(u.uFilmB2, b[o + 8]!, b[o + 9]!, b[o + 10]!, b[o + 11]!);
    gl.uniform4f(u.uFilmB3, b[o + 12]!, b[o + 13]!, b[o + 14]!, b[o + 15]!);
  }

  private ensureNoise(seed: number): void {
    if (this.noiseSeed === seed) return;
    uploadNoiseLattice3D(this.gl, this.noiseTex, seed);
    this.noiseSeed = seed;
  }

  private ensurePsf(scene: Scene, spec: PolarFrameSpec): void {
    const { frequencyMHz, harmonics, windowAttenuation } = scene.physics;
    const bw = effectiveBeamWidthBoost(scene.physics.beamWidth, windowAttenuation, harmonics);
    const lobes = effectiveSideLobeDb(scene.physics.sideLobe, windowAttenuation, harmonics);
    const sg = scene.scatterGpu;
    if (sg) {
      const k = sg.kernels(spec, frequencyMHz, harmonics, bw, lobes);
      if (this.psfKeyUploaded === k.key) return;
      uploadKernelTable(this.gl, this.psfTex, k, spec);
      this.psfKeyUploaded = k.key;
      return;
    }
    const key = psfKey(spec, frequencyMHz, harmonics, bw, lobes);
    if (this.psfKeyUploaded === key) return;
    uploadKernelTable(
      this.gl,
      this.psfTex,
      buildPsfKernels(spec, frequencyMHz, harmonics, bw, lobes),
      spec,
    );
    this.psfKeyUploaded = key;
  }

  private ensureNoiseKernels(spec: PolarFrameSpec, settings: AcquisitionSettings): void {
    const k = buildNoiseKernelsCached(spec, settings);
    if (this.noiseKernelKey === k.key) return;
    uploadKernelTable(this.gl, this.noiseKernelTex, k, spec);
    this.noiseKernelKey = k.key;
  }

  private passAFor(scene: Scene): WebGLProgram {
    const sg = scene.scatterGpu;
    if (!sg) return this.progA;
    const key = sg.key;
    let prog = this.passAVariants.get(key);
    if (!prog) {
      const gl = this.gl;
      prog = buildProgram(
        gl,
        GLSL_VERT,
        `${this.common}#define SCATTER_FIELD\n${GLSL_HEART}${GLSL_THORAX}${sg.glsl}${GLSL_PASS_A_MAIN}`,
      );
      initPassAUniforms(gl, prog);
      this.passAVariants.set(key, prog);
    }
    return prog;
  }

  private bindAt(unit: number, tex: WebGLTexture | null): void {
    this.gl.activeTexture(this.gl.TEXTURE0 + unit);
    this.gl.bindTexture(this.gl.TEXTURE_2D, tex);
  }

  private formEnvelope(scene: Scene, beam: BeamFrame, spec: PolarFrameSpec): void {
    const gl = this.gl;
    const t = this.targets;
    const w = spec.samples,
      h = spec.lines;
    this.ensureNoise(scene.physics.seed);
    if (t.ensure(w, h)) {
      this.histValid = false;
      this.preRefCursor = 0;
      this.preRefValidCount = 0;
      this.preRefEpoch = -1;
      this.lastRefinerRan = false;
      this.packedFresh = false;
      this.gbufferReady = false;
      this.doppler.onGBufferResize();
    }
    if (this.contextLost || !t.fbA) return;
    this.ensurePsf(scene, spec);
    const progSide = spec.elevationSamples > 1 ? this.progASide : null;
    const progA = this.passAFor(scene);
    packScene(scene, beam, spec, this.packed);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.paramsTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, PARAM_TEXELS, 1, gl.RGBA, gl.FLOAT, this.packed.data);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_3D, this.noiseTex);
    gl.viewport(0, 0, w, h);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.vao);

    // Pass A side planes (lightweight single RGBA16F target)
    if (progSide) {
      gl.useProgram(progSide);
      gl.uniform1f(this.uElevKSide, -1);
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbS0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.uniform1f(this.uElevKSide, 1);
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbS1);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // Pass A central plane
    gl.useProgram(progA);
    const uElevK = progA === this.progA ? this.uElevK : gl.getUniformLocation(progA, 'uElevK');
    scene.scatterGpu?.frame(gl, progA, scene.physics);
    gl.uniform1f(uElevK, 0);
    this.bindAt(4, t.texS0);
    this.bindAt(5, t.texS1);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbA);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Pass L: pencil transmission, pleural entry index and body-sample count
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbL);
    gl.useProgram(this.progL);
    this.bindAt(2, t.texA0);
    this.bindAt(3, t.texA1);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Pass P: beam-width averaged transmission
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbP);
    gl.useProgram(this.progP);
    this.bindAt(2, t.texA0);
    this.bindAt(3, t.texL0);
    this.bindAt(4, t.texMineralL);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Pass R reuses P's pencil mineral texture at unit 4. The other
    // inputs stay bound for B. The bisections run once per ray.
    gl.viewport(0, 0, 1, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbPleura);
    gl.useProgram(this.progR);
    this.bindAt(2, t.texP0);
    this.bindAt(3, t.texA1);
    this.bindAt(7, t.texL0);
    this.bindAt(9, t.texMineralP);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.viewport(0, 0, w, h);

    // Pass B: complex signal + structure/tissue/segment ids
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbB);
    gl.useProgram(this.progB);
    this.bindAt(4, t.texS0);
    this.bindAt(5, t.texS1);
    this.bindAt(6, t.texA2);
    this.bindAt(8, t.texA3);
    this.bindAt(10, this.psfTex);
    this.bindAt(11, t.texPleuralRay);
    this.bindAt(12, t.texPleuralPath);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Pass C: axial PSF
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbC);
    gl.useProgram(this.progC);
    this.bindAt(2, t.texB0);
    this.bindAt(3, this.psfTex);
    this.bindAt(4, t.texB2);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Pass D: lateral PSF and compounded envelope
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbD);
    gl.useProgram(this.progD);
    gl.uniform1f(this.uLooksD, scene.scatterGpu?.looks ?? COMPOUND_LOOKS);
    this.bindAt(2, t.texC0);
    this.bindAt(3, this.psfTex);
    this.bindAt(4, t.texC1);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    for (let u = 2; u <= 12; u++) this.bindAt(u, null);
    // Polar G-Buffer (texD0 exact transmission + texB1 structure/tissue IDs) is now fresh on GPU
    this.gbufferReady = true;
    this.gbufferVersion++;
  }

  render(
    scene: Scene,
    beam: BeamFrame,
    spec: PolarFrameSpec,
    _phase: number,
    out: PolarFrame,
  ): void {
    if (this.disposed) throw new Error('Webgl2Renderer used after dispose');
    if (this.contextLost) return;
    const t0 = performance.now();
    const gl = this.gl;
    const t = this.targets;
    const w = spec.samples,
      h = spec.lines;
    this.formEnvelope(scene, beam, spec);
    if (this.contextLost || !t.fbA) return;
    out.timeS = scene.physics.timeS;
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    const tRead = performance.now();
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.FLOAT, t.readAmp);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbB);
    gl.readBuffer(gl.COLOR_ATTACHMENT1);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, t.readIds);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const tDone = performance.now();
    this.lastGpuMs = tRead - t0;
    this.lastReadMs = tDone - tRead;
    if (this.contextLost) return;
    const n = w * h;
    const amp = out.amplitude,
      tr = out.transmission,
      st = out.structure,
      ti = out.tissue,
      sg = out.segment;
    const doppler = out.dopplerTransmission ??= new Float32Array(n);
    const ra = t.readAmp,
      ri = t.readIds;
    for (let i = 0; i < n; i++) {
      amp[i] = ra[i * 4]!;
      tr[i] = ra[i * 4 + 1]!;
      doppler[i] = ra[i * 4 + 2]!;
      st[i] = ri[i * 4]!;
      ti[i] = ri[i * 4 + 1]!;
      sg[i] = ri[i * 4 + 3]!;
    }
    this.packedFresh = false;
    out.amplitudeAvailable = true;
    this.lastOutput = 'float';
    this.lastMs = performance.now() - t0;
  }

  renderDisplay(
    scene: Scene,
    beam: BeamFrame,
    spec: PolarFrameSpec,
    _phase: number,
    out: PolarFrame,
    _hints: RenderHints | undefined,
    con: DisplayConsole,
    display: Uint8ClampedArray,
  ): boolean {
    const gl = this.gl;
    if (this.contextLost) return false;
    const t0 = performance.now();
    const t = this.targets;
    const w = spec.samples,
      h = spec.lines;
    this.formEnvelope(scene, beam, spec);
    if (this.contextLost || !t.fbA) return false;
    out.timeS = scene.physics.timeS;
    const s = con.settings;
    this.uploads.ensureCompensation(s, spec);
    let useHistory = con.state.gpuHistory && this.histValid && s.persistence > 0;
    if (!con.state.gpuHistory && s.persistence > 0 && con.state.prev?.length === w * h) {
      this.uploadHistory(con.state.prev, w, h);
      useHistory = true;
    }
    // Synchronize the decoupled 4-frame pre-refiner history ring independently of persistence.
    if (!con.state.refinerHistory) con.state.refinerHistory = createRefinerHistory();
    const refHist = con.state.refinerHistory;
    if (!con.state.gpuRefinerHistory) {
      if (refHist.valid > 0 && refHist.length === w * h) {
        this.uploadPreRefRing(refHist, w, h);
      } else {
        this.preRefCursor = 0;
        this.preRefValidCount = 0;
        this.preRefEpoch = refHist.epoch;
      }
    } else if (refHist.epoch !== this.preRefEpoch || refHist.length !== w * h) {
      // GPU held authoritative ownership, but GPU ring was reset/resized (e.g. resetSessionState or
      // equal-area geometry change): never upload stale/empty CPU slots; start clean with valid=0.
      resetRefinerHistory(refHist);
      con.state.gpuRefinerHistory = false;
      this.preRefCursor = 0;
      this.preRefValidCount = 0;
      this.preRefEpoch = refHist.epoch;
    }
    // Receiver noise: axial + lateral passes
    this.ensureNoiseKernels(spec, s);
    gl.viewport(0, 0, w, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbNA);
    gl.useProgram(this.progNoiseA);
    gl.uniform1i(this.una.uSamples, w);
    gl.uniform1ui(this.una.uSeed, con.state.seed >>> 0);
    gl.uniform1f(this.una.uNoisePosition, receiverNoisePosition(out.timeS, con.state.frameIndex));
    this.bindAt(2, this.noiseKernelTex);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbNL);
    gl.useProgram(this.progNoiseL);
    gl.uniform1i(this.unl.uLines, h);
    gl.uniform1f(this.unl.uSectorRad, spec.sectorRad);
    this.bindAt(2, t.texNA);
    this.bindAt(3, this.noiseKernelTex);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Console pass 1 + 1b: mirror echo, local SNR and I/Q detection, log compression, optional SRI.
    // Writes the post-SRI (or post-log when SRI=0) polar intensity into the 4-slot ring `fbPreRef[writeSlot]`
    // so up to 3 predecessors stay resident in `texPreRef[(writeSlot + 3/2/1) & 3]` with zero copy!
    const sri = s.sri && s.sri > 0 ? Math.min(1, s.sri) : 0;
    const runSri = sri > 0 && h >= 3 && w >= 3;
    const writeSlot = this.preRefCursor;
    gl.bindFramebuffer(gl.FRAMEBUFFER, runSri ? t.fbLog : t.fbPreRef[writeSlot]);
    gl.useProgram(this.progLog);
    gl.uniform1i(this.ul.uSamples, w);
    gl.uniform1f(this.ul.uDepthCm, spec.depthCm);
    gl.uniform1f(this.ul.uDynRange, s.dynamicRangeDb);
    gl.uniform1f(this.ul.uMirror, con.mirror ?? 0);
    gl.uniform1f(this.ul.uHarm, s.harmonics ? 1 : 0);
    gl.uniform1f(this.ul.uTxGain, bmodeEchoGain(s));
    gl.uniform1f(this.ul.uPulseFwhmMm, axialFwhmMm(s.frequencyMHz, s.harmonics));
    this.bindAt(2, t.texD0);
    this.bindAt(3, this.uploads.compTex);
    this.bindAt(4, t.texNL);
    this.bindAt(5, t.texB1);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    if (runSri) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbPreRef[writeSlot]);
      gl.useProgram(this.progSri);
      gl.uniform1i(this.us.uSamples, w);
      gl.uniform1i(this.us.uLines, h);
      gl.uniform1f(this.us.uSri, sri);
      this.bindAt(2, t.texLog);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // Console pass 1c: EchoRealNet-GL v11 16-ch 4-MRT 8-pass polar U-Net + 4-frame ring + Beam FiLM
    const refStrength =
      s.neuralRefiner !== undefined && Number.isFinite(s.neuralRefiner) && s.neuralRefiner > 0
        ? Math.min(1, s.neuralRefiner)
        : 0;
    const runRefiner = refStrength > 0 && h >= 3 && w >= 3;
    const preRefTex = t.texPreRef[writeSlot];
    let refinerRan = false;
    if (runRefiner) {
      if (!this.ensureRefinerInitialized()) {
        if (this.contextLost) return false;
      } else {
        refinerRan = true;
        const ur1 = this.ur1!;
        const ur16 = this.ur16!;
        const urd = this.urd!;
        const urf = this.urf!;
        const urh = this.urh!;
        const refWeightsTex = this.refWeightsTex!;
        const cw = t.cw;
        const ch = t.ch;
        const validCnt = this.preRefValidCount;
        const prev1Tex = validCnt >= 1 ? t.texPreRef[(writeSlot + 3) & 3]! : preRefTex;
        const prev2Tex = validCnt >= 2 ? t.texPreRef[(writeSlot + 2) & 3]! : preRefTex;
        const prev3Tex = validCnt >= 3 ? t.texPreRef[(writeSlot + 1) & 3]! : preRefTex;

        computeRefinerFilm(
          s.neuralStyle,
          {
            harmonics: s.harmonics,
            frequencyMHz: s.frequencyMHz,
            depthCm: spec.depthCm,
            focusCm: s.focusCm,
          },
          this.refFilm,
        );

        // Pass 1 (enc1): 8 physics-only polar channels -> 16ch 4-MRT + FiLM(0) -> fbRefSkip
        gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbRefSkip);
        gl.useProgram(this.progRefC1!);
        gl.uniform1i(ur1.uSamples, w);
        gl.uniform1i(ur1.uLines, h);
        gl.uniform1i(ur1.uValidCount, validCnt);
        this.setFilmUniforms(ur1, 0);
        this.bindAt(2, preRefTex);
        this.bindAt(3, prev1Tex);
        this.bindAt(4, prev2Tex);
        this.bindAt(5, prev3Tex);
        this.bindAt(6, refWeightsTex);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        // Pass 2 (down): exact 2x2 avg-pool at half-res (cw x ch) -> fbRefCoarseA
        gl.viewport(0, 0, cw, ch);
        gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbRefCoarseA);
        gl.useProgram(this.progRefDown!);
        gl.uniform1i(urd.uSrcSamples, w);
        gl.uniform1i(urd.uSrcLines, h);
        this.bindAt(2, t.texRefSkip[0]);
        this.bindAt(3, t.texRefSkip[1]);
        this.bindAt(4, t.texRefSkip[2]);
        this.bindAt(5, t.texRefSkip[3]);
        this.bindAt(6, null);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        // Passes 3..6 (bot1 d=1, bot2 d=2, bot3 d=4, bot4 d=1): half-res 16->16 4-MRT bottleneck
        gl.useProgram(this.progRefConv16!);
        gl.uniform1i(ur16.uSamples, cw);
        gl.uniform1i(ur16.uLines, ch);
        this.bindAt(6, refWeightsTex);

        gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbRefCoarseB);
        gl.uniform1i(ur16.uLayerRow, REFINER_ROW_BOT1);
        gl.uniform1i(ur16.uDilation, 1);
        this.setFilmUniforms(ur16, 1);
        this.bindAt(2, t.texRefCoarseA[0]);
        this.bindAt(3, t.texRefCoarseA[1]);
        this.bindAt(4, t.texRefCoarseA[2]);
        this.bindAt(5, t.texRefCoarseA[3]);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbRefCoarseA);
        gl.uniform1i(ur16.uLayerRow, REFINER_ROW_BOT2);
        gl.uniform1i(ur16.uDilation, 2);
        this.setFilmUniforms(ur16, 2);
        this.bindAt(2, t.texRefCoarseB[0]);
        this.bindAt(3, t.texRefCoarseB[1]);
        this.bindAt(4, t.texRefCoarseB[2]);
        this.bindAt(5, t.texRefCoarseB[3]);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbRefCoarseB);
        gl.uniform1i(ur16.uLayerRow, REFINER_ROW_BOT3);
        gl.uniform1i(ur16.uDilation, 4);
        this.setFilmUniforms(ur16, 3);
        this.bindAt(2, t.texRefCoarseA[0]);
        this.bindAt(3, t.texRefCoarseA[1]);
        this.bindAt(4, t.texRefCoarseA[2]);
        this.bindAt(5, t.texRefCoarseA[3]);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbRefCoarseA);
        gl.uniform1i(ur16.uLayerRow, REFINER_ROW_BOT4);
        gl.uniform1i(ur16.uDilation, 1);
        this.setFilmUniforms(ur16, 4);
        this.bindAt(2, t.texRefCoarseB[0]);
        this.bindAt(3, t.texRefCoarseB[1]);
        this.bindAt(4, t.texRefCoarseB[2]);
        this.bindAt(5, t.texRefCoarseB[3]);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        // Pass 7 (fuse): restore full-res viewport, 4-tap bilinear up + 32->16 1x1 + FiLM(5) -> fbRefFuse
        gl.viewport(0, 0, w, h);
        gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbRefFuse);
        gl.useProgram(this.progRefFuse!);
        gl.uniform1i(urf.uSamples, w);
        gl.uniform1i(urf.uLines, h);
        gl.uniform1i(urf.uCoarseSamples, cw);
        gl.uniform1i(urf.uCoarseLines, ch);
        this.setFilmUniforms(urf, 5);
        this.bindAt(2, t.texRefSkip[0]);
        this.bindAt(3, t.texRefSkip[1]);
        this.bindAt(4, t.texRefSkip[2]);
        this.bindAt(5, t.texRefSkip[3]);
        this.bindAt(6, t.texRefCoarseA[0]);
        this.bindAt(7, t.texRefCoarseA[1]);
        this.bindAt(8, t.texRefCoarseA[2]);
        this.bindAt(10, t.texRefCoarseA[3]);
        this.bindAt(11, refWeightsTex);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        this.bindAt(8, null);
        this.bindAt(10, null);
        this.bindAt(11, null);

        // Pass 8 (head): 16->1 1x1 + per-style scale/bias + softsign bounded residual -> R32F (fbRefOut)
        gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbRefOut);
        gl.useProgram(this.progRefHead!);
        gl.uniform1f(urh.uStrength, refStrength);
        gl.uniform1f(urh.uHeadScale, this.refFilm.headScale);
        gl.uniform1f(urh.uHeadBias, this.refFilm.headBias);
        this.bindAt(2, preRefTex);
        this.bindAt(3, t.texRefFuse[0]);
        this.bindAt(4, t.texRefFuse[1]);
        this.bindAt(5, t.texRefFuse[2]);
        this.bindAt(6, t.texRefFuse[3]);
        this.bindAt(7, refWeightsTex);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        this.bindAt(7, null);
      }
    }

    // Console pass 2: noise-gated 2D edge enhancement + persistence + grey map
    const next = this.histCurrent === 0 ? 1 : 0;
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbConsole[next]);
    gl.useProgram(this.progConsole);
    const u = this.uc;
    gl.uniform1i(u.uSamples, w);
    gl.uniform1i(u.uLines, h);
    gl.uniform1f(u.uEdge, s.edgeEnhance > 0 ? s.edgeEnhance * 0.8 : 0);
    gl.uniform1f(u.uPersist, useHistory ? s.persistence : 0);
    gl.uniform1i(
      u.uGrayMap,
      s.grayMap === 's-curve'
        ? 1
        : s.grayMap === 'high-contrast'
          ? 2
          : s.grayMap === 'clinical'
            ? 3
            : s.grayMap === 'vivid'
              ? 4
              : 0,
    );
    this.bindAt(2, refinerRan ? t.texRefOut : preRefTex);
    this.bindAt(3, t.texD0);
    this.bindAt(4, t.texB1);
    this.bindAt(5, t.texHist[this.histCurrent]);
    this.bindAt(6, t.texL0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    for (let unit = 2; unit <= 6; unit++) this.bindAt(unit, null);

    const readSeg = con.needSegments !== false;
    gl.readBuffer(gl.COLOR_ATTACHMENT1);
    const tRead = performance.now();
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, t.readPacked);
    if (con.needAmplitude) {
      // AMM uses the native post-PSF pleural signal, before gain, log and display effects.
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbD);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.FLOAT, t.readAmp);
    }
    if (readSeg) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbB);
      gl.readBuffer(gl.COLOR_ATTACHMENT1);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, t.readIds);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const tDone = performance.now();
    this.lastGpuMs = tRead - t0;
    this.lastReadMs = tDone - tRead;
    if (this.contextLost) return false;
    const n = w * h;
    const rp = t.readPacked;
    out.amplitudeAvailable = !!con.needAmplitude;
    const st = out.structure,
      ti = out.tissue,
      tr = out.transmission,
      sg = out.segment;
    const doppler = out.dopplerTransmission ??= new Float32Array(n);
    let haveIds = readSeg;
    for (let i = 0, o = 0; i < n; i++, o += 4) {
      const structure = rp[o + 1]!, tissue = rp[o + 2]!, code = rp[o + 3]!;
      display[i] = rp[o]!;
      if (con.needAmplitude) out.amplitude[i] = t.readAmp[o]!;
      st[i] = structure % STRUCTURE_STRIDE;
      ti[i] = tissue % TISSUE_STRIDE;
      tr[i] = TRANS_DECODE[code]!;
      let txCode = packedDopplerCode(structure, tissue, code);
      if (txCode < 0) {
        // Rare off-axis mineral paths can exceed the signed packed range. Never
        // clip T11 to the B-mode code, even in the quantized frozen fallback.
        if (!haveIds) {
          const start = performance.now();
          gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbB);
          gl.readBuffer(gl.COLOR_ATTACHMENT1);
          gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, t.readIds);
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          this.lastReadMs += performance.now() - start;
          if (this.contextLost) return false;
          haveIds = true;
        }
        txCode = t.readIds[o + 2]!;
      }
      doppler[i] = TRANS_DECODE[txCode]!;
      sg[i] = readSeg ? t.readIds[o + 3]! : 0;
    }
    // Commit console and ring state atomically ONLY after every GPU readback succeeds cleanly.
    this.histCurrent = next;
    this.histValid = true;
    this.preRefCursor = ((writeSlot + 1) & 3) as 0 | 1 | 2 | 3;
    this.preRefValidCount = (this.preRefValidCount < 3 ? this.preRefValidCount + 1 : 3) as 0 | 1 | 2 | 3;
    this.lastRefinerRan = refinerRan;
    this.packedFresh = true;
    con.state.gpuHistory = true;
    con.state.gpuRefinerHistory = true;
    con.state.prev = null;
    refHist.cursor = this.preRefCursor;
    refHist.valid = this.preRefValidCount;
    refHist.length = n;
    refHist.lastFrameId = con.state.frameIndex;
    refHist.lastTimeS = out.timeS ?? NaN;
    con.state.frameIndex++;
    this.lastSegRead = readSeg;
    this.lastOutput = 'display';
    this.lastMs = performance.now() - t0;
    return true;
  }

  present(req: PresentRequest): ImageBitmap | null {
    const gl = this.gl;
    const t = this.targets;
    if (this.contextLost || !this.packedFresh || !t.texPacked) return null;
    const t0 = performance.now();
    const { lut, width: W, height: H, color } = req;
    const canvas = gl.canvas;
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }
    this.uploads.ensureLut(lut, W, H);
    let colorTex: WebGLTexture | null = null;
    if (color) {
      if (color.deferred) {
        colorTex = this.doppler.outputTexture;
      } else {
        this.uploads.ensureColor(color, lut.lines, lut.samples);
        colorTex = this.uploads.colorTex;
      }
      if (colorTex) this.uploads.ensurePolar(lut, W, H);
    }
    const colorActive = color !== null && colorTex !== null;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, W, H);
    gl.bindVertexArray(this.vao);
    gl.useProgram(this.progPresent);
    const u = this.up;
    gl.uniform1i(u.uHeightPx, H);
    gl.uniform1i(u.uLines, lut.lines);
    gl.uniform1i(u.uSamples, lut.samples);
    gl.uniform1i(u.uColorOn, colorActive ? 1 : 0);
    gl.uniform1i(u.uTintMap, tintMapIndex(req.tintMap));
    if (colorActive) {
      const c = color.settings;
      gl.uniform4f(u.uBox, c.boxRMinCm, c.boxRMaxCm, c.boxThetaMinRad, c.boxThetaMaxRad);
      gl.uniform3f(u.uColorMap, c.scaleMps, c.showVariance ? 1 : 0, c.baselineShiftMps ?? 0);
      gl.uniform1i(u.uColorPalette, colorPaletteIndex(c.palette));
    }
    this.bindAt(2, t.texPacked);
    this.bindAt(3, this.uploads.lutTex);
    this.bindAt(4, colorTex ?? this.uploads.colorTex);
    this.bindAt(5, this.uploads.polarTex);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    for (let unit = 2; unit <= 5; unit++) this.bindAt(unit, null);
    if (req.readback) {
      const tmp = new Uint8Array(W * H * 4);
      gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, tmp);
      for (let y = 0; y < H; y++)
        req.readback.set(tmp.subarray((H - 1 - y) * W * 4, (H - y) * W * 4), y * W * 4);
      this.lastPresentMs = performance.now() - t0;
      return null;
    }
    const bitmap =
      typeof OffscreenCanvas !== 'undefined' && canvas instanceof OffscreenCanvas
        ? canvas.transferToImageBitmap()
        : null;
    this.lastPresentMs = performance.now() - t0;
    return bitmap;
  }

  restoreCpuHistory(state: ConsoleState, spec: PolarFrameSpec): void {
    const needPersist = state.gpuHistory;
    const needRef = Boolean(state.gpuRefinerHistory);
    if (!needPersist && !needRef) return;
    const gl = this.gl;
    const t = this.targets;
    const w = spec.samples,
      h = spec.lines;
    const failAll = (): void => {
      state.gpuHistory = false;
      state.gpuRefinerHistory = false;
      state.prev = null;
      if (state.refinerHistory) resetRefinerHistory(state.refinerHistory);
    };
    if (this.contextLost || t.w !== w || t.h !== h) {
      failAll();
      return;
    }
    const n = w * h;
    if (this.histUpload.length !== n * 4) this.histUpload = new Float32Array(n * 4);
    const buf = this.histUpload;
    let nextPrev: Float32Array | null = state.prev;
    if (needPersist && this.histValid) {
      this.clearGlErrors();
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbConsole[this.histCurrent]);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.FLOAT, buf);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (this.contextLost || this.glHasError()) {
        failAll();
        return;
      }
      const prev = new Float32Array(n);
      for (let i = 0; i < n; i++) prev[i] = buf[i * 4]!;
      nextPrev = prev;
    }
    if (needRef) {
      if (!state.refinerHistory) state.refinerHistory = createRefinerHistory();
      const rh = state.refinerHistory;
      if (rh.epoch !== this.preRefEpoch || this.preRefValidCount <= 0) {
        rh.valid = 0;
      } else {
        ensureRefinerHistorySize(rh, n);
        for (let k = 1; k <= this.preRefValidCount; k++) {
          const slot = (this.preRefCursor - k + 4) & 3;
          this.clearGlErrors();
          gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbPreRef[slot]!);
          gl.readBuffer(gl.COLOR_ATTACHMENT0);
          gl.readPixels(0, 0, w, h, gl.RGBA, gl.FLOAT, buf);
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          if (this.contextLost || this.glHasError()) {
            failAll();
            return;
          }
          const dstSlot = rh.frames[slot]!;
          for (let i = 0; i < n; i++) dstSlot[i] = buf[i * 4]!;
        }
        rh.cursor = this.preRefCursor;
        rh.valid = this.preRefValidCount;
        rh.epoch = this.preRefEpoch;
      }
    }
    if (needPersist) state.prev = nextPrev;
    state.gpuHistory = false;
    state.gpuRefinerHistory = false;
  }

  private uploadPreRefRing(hist: RefinerHistory, w: number, h: number): void {
    const n = w * h;
    if (this.preRefUpload.length !== n) this.preRefUpload = new Float32Array(n);
    const gl = this.gl;
    let uploaded = 0;
    for (let k = 1; k <= hist.valid; k++) {
      const slot = (hist.cursor - k + 4) & 3;
      const src = hist.frames[slot];
      if (!src || src.length !== n) break;
      this.preRefUpload.set(src);
      this.clearGlErrors();
      this.bindAt(UPLOAD_UNIT, this.targets.texPreRef[slot]!);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RED, gl.FLOAT, this.preRefUpload);
      if (this.contextLost || this.glHasError()) break;
      uploaded++;
    }
    this.bindAt(UPLOAD_UNIT, null);
    this.preRefCursor = hist.cursor;
    this.preRefValidCount = uploaded as 0 | 1 | 2 | 3;
    this.preRefEpoch = hist.epoch;
  }

  private uploadHistory(prev: Float32Array, w: number, h: number): void {
    const n = w * h;
    if (this.histUpload.length !== n * 4) this.histUpload = new Float32Array(n * 4);
    const buf = this.histUpload;
    buf.fill(0);
    for (let i = 0; i < n; i++) buf[i * 4] = prev[i] ?? 0;
    const gl = this.gl;
    this.bindAt(UPLOAD_UNIT, this.targets.texHist[this.histCurrent]);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.FLOAT, buf);
    this.bindAt(UPLOAD_UNIT, null);
    this.histValid = true;
  }
}

/**
 * Gives back the context of a lost renderer nobody builds on again. The renderer had prevented the default of the loss,
 * asking the browser to restore the context, and a restoration that came after it was let go revived the context with
 * no owner until the GC: a drawing buffer of the canvas's size (3.4 MB at 1024×820, where `present` left it) and one of
 * the contexts the browser allows a worker, which loses the oldest past its limit. Its canvas shrinks to 1×1, so a
 * restoration allocates one pixel, and is released on it; a context restored already is released now.
 */
function giveBackLostContext(gl: WebGL2RenderingContext): void {
  const canvas = gl.canvas as OffscreenCanvas | HTMLCanvasElement | undefined;
  if (!canvas) return;
  canvas.width = 1;
  canvas.height = 1;
  const release = (): void => gl.getExtension('WEBGL_lose_context')?.loseContext();
  const target: EventTarget = canvas;
  if (!gl.isContextLost()) release();
  else if (typeof target.addEventListener === 'function')
    target.addEventListener('webglcontextrestored', release, { once: true });
}

/**
 * Create the GPU renderer on an OffscreenCanvas (worker) or a canvas element (main thread).
 * Returns null when WebGL2 or float render targets are unavailable, and also on software WebGL
 * unless `allowSoftware` is set (decision 53).
 */
export function createWebgl2Renderer(
  canvas?: OffscreenCanvas | HTMLCanvasElement,
  options: { allowSoftware?: boolean } = {},
): { renderer: Webgl2Renderer | null; reason: string } {
  // the context of a canvas made here: a canvas the caller gave, and its context, stay the caller's
  let made: WebGL2RenderingContext | null = null;
  try {
    const c =
      canvas ??
      (typeof OffscreenCanvas !== 'undefined'
        ? new OffscreenCanvas(4, 4)
        : typeof document !== 'undefined'
          ? document.createElement('canvas')
          : null);
    if (!c) return { renderer: null, reason: 'no canvas available' };
    const gl = c.getContext('webgl2', {
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
      premultipliedAlpha: false,
    });
    if (!gl) return { renderer: null, reason: 'WebGL2 unavailable' };
    if (!canvas) made = gl;
    const name = webglRendererName(gl);
    if (!options.allowSoftware && SOFTWARE_GL.test(name)) {
      // eslint-disable-next-line @typescript-eslint/no-unsafe-call, @typescript-eslint/no-unsafe-member-access
      gl.getExtension('WEBGL_lose_context')?.loseContext();
      return { renderer: null, reason: `software WebGL (${name.slice(0, 60)}): CPU tracer` };
    }
    return { renderer: new Webgl2Renderer(gl), reason: 'ok' };
  } catch (e) {
    // the constructor threw (no float targets, a shader that does not compile) after the context was made: it is given
    // back now, not left alive with no owner until the GC (one per failed attempt of the recovery)
    made?.getExtension('WEBGL_lose_context')?.loseContext();
    return { renderer: null, reason: e instanceof Error ? e.message : String(e) };
  }
}
