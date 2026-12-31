import { makeTexture2D } from './glHelpers';
import type { PolarGBuffer } from './deferredDoppler';

/**
 * Owns all polar-grid size-dependent WebGL2 render target textures, framebuffers, and
 * CPU readback buffers for Webgl2Renderer. Reallocates cleanly on resolution changes.
 */
export class GlRenderTargets {
  texA0: WebGLTexture | null = null;
  texA1: WebGLTexture | null = null;
  texA2: WebGLTexture | null = null;
  texA3: WebGLTexture | null = null;
  texS0: WebGLTexture | null = null;
  texS1: WebGLTexture | null = null;
  texB0: WebGLTexture | null = null;
  texB1: WebGLTexture | null = null;
  texB2: WebGLTexture | null = null;
  texL0: WebGLTexture | null = null;
  texP0: WebGLTexture | null = null;
  texPleuralRay: WebGLTexture | null = null;
  texPleuralPath: WebGLTexture | null = null;
  // Pass L: B mineral, fundamental soft pressure and mineral. Pass P: B mineral, full T11.
  texMineralL: WebGLTexture | null = null;
  texMineralP: WebGLTexture | null = null;
  texC0: WebGLTexture | null = null;
  texC1: WebGLTexture | null = null;
  texD0: WebGLTexture | null = null;
  texNA: WebGLTexture | null = null;
  texNL: WebGLTexture | null = null;
  texLog: WebGLTexture | null = null;
  texPreRef: [
    WebGLTexture | null,
    WebGLTexture | null,
    WebGLTexture | null,
    WebGLTexture | null,
  ] = [null, null, null, null];
  texRefSkip: [
    WebGLTexture | null,
    WebGLTexture | null,
    WebGLTexture | null,
    WebGLTexture | null,
  ] = [null, null, null, null];
  texRefFuse: [
    WebGLTexture | null,
    WebGLTexture | null,
    WebGLTexture | null,
    WebGLTexture | null,
  ] = [null, null, null, null];
  texRefCoarseA: [
    WebGLTexture | null,
    WebGLTexture | null,
    WebGLTexture | null,
    WebGLTexture | null,
  ] = [null, null, null, null];
  texRefCoarseB: [
    WebGLTexture | null,
    WebGLTexture | null,
    WebGLTexture | null,
    WebGLTexture | null,
  ] = [null, null, null, null];
  texRefOut: WebGLTexture | null = null;
  texHist: [WebGLTexture | null, WebGLTexture | null] = [null, null];
  texPacked: WebGLTexture | null = null;

  fbA: WebGLFramebuffer | null = null;
  fbS0: WebGLFramebuffer | null = null;
  fbS1: WebGLFramebuffer | null = null;
  fbB: WebGLFramebuffer | null = null;
  fbL: WebGLFramebuffer | null = null;
  fbP: WebGLFramebuffer | null = null;
  fbPleura: WebGLFramebuffer | null = null;
  fbC: WebGLFramebuffer | null = null;
  fbD: WebGLFramebuffer | null = null;
  fbNA: WebGLFramebuffer | null = null;
  fbNL: WebGLFramebuffer | null = null;
  fbLog: WebGLFramebuffer | null = null;
  fbPreRef: [
    WebGLFramebuffer | null,
    WebGLFramebuffer | null,
    WebGLFramebuffer | null,
    WebGLFramebuffer | null,
  ] = [null, null, null, null];
  fbRefSkip: WebGLFramebuffer | null = null;
  fbRefFuse: WebGLFramebuffer | null = null;
  fbRefCoarseA: WebGLFramebuffer | null = null;
  fbRefCoarseB: WebGLFramebuffer | null = null;
  fbRefOut: WebGLFramebuffer | null = null;
  fbConsole: [WebGLFramebuffer | null, WebGLFramebuffer | null] = [null, null];
  refinerAllocated = false;

  w = 0;
  h = 0;
  cw = 0;
  ch = 0;
  readAmp = new Float32Array(0);
  readIds = new Uint8Array(0);
  readPacked = new Uint8Array(0);

  constructor(private readonly gl: WebGL2RenderingContext) {}

  /** Polar G-Buffer view of the GPU-resident B-mode anatomy targets consumed by deferred Doppler passes. */
  gbuffer(ready: boolean, version: number): PolarGBuffer {
    return {
      ready: ready && this.texD0 !== null && this.texB1 !== null,
      w: this.w,
      h: this.h,
      version,
      envTex: this.texD0,
      idsTex: this.texB1,
      packedTex: this.texPacked,
    };
  }

  /** Allocate or resize all polar FBOs and readback buffers. Returns true if reallocated. */
  ensure(w: number, h: number): boolean {
    if (this.w === w && this.h === h && this.fbA) return false;
    this.dispose();
    const gl = this.gl;
    const createdTex: WebGLTexture[] = [];
    const createdFb: WebGLFramebuffer[] = [];
    const mkSized = (
      internal: number,
      format: number,
      type: number,
      tw: number,
      th: number,
    ): WebGLTexture => {
      const t = makeTexture2D(gl);
      if (!t) throw new Error('failed to allocate render target texture');
      createdTex.push(t);
      gl.texImage2D(gl.TEXTURE_2D, 0, internal, tw, th, 0, format, type, null);
      return t;
    };
    const mk = (internal: number, format: number, type: number): WebGLTexture =>
      mkSized(internal, format, type, w, h);
    const mkFb = (...targets: WebGLTexture[]): WebGLFramebuffer => {
      const fb = gl.createFramebuffer();
      if (!fb) throw new Error('failed to allocate framebuffer');
      createdFb.push(fb);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      const attachments = targets.map((t, i) => {
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0);
        return gl.COLOR_ATTACHMENT0 + i;
      });
      gl.drawBuffers(attachments);
      const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      if (status !== gl.FRAMEBUFFER_COMPLETE) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        throw new Error(`framebuffer incomplete: ${status}`);
      }
      return fb;
    };
    const f32 = (): WebGLTexture => mk(gl.RGBA32F, gl.RGBA, gl.FLOAT);
    const f16 = (): WebGLTexture => mk(gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);

    try {
      // Half-float (RGBA16F) cuts memory bandwidth in half on bounded-range targets; full float32
      // stays on the complex signal/envelope/march targets to preserve dynamic range down to 1e-6.
      this.texA0 = f16();
      this.texA1 = mk(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
      this.texA2 = f16();
      this.texA3 = f16();
      this.texS0 = f16();
      this.texS1 = f16();
      this.texB0 = f32();
      this.texB1 = mk(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
      this.texB2 = f32();
      this.texL0 = f32();
      this.texP0 = f16();
      this.texPleuralRay = mkSized(gl.RGBA32F, gl.RGBA, gl.FLOAT, 1, h);
      this.texPleuralPath = mkSized(gl.RGBA32F, gl.RGBA, gl.FLOAT, 1, h);
      this.texMineralL = f32();
      this.texMineralP = mk(gl.RG32F, gl.RG, gl.FLOAT);
      this.texC0 = f32();
      this.texC1 = f32();
      this.texD0 = f32();
      this.texNA = f32();
      this.texNL = f32();
      const cw = Math.max(1, (w + 1) >> 1);
      const ch = Math.max(1, (h + 1) >> 1);

      this.texLog = mk(gl.R32F, gl.RED, gl.FLOAT);
      const pre0 = mk(gl.R32F, gl.RED, gl.FLOAT);
      const pre1 = mk(gl.R32F, gl.RED, gl.FLOAT);
      const pre2 = mk(gl.R32F, gl.RED, gl.FLOAT);
      const pre3 = mk(gl.R32F, gl.RED, gl.FLOAT);
      this.texPreRef = [pre0, pre1, pre2, pre3];

      this.fbA = mkFb(this.texA0, this.texA1, this.texA2, this.texA3);
      this.fbS0 = mkFb(this.texS0);
      this.fbS1 = mkFb(this.texS1);
      this.fbB = mkFb(this.texB0, this.texB1, this.texB2);
      this.fbL = mkFb(this.texL0, this.texMineralL);
      this.fbP = mkFb(this.texP0, this.texMineralP);
      this.fbPleura = mkFb(this.texPleuralRay, this.texPleuralPath);
      this.fbC = mkFb(this.texC0, this.texC1);
      this.fbD = mkFb(this.texD0);
      this.fbNA = mkFb(this.texNA);
      this.fbNL = mkFb(this.texNL);
      this.fbLog = mkFb(this.texLog);
      this.fbPreRef = [mkFb(pre0), mkFb(pre1), mkFb(pre2), mkFb(pre3)];

      const hist0 = f16();
      const hist1 = f16();
      const packed = mk(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
      this.texHist = [hist0, hist1];
      this.texPacked = packed;
      this.fbConsole = [mkFb(hist0, packed), mkFb(hist1, packed)];
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);

      this.readPacked = new Uint8Array(w * h * 4);
      this.readAmp = new Float32Array(w * h * 4);
      this.readIds = new Uint8Array(w * h * 4);
      this.w = w;
      this.h = h;
      this.cw = cw;
      this.ch = ch;
      return true;
    } catch (err) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      for (const fb of createdFb) gl.deleteFramebuffer(fb);
      for (const t of createdTex) gl.deleteTexture(t);
      this.dispose();
      if (gl.isContextLost()) return false;
      throw err;
    }
  }

  /**
   * Lazily allocate the 16-channel 4-MRT RGBA32F EchoRealNet-GL v11 feature banks only when
   * the neural refiner is actually enabled, avoiding ~13 MB VRAM overhead when HD is off.
   */
  ensureRefiner(): boolean {
    if (this.refinerAllocated && this.fbRefOut) return true;
    if (this.w <= 0 || this.h <= 0) return false;
    const gl = this.gl;
    const createdTex: WebGLTexture[] = [];
    const createdFb: WebGLFramebuffer[] = [];
    const mkSized = (
      internal: number,
      format: number,
      type: number,
      tw: number,
      th: number,
    ): WebGLTexture => {
      const t = makeTexture2D(gl);
      if (!t) throw new Error('failed to create refiner texture');
      createdTex.push(t);
      gl.texImage2D(gl.TEXTURE_2D, 0, internal, tw, th, 0, format, type, null);
      return t;
    };
    const mkFb = (...targets: WebGLTexture[]): WebGLFramebuffer => {
      const fb = gl.createFramebuffer();
      if (!fb) throw new Error('failed to create refiner framebuffer');
      createdFb.push(fb);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      const attachments = targets.map((t, i) => {
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0);
        return gl.COLOR_ATTACHMENT0 + i;
      });
      gl.drawBuffers(attachments);
      const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      if (status !== gl.FRAMEBUFFER_COMPLETE) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        throw new Error(`refiner framebuffer incomplete: ${status}`);
      }
      return fb;
    };
    const f32 = () => mkSized(gl.RGBA32F, gl.RGBA, gl.FLOAT, this.w, this.h);
    const f32c = () => mkSized(gl.RGBA32F, gl.RGBA, gl.FLOAT, this.cw, this.ch);
    try {
      const sk: [WebGLTexture, WebGLTexture, WebGLTexture, WebGLTexture] = [f32(), f32(), f32(), f32()];
      const fu: [WebGLTexture, WebGLTexture, WebGLTexture, WebGLTexture] = [f32(), f32(), f32(), f32()];
      const ca: [WebGLTexture, WebGLTexture, WebGLTexture, WebGLTexture] = [f32c(), f32c(), f32c(), f32c()];
      const cb: [WebGLTexture, WebGLTexture, WebGLTexture, WebGLTexture] = [f32c(), f32c(), f32c(), f32c()];
      const out = mkSized(gl.R32F, gl.RED, gl.FLOAT, this.w, this.h);
      const fbSkip = mkFb(...sk);
      const fbFuse = mkFb(...fu);
      const fbCoarseA = mkFb(...ca);
      const fbCoarseB = mkFb(...cb);
      const fbOut = mkFb(out);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this.texRefSkip = sk;
      this.texRefFuse = fu;
      this.texRefCoarseA = ca;
      this.texRefCoarseB = cb;
      this.texRefOut = out;
      this.fbRefSkip = fbSkip;
      this.fbRefFuse = fbFuse;
      this.fbRefCoarseA = fbCoarseA;
      this.fbRefCoarseB = fbCoarseB;
      this.fbRefOut = fbOut;
      this.refinerAllocated = true;
      return true;
    } catch {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      for (const fb of createdFb) gl.deleteFramebuffer(fb);
      for (const t of createdTex) gl.deleteTexture(t);
      this.texRefSkip = [null, null, null, null];
      this.texRefFuse = [null, null, null, null];
      this.texRefCoarseA = [null, null, null, null];
      this.texRefCoarseB = [null, null, null, null];
      this.texRefOut = null;
      this.fbRefSkip = this.fbRefFuse = this.fbRefCoarseA = this.fbRefCoarseB = this.fbRefOut = null;
      this.refinerAllocated = false;
      return false;
    }
  }

  disposeRefiner(): void {
    const gl = this.gl;
    for (const t of [
      ...this.texRefSkip,
      ...this.texRefFuse,
      ...this.texRefCoarseA,
      ...this.texRefCoarseB,
      this.texRefOut,
    ]) {
      if (t) gl.deleteTexture(t);
    }
    for (const f of [
      this.fbRefSkip,
      this.fbRefFuse,
      this.fbRefCoarseA,
      this.fbRefCoarseB,
      this.fbRefOut,
    ]) {
      if (f) gl.deleteFramebuffer(f);
    }
    this.texRefSkip = [null, null, null, null];
    this.texRefFuse = [null, null, null, null];
    this.texRefCoarseA = [null, null, null, null];
    this.texRefCoarseB = [null, null, null, null];
    this.texRefOut = null;
    this.fbRefSkip = this.fbRefFuse = this.fbRefCoarseA = this.fbRefCoarseB = this.fbRefOut = null;
    this.refinerAllocated = false;
  }

  dispose(): void {
    this.disposeRefiner();
    const gl = this.gl;
    for (const t of [
      this.texA0,
      this.texA1,
      this.texA2,
      this.texA3,
      this.texS0,
      this.texS1,
      this.texB0,
      this.texL0,
      this.texP0,
      this.texPleuralRay,
      this.texPleuralPath,
      this.texMineralL,
      this.texMineralP,
      this.texB1,
      this.texB2,
      this.texC0,
      this.texC1,
      this.texD0,
      this.texNA,
      this.texNL,
      this.texLog,
      ...this.texPreRef,
      ...this.texHist,
      this.texPacked,
    ])
      if (t) gl.deleteTexture(t);
    for (const f of [
      this.fbA,
      this.fbS0,
      this.fbS1,
      this.fbL,
      this.fbP,
      this.fbPleura,
      this.fbB,
      this.fbC,
      this.fbD,
      this.fbNA,
      this.fbNL,
      this.fbLog,
      ...this.fbPreRef,
      ...this.fbConsole,
    ])
      if (f) gl.deleteFramebuffer(f);
    this.texLog = null;
    this.texPreRef = [null, null, null, null];
    this.fbLog = null;
    this.fbPreRef = [null, null, null, null];
    this.texHist = [null, null];
    this.fbConsole = [null, null];
    this.texPacked = null;
    this.texA0 = this.texA1 = this.texA2 = this.texA3 = this.texS0 = this.texS1 = null;
    this.texMineralL = this.texMineralP = null;
    this.texL0 =
      this.texP0 =
      this.texPleuralRay =
      this.texPleuralPath =
      this.texB0 =
      this.texB1 =
      this.texB2 =
      this.texC0 =
      this.texC1 =
      this.texD0 =
      this.texNA =
      this.texNL =
        null;
    this.fbA =
      this.fbS0 =
      this.fbS1 =
      this.fbL =
      this.fbP =
      this.fbPleura =
      this.fbB =
      this.fbC =
      this.fbD =
      this.fbNA =
      this.fbNL =
        null;
    this.w = 0;
    this.h = 0;
    this.cw = 0;
    this.ch = 0;
  }
}
