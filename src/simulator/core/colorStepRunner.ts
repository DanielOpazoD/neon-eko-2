import type { HeartModel } from '@/simulator/anatomy/heartModel';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import type { FlowFieldParams } from '@/simulator/doppler/flow-primitives/flowField';
import type { BeamFrame } from '@/simulator/probe/pose';
import { colorFrameTimeS } from '@/simulator/renderer/frameRate';
import type { Webgl2Renderer } from '@/simulator/renderer/gpu/webgl2Renderer';
import { encodeTransmission } from '@/simulator/renderer/transmissionCode';
import type { PolarFrame, PolarFrameSpec, Scene } from '@/simulator/renderer/types';
import { colorSignalPowerGain } from './acousticOutputModes';
import type { CineFrame } from './cineBuffer';
import type { ColorFieldDriver, ColorUpdateContext } from './colorFieldDriver';
import type { SimInput } from './protocol';

export interface ColorStepParams {
  frame: PolarFrame;
  scene: Scene;
  heart: HeartModel;
  flow: FlowFieldParams;
  tables: BeatTables;
  beam: BeamFrame;
  spec: PolarFrameSpec;
  phase: number;
  input: SimInput;
  modelVersion: number;
  timeS: number;
  frameIntervalS: number;
  seed: number;
}

/** Construct the shared ColorUpdateContext for both live acquisition steps and deferred GPU reshading. */
export function buildColorStepCtx(p: ColorStepParams): ColorUpdateContext {
  return {
    frame: p.frame,
    scene: p.scene,
    heart: p.heart,
    flow: p.flow,
    tables: p.tables,
    beam: p.beam,
    spec: p.spec,
    phase: p.phase,
    probe: p.input.probe,
    color: p.input.color,
    frequencyMHz: p.input.settings.frequencyMHz,
    harmonics: p.input.settings.harmonics,
    modelVersion: p.modelVersion,
    timeS: p.timeS,
    frameIntervalS: p.frameIntervalS,
    seed: p.seed,
    sweepS: colorFrameTimeS(p.input.settings, p.input.color),
    // the console's power on the colour echoes (decision 361): 1 at full power
    signalPower: colorSignalPowerGain(p.input),
  };
}

export interface LiveColorFrameResult {
  dopplerOnGpu: boolean;
  colorVel: Float32Array | null;
  colorVar: Float32Array | null;
  colorPower: Float32Array | null;
  colorTissue: Uint8Array | null;
  colorTransCode: Uint8Array | null;
  transCodeScratch: Uint8Array;
}

/** Step Color Doppler for a newly rendered live frame, using deferred GPU shading when resident or CPU fallback. */
export function stepLiveColorFrame(
  colorDriver: ColorFieldDriver,
  colorCtx: ColorUpdateContext,
  onGpu: boolean,
  gpu: Webgl2Renderer | null,
  onGpuContextLost: () => void,
  transCodeScratch: Uint8Array,
): LiveColorFrameResult {
  if (onGpu && gpu && gpu.gbuffer.ready) {
    const ok = colorDriver.stepDeferredGpu(colorCtx, gpu);
    if (gpu.contextLost) {
      onGpuContextLost();
    } else if (ok && gpu.hasDeferredDoppler) {
      const n = colorCtx.spec.lines * colorCtx.spec.samples;
      const scratch = transCodeScratch.length === n ? transCodeScratch : new Uint8Array(n);
      const tr = colorCtx.frame.dopplerTransmission ?? colorCtx.frame.transmission;
      for (let i = 0; i < n; i++) scratch[i] = encodeTransmission(tr[i] ?? 0);
      return {
        dopplerOnGpu: true,
        colorVel: null,
        colorVar: null,
        colorPower: null,
        colorTissue: colorCtx.frame.tissue,
        colorTransCode: scratch,
        transCodeScratch: scratch,
      };
    }
  }
  const cOut = colorDriver.step(colorCtx);
  return {
    dopplerOnGpu: false,
    colorVel: cOut.vel,
    colorVar: cOut.variance,
    colorPower: cOut.power,
    colorTissue: colorCtx.frame.tissue,
    colorTransCode: null,
    transCodeScratch,
  };
}

/**
 * Read the presented GPU field when reviewing a frame. Re-estimate only when no GPU copy survives.
 */
export function ensureFrozenColorField(
  cf: CineFrame,
  isNewest: boolean,
  dopplerOnGpu: boolean,
  gpu: Webgl2Renderer | null,
  colorDriver: ColorFieldDriver,
  seed: number,
): void {
  if (cf.acquisition.modality !== 'color' || cf.colorVel || !cf.colorTissue || !cf.colorTransCode) {
    return;
  }
  const asSeen = gpu !== null && (
    colorDriver.readbackDeferredGpu(cf, gpu, true) ||
    (isNewest && dopplerOnGpu && colorDriver.readbackDeferredGpu(cf, gpu))
  );
  if (!asSeen) {
    colorDriver.reconstructCineColor(cf, seed);
    cf.formation = { ...cf.formation, dopplerPipe: 'gpu-deferred (reestimado en CPU)' };
  }
}
