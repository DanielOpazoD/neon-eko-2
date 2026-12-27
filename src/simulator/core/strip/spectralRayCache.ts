import { SpectralPacketStream } from '@/simulator/doppler/spectral/packetStream';
import type { TissueSample } from '@/simulator/anatomy/tissue';
import { PATH_STEP_CM, relativeEchoAmplitude } from '@/simulator/doppler/acousticAccess';
import type { SpectralFrameTiming } from '@/simulator/doppler/dopplerPerf';
import type { FlowSample } from '@/simulator/doppler/flow-primitives/flowField';
import { presentSpectralColumn, SPECTRAL_BINS } from '@/simulator/doppler/spectral/spectrum';
import { valveClickSignal } from '@/simulator/doppler/spectral/valveClicks';
import type { BeamFrame } from '@/simulator/probe/pose';
import { DUPLEX_BMODE_SHARE } from '@/simulator/renderer/pulseTiming';
import { dopplerSignalPowerGain } from '../acousticOutputModes';
import type { PolarFrameSpec } from '@/simulator/renderer/types';
import type { StripCtx } from '../stripEngine';
import { cwReceiveRangeCm, sampleSpectralColumn, spectralFocusCm, type TdiLabelCache } from './spectralSampler';

/**
 * How finely the per-bin propagation caches tell breathing thoraxes apart (cm): half the step the central ray is marched
 * in, so a cached ray misplaces the lung border or the diaphragm by less than the march itself resolves. Keyed to
 * 0.01 mm, the breathing lung changed the key on 90% of the columns (320 columns/s) and the caches served 6% of the PW
 * rays and 4% of the CW spectra; at half a step 53% and 31%, as with the static thorax (56% and 32%: free breathing
 * renews the beat tables, and with them the caches, every beat).
 */
const BREATHING_KEY_CM = PATH_STEP_CM / 2;

interface CwRawBin {
  range: readonly [number, number];
  origins: Float32Array;
  rawColumn: Float32Array;
  density: Float32Array;
  clickPoints: number[];
  clickPowers: number[];
  rayHeartDir: { x: number; y: number; z: number };
}

/**
 * Per-phase-bin central-ray attenuation cache (128 bins/cycle) and raw CW spectrum cache
 * (192 bins/cycle, ~4.4 ms/bin) for spectral strip column synthesis.
 */
export class SpectralRayCache {
  private readonly packets = new SpectralPacketStream();
  private tdiLabels: TdiLabelCache = new WeakMap();
  private rayAccessKey = '';
  private rayAccessBins: Array<((depthCm: number) => number) | undefined> = new Array(128);
  private cwRawKey = '';
  private cwRawBins: Array<CwRawBin | undefined> = new Array(192);
  private colScratch = new Float32Array(SPECTRAL_BINS);
  private dispScratch = new Float32Array(SPECTRAL_BINS);

  reset(): void {
    this.packets.reset();
    this.tdiLabels = new WeakMap();
    this.rayAccessKey = '';
    this.cwRawKey = '';
  }

  sampleColumn(
    beam: BeamFrame,
    rayDir: { x: number; y: number; z: number },
    spec: PolarFrameSpec,
    phase: number,
    col: number,
    stripHead: number,
    timeS: number,
    moment: ReturnType<StripCtx['moment']>,
    ctx: StripCtx,
    flowSample: FlowSample,
    tissueSample: TissueSample,
    stepTiming: SpectralFrameTiming,
    colDtS = 0,
  ): {
    column: Float32Array;
    display: Float32Array;
    origins?: Float32Array;
    range: readonly [number, number];
    clickWeight: number;
  } {
    const inp = ctx.input;
    const sc = moment.scene;
    const isCw = inp.modality === 'cw';
    const focus = spectralFocusCm(inp, spec);
    const rayKey = [
      beam.origin.x.toFixed(4),
      beam.origin.y.toFixed(4),
      beam.origin.z.toFixed(4),
      rayDir.x.toFixed(5),
      rayDir.y.toFixed(5),
      rayDir.z.toFixed(5),
      beam.contact.toFixed(4),
      sc.physics.frequencyMHz,
      (sc.physics.windowAttenuation ?? 0).toFixed(4),
      Math.round(sc.thorax.lungShiftCm / BREATHING_KEY_CM),
      Math.round(sc.thorax.diaphragmRiseCm / BREATHING_KEY_CM),
      ctx.modelVersion,
      moment.tablesVersion,
      isCw ? [focus, beam.normal.x, beam.normal.y, beam.normal.z].join(',') : 'pulsed',
    ].join('|');
    if (this.rayAccessKey !== rayKey) {
      this.rayAccessKey = rayKey;
      this.rayAccessBins.fill(undefined);
    }
    const rayBin = Math.floor((((phase % 1) + 1) % 1) * 128) & 127;
    let received = this.rayAccessBins[rayBin];
    if (!received) {
      const theta = Math.max(-spec.sectorRad / 2, Math.min(spec.sectorRad / 2, inp.cursorThetaRad));
      const ct = Math.cos(theta), sn = Math.sin(theta);
      received = relativeEchoAmplitude(
        sc,
        beam.origin,
        rayDir,
        beam.contact,
        PATH_STEP_CM,
        sc.physics.frequencyMHz,
        isCw,
        {
          x: beam.lateral.x * ct - beam.forward.x * sn,
          y: beam.lateral.y * ct - beam.forward.y * sn,
          z: beam.lateral.z * ct - beam.forward.z * sn,
        },
        focus,
      );
      this.rayAccessBins[rayBin] = received;
    }

    let cwBin = 0;
    if (isCw) {
      const cwKey = `${rayKey}|${cwReceiveRangeCm(spec).toFixed(2)}|${spectralFocusCm(inp, spec).toFixed(2)}|${inp.spectral.scaleMps}|${inp.spectral.baselineShiftMps}|${inp.spectral.wallFilterMps}|${inp.spectral.invert ? 1 : 0}`;
      if (this.cwRawKey !== cwKey) {
        this.cwRawKey = cwKey;
        this.cwRawBins.fill(undefined);
      }
      cwBin = Math.floor((((phase % 1) + 1) % 1) * 192) % 192;
      const cached = this.cwRawBins[cwBin];
      if (cached) {
        this.colScratch.set(cached.rawColumn);
        const tClicks = performance.now();
        const clickSig = cached.clickPoints.length
          ? valveClickSignal(
              sc.heart,
              sc.heartPose,
              moment.tables,
              phase * moment.tables.rrS,
              cached.clickPoints,
              cached.rayHeartDir,
              cached.clickPowers,
              colDtS,
            )
          : { weight: 0, instantWeight: 0, direction: 0 };
        stepTiming.valveClicksMs += performance.now() - tClicks;
        const tPres = performance.now();
        // the console's Doppler power on every echo of the column, not on the receiver noise (decision 361). The
        // cached raw spectrum stays at full power: presentation scales colScratch, the copy made above.
        const txPower = dopplerSignalPowerGain(inp);
        presentSpectralColumn(
          this.colScratch,
          inp.spectral,
          stripHead,
          ctx.caseDef.seed,
          inp.settings.frequencyMHz,
          1 - DUPLEX_BMODE_SHARE,
          clickSig.weight,
          this.dispScratch,
          timeS,
          true,
          clickSig.direction,
          1,
          0,
          txPower,
          clickSig.instantWeight,
          1,
          {
            mode: 'cw',
            density: cached.density,
            measured: this.packets.measure(
              cached.density, 'cw', inp.spectral, inp.settings.frequencyMHz, timeS, ctx.caseDef.seed,
            ),
          },
        );
        stepTiming.spectrumPresentMs += performance.now() - tPres;
        stepTiming.columns += 1;
        return {
          column: this.colScratch,
          display: this.dispScratch,
          origins: cached.origins,
          range: cached.range,
          clickWeight: clickSig.weight,
        };
      }
    }

    const signal = sampleSpectralColumn(
      beam,
      spec,
      phase,
      col,
      stripHead,
      timeS,
      {
        ...ctx,
        heart: sc.heart,
        tables: moment.tables,
        flow: moment.flow,
        scene: () => sc,
      },
      flowSample,
      tissueSample,
      stepTiming,
      {
        received,
        packets: this.packets,
        tdiLabels: this.tdiLabels,
        outColumn: this.colScratch,
        outDisplay: this.dispScratch,
        colDtS,
        ...(isCw
          ? {
              onRawCw: (rawColumn, clickPoints, clickPowers, rayHeartDir, origins, range, density) => {
                this.cwRawBins[cwBin] = {
                  rawColumn: rawColumn.slice(),
                  density: density.slice(),
                  clickPoints: clickPoints.slice(),
                  clickPowers: clickPowers.slice(),
                  rayHeartDir,
                  origins,
                  range,
                };
              },
            }
          : {}),
      },
    );
    return signal;
  }
}
