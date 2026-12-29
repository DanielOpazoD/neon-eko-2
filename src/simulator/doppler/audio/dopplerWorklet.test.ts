import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { simInputKey } from '@/simulator/core/acquisitionKeys';
import { baseInput } from '@/simulator/core/baseInput';
import { frameTransferList, type SimInput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import {
  buildSpectralColumn,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralRange,
} from '@/simulator/doppler/spectral/spectrum';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  DopplerAudio,
  perceptualVolumeGain,
  receiverGainTrim,
  unlockDopplerAudioGesture,
} from './dopplerAudio';
import { computeDopplerAudioFrame, dopplerAudioInput } from './dopplerAudioModel';
import {
  buildWorkletFftTables,
  createDopplerWorkletSource,
  DOPPLER_FFT_SIZE,
  DOPPLER_HOP_SIZE,
  DOPPLER_WORKLET_PROCESSOR_NAME,
  DopplerWorkletSynth,
  mapColumnToFftPower,
  radix2Ifft,
  stereoCrossfeedGains,
  synthesizeValveClickSample,
  valveClickStereoPan,
  workletFlowVoicingPower,
  type WorkletBatchPayload,
} from './dopplerWorklet';

function rms(buf: Float32Array, start = 0, end = buf.length): number {
  let s = 0;
  const n = Math.max(1, end - start);
  for (let i = start; i < end; i++) s += buf[i]! * buf[i]!;
  return Math.sqrt(s / n);
}

describe('Doppler AudioWorklet 256-bin Stereo OLA-IFFT & Clinical Voicing', () => {
  it('maintains exact sqrt(Hann) 75% COLA power flatness and Parseval-exact Stereo IFFT separation', () => {
    const tables = buildWorkletFftTables(DOPPLER_FFT_SIZE);
    // 1. Exact power-normalized COLA: sum_{m=0..3} w[n + m*HOP]^2 === 1.0 for every sample n
    for (let n = 0; n < DOPPLER_HOP_SIZE; n++) {
      let sumSq = 0;
      for (let m = 0; m < 4; m++) {
        const w = tables.sqrtHann[n + m * DOPPLER_HOP_SIZE]!;
        sumSq += w * w;
      }
      assert.ok(
        Math.abs(sumSq - 1) < 1e-6,
        `COLA squared window sum at n=${n} drifted to ${sumSq}`,
      );
    }

    // 2. Single-tone complex stereo packing: L at k=10 (468.75 Hz), R at k=64 (3000 Hz)
    const n = DOPPLER_FFT_SIZE;
    const re = new Float32Array(n);
    const im = new Float32Array(n);
    const kL = 10;
    const kR = 64;
    const aL = n * 0.5; // yields L[i] = cos(2*pi*kL*i/n)
    const cR = n * 0.5; // yields R[i] = cos(2*pi*kR*i/n)
    re[kL] = aL;
    re[n - kL] = aL;
    im[kR] = cR;
    im[n - kR] = cR;
    radix2Ifft(re, im, tables);

    let maxErrL = 0;
    let maxErrR = 0;
    for (let i = 0; i < n; i++) {
      maxErrL = Math.max(maxErrL, Math.abs(re[i]! - Math.cos((2 * Math.PI * kL * i) / n)));
      maxErrR = Math.max(maxErrR, Math.abs(im[i]! - Math.cos((2 * Math.PI * kR * i) / n)));
    }
    assert.ok(maxErrL < 1e-4, `Left IFFT error ${maxErrL}`);
    assert.ok(maxErrR < 1e-4, `Right IFFT error ${maxErrR}`);

    // 3. Parseval flatness: equal spectral power at 200 Hz vs 4000 Hz yields equal RMS (zero treble shriek!)
    const synthLow = new DopplerWorkletSynth(48000);
    const synthHigh = new DopplerWorkletSynth(48000);
    const sCw = { ...spectralDefaultsFor('cw'), scaleMps: 4.0, wallFilterMps: 0.02 };
    const { vMin, vMax } = spectralRange(sCw);
    const colLow = new Float32Array(SPECTRAL_BINS);
    const colHigh = new Float32Array(SPECTRAL_BINS);
    // 0.12 m/s -> ~390 Hz; 1.15 m/s -> ~3734 Hz (both in flat passband of blood voicing!)
    buildSpectralColumn([{ v: 0.12, weight: 1, dispersion: 0.04 }], sCw, 5, 11, false, colLow, 2.5, 1.0, 0);
    buildSpectralColumn([{ v: 1.15, weight: 1, dispersion: 0.04 }], sCw, 5, 11, false, colHigh, 2.5, 1.0, 0);

    const makeBatch = (col: Float32Array): WorkletBatchPayload => ({
      type: 'batch',
      columns: col,
      columnCount: 1,
      columnClickWeights: new Float32Array([0]),
      burstDurationS: 0.02,
      vMin,
      vMax,
      f0Hz: 2.5e6,
      aliasing: false,
      wallFilterMps: 0.02,
      signalPower: 1,
      gainDb: 0,
      tissue: false,
      invert: false,
      modality: 'cw',
      clicks: [],
    });
    const runRms = (synth: DopplerWorkletSynth, batch: WorkletBatchPayload) => {
      const outL = new Float32Array(128);
      const outR = new Float32Array(128);
      let sq = 0;
      let count = 0;
      for (let b = 0; b < 40; b++) {
        if (b % 6 === 0) synth.handleMessage(batch);
        synth.processBlock(outL, outR);
        if (b >= 12) {
          for (let i = 0; i < 128; i++) sq += outL[i]! * outL[i]!;
          count += 128;
        }
      }
      return Math.sqrt(sq / count);
    };
    const rLow = runRms(synthLow, makeBatch(colLow));
    const rHigh = runRms(synthHigh, makeBatch(colHigh));
    const dbDiff = Math.abs(20 * Math.log10(rHigh / Math.max(1e-9, rLow)));
    assert.ok(rLow > 0.05 && rHigh > 0.05, `Expected audible RMS, got low=${rLow}, high=${rHigh}`);
    assert.ok(
      dbDiff < 3.5,
      `Parseval flatness violated across 390 Hz vs 3734 Hz: diff=${dbDiff.toFixed(2)} dB (low=${rLow.toFixed(4)}, high=${rHigh.toFixed(4)})`,
    );
  });

  it('produces bit-matched DSP output between TS DopplerWorkletSynth and evaluated Blob AudioWorklet source', () => {
    const src = createDopplerWorkletSource();
    type MockProcCtor = new () => {
      port: { onmessage: ((e: { data: unknown }) => void) | null };
      process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean;
    };
    let registeredName = '';
    let ProcessorCtor: MockProcCtor | null = null;

    class MockWorkletProcessor {
      port: { onmessage: ((e: { data: unknown }) => void) | null } = { onmessage: null };
    }
    const registerProcessor = (name: string, ctor: MockProcCtor) => {
      registeredName = name;
      ProcessorCtor = ctor;
    };
    const run = new Function('AudioWorkletProcessor', 'registerProcessor', 'sampleRate', src);
    run(MockWorkletProcessor, registerProcessor, 48000);

    assert.equal(registeredName, DOPPLER_WORKLET_PROCESSOR_NAME);
    const Ctor = ProcessorCtor as MockProcCtor | null;
    assert.ok(Ctor, 'Expected AudioWorkletProcessor class to register');

    const proc = new Ctor();
    const ref = new DopplerWorkletSynth(48000);

    const sPw = spectralDefaultsFor('pw');
    const { vMin, vMax } = spectralRange(sPw);
    const col = new Float32Array(SPECTRAL_BINS);
    buildSpectralColumn([{ v: 0.72, weight: 1, dispersion: 0.05 }], sPw, 10, 42, true, col, 2.5, 1.0, 0);

    const msg: WorkletBatchPayload = {
      type: 'batch',
      columns: col,
      columnCount: 1,
      columnClickWeights: new Float32Array([0]),
      burstDurationS: 0.033,
      vMin,
      vMax,
      f0Hz: 2.5e6,
      aliasing: true,
      prfHz: 5000,
      wallFilterMps: sPw.wallFilterMps,
      signalPower: 1,
      gainDb: 0,
      tissue: false,
      invert: false,
      modality: 'pw',
      clicks: [{ offsetS: 0.008, level: 0.75, direction: 0.9 }],
    };

    ref.handleMessage(msg);
    proc.port.onmessage!({ data: msg });

    let maxDiff = 0;
    const refL = new Float32Array(128);
    const refR = new Float32Array(128);
    const jsL = new Float32Array(128);
    const jsR = new Float32Array(128);
    for (let blk = 0; blk < 20; blk++) {
      ref.processBlock(refL, refR);
      const alive = proc.process([], [[jsL, jsR]]);
      assert.equal(alive, true);
      for (let i = 0; i < 128; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(refL[i]! - jsL[i]!), Math.abs(refR[i]! - jsR[i]!));
      }
    }
    assert.ok(maxDiff < 1e-5, `Worklet Blob JS drifted from TS reference by ${maxDiff}`);
  });

  it('distinguishes warm low-frequency TDI voicing from 5th-order wall-filtered PW/CW blood voicing', () => {
    // 1. TDI passes low frequencies down to 32 Hz (1 cm/s) with bass warmth and warm ~1.3 kHz LP rolloff
    const tdiLow = workletFlowVoicingPower(40, true, 32.5, 0, 1800);
    const tdiBody = workletFlowVoicingPower(115, true, 32.5, 0, 1800);
    const tdiHigh = workletFlowVoicingPower(3500, true, 32.5, 0, 1800);
    assert.ok(tdiLow > 0.75, `TDI at 40 Hz should pass cleanly, got ${tdiLow}`);
    assert.ok(tdiBody > 1.4, `TDI bass body at 115 Hz should warm gently, got ${tdiBody}`);
    assert.ok(tdiHigh < 0.03, `TDI at 3.5 kHz should roll off strongly, got ${tdiHigh}`);

    // 2. PW/CW blood 5th-order wall filter tracks f_wf = 2*f0*wf/c sharply and rolls off gently above 5.5 kHz
    const wfHz = 260; // 8 cm/s at 2.5 MHz
    const bloodStop = workletFlowVoicingPower(120, false, wfHz, 0, 4000);
    const bloodAtFc = workletFlowVoicingPower(wfHz, false, wfHz, 0, 4000);
    const bloodPass = workletFlowVoicingPower(1200, false, wfHz, 0, 4000);
    const bloodTop = workletFlowVoicingPower(9500, false, wfHz, 0, 10000);
    assert.ok(bloodStop < 0.002, `5th-order wall filter at 120 Hz (fc=260 Hz) must attenuate >27 dB, got ${bloodStop}`);
    assert.ok(Math.abs(bloodAtFc - 0.5) < 0.01, `5th-order wall filter at fc must be -3 dB (0.5), got ${bloodAtFc}`);
    assert.ok(bloodPass > 0.95, `Passband at 1.2 kHz must stay flat, got ${bloodPass}`);
    assert.ok(bloodTop < 0.15, `Bedside speaker rolloff at 9.5 kHz should tame shriek, got ${bloodTop}`);

    // 3. Slow TDI myocardial motion (1.5 cm/s = 48.7 Hz) produces strong signal in TDI, muted in PW blood
    const sTdi = spectralDefaultsFor('tdi');
    const rTdi = spectralRange(sTdi);
    const colSlow = new Float32Array(SPECTRAL_BINS);
    buildSpectralColumn([{ v: 0.02, weight: 1, dispersion: 0.01 }], sTdi, 4, 13, true, colSlow, 2.5, 1.0, 0);
    const posTdi = new Float32Array(DOPPLER_FFT_SIZE >> 1);
    const negTdi = new Float32Array(DOPPLER_FFT_SIZE >> 1);
    const posPw = new Float32Array(DOPPLER_FFT_SIZE >> 1);
    const negPw = new Float32Array(DOPPLER_FFT_SIZE >> 1);
    mapColumnToFftPower(
      colSlow,
      0,
      { vMin: rTdi.vMin, vMax: rTdi.vMax, f0Hz: 2.5e6, aliasing: true, prfHz: 1800, wallFilterMps: 0.01, signalPower: 1, gainDb: 0, tissue: true, invert: false, clickWeight: 0, sampleRate: 48000 },
      posTdi,
      negTdi,
    );
    mapColumnToFftPower(
      colSlow,
      0,
      { vMin: rTdi.vMin, vMax: rTdi.vMax, f0Hz: 2.5e6, aliasing: true, prfHz: 1800, wallFilterMps: 0.08, signalPower: 1, gainDb: 0, tissue: false, invert: false, clickWeight: 0, sampleRate: 48000 },
      posPw,
      negPw,
    );
    const sumTdi = posTdi.reduce((a, b) => a + b, 0);
    const sumPw = posPw.reduce((a, b) => a + b, 0);
    assert.ok(sumTdi > 0.05 && sumTdi > sumPw * 20, `TDI 2 cm/s power (${sumTdi}) must tower over blood PW (${sumPw})`);
  });

  it('triggers deterministic sample-accurate directional valve clicks that bypass the flow wall filter', () => {
    // 1. Determinism: identical waveform on repeated synthesis (zero random phase dropout)
    for (let i = 0; i < 400; i++) {
      const t = i / 48000;
      assert.equal(synthesizeValveClickSample(t, 0.8), synthesizeValveClickSample(t, 0.8));
    }

    // 2. Exact sub-frame sample offset (10 ms = sample 480 at 48 kHz) & directional stereo pan (±30%)
    const synthPos = new DopplerWorkletSynth(48000);
    const synthNeg = new DopplerWorkletSynth(48000);
    const emptyCol = new Float32Array(SPECTRAL_BINS);
    const baseBatch = (dir: number): WorkletBatchPayload => ({
      type: 'batch',
      columns: emptyCol,
      columnCount: 1,
      columnClickWeights: new Float32Array([0]),
      burstDurationS: 0.033,
      vMin: -4,
      vMax: 4,
      f0Hz: 2.5e6,
      aliasing: false,
      // High 25 cm/s CW wall filter (~812 Hz): clicks MUST bypass it and keep their 165 Hz thump!
      wallFilterMps: 0.25,
      signalPower: 1,
      gainDb: 0,
      tissue: false,
      invert: false,
      modality: 'cw',
      clicks: [{ offsetS: 0.01, level: 1.0, direction: dir }],
    });
    synthPos.handleMessage(baseBatch(+1));
    synthNeg.handleMessage(baseBatch(-1));

    const total = 2048;
    const posL = new Float32Array(total);
    const posR = new Float32Array(total);
    const negL = new Float32Array(total);
    const negR = new Float32Array(total);
    for (let off = 0; off < total; off += 128) {
      synthPos.processBlock(posL.subarray(off, off + 128), posR.subarray(off, off + 128));
      synthNeg.processBlock(negL.subarray(off, off + 128), negR.subarray(off, off + 128));
    }

    // Silent before exact offset sample 480
    assert.equal(rms(posL, 0, 479), 0, 'Click must remain exact 0 before scheduled sample offset');
    // Audible immediately after offset sample 480 (165 Hz thump + 1.1 kHz snap alive!)
    const rmsPosL = rms(posL, 480, 1400);
    const rmsPosR = rms(posR, 480, 1400);
    const rmsNegL = rms(negL, 480, 1400);
    const rmsNegR = rms(negR, 480, 1400);
    assert.ok(rmsPosL > 0.04, `Click bypassing 812 Hz wall filter must stay strong, got ${rmsPosL}`);
    assert.ok(rmsPosL > rmsPosR * 1.25, `Positive click (+1) should pan toward Left ear (${rmsPosL} vs ${rmsPosR})`);
    assert.ok(rmsNegR > rmsNegL * 1.25, `Negative click (-1) should pan toward Right ear (${rmsNegR} vs ${rmsNegL})`);

    const pan = valveClickStereoPan(1);
    assert.ok(Math.abs(pan.panL * pan.panL + pan.panR * pan.panR - 1) < 1e-12, 'Click pan must stay equal-power');
  });

  it('preserves physical L/R stereo orientation when spectral invert is active', () => {
    const sNormal = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, invert: false };
    const sInv = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, invert: true };
    const rNorm = spectralRange(sNormal);
    const rInv = spectralRange(sInv);
    const colNorm = new Float32Array(SPECTRAL_BINS);
    const colInv = new Float32Array(SPECTRAL_BINS);
    // Physical toward-probe blood flow (+0.7 m/s): appears positive on normal strip, negative on inverted strip
    buildSpectralColumn([{ v: 0.7, weight: 1, dispersion: 0.04 }], sNormal, 8, 21, true, colNorm, 2.5, 1.0, 0);
    buildSpectralColumn([{ v: 0.7, weight: 1, dispersion: 0.04 }], sInv, 8, 21, true, colInv, 2.5, 1.0, 0);

    // 1. Model-level Biquad path (`computeDopplerAudioFrame` with `invert: true`)
    const frameInv = computeDopplerAudioFrame(colInv, rInv.vMin, rInv.vMax, 2.5e6, {
      aliasing: true,
      prfHz: 5000,
      wallFilterMps: sInv.wallFilterMps,
      invert: true,
    });
    const sumToward = frameInv.toward.reduce((a, b) => a + b.gain, 0);
    const sumAway = frameInv.away.reduce((a, b) => a + b.gain, 0);
    assert.ok(sumToward > sumAway * 5, `Inverted physical toward flow must stay in toward/Left (${sumToward} vs ${sumAway})`);

    // 2. Worklet path (`DopplerWorkletSynth` with `invert: true`)
    const synth = new DopplerWorkletSynth(48000);
    const batch: WorkletBatchPayload = {
      type: 'batch',
      columns: colInv,
      columnCount: 1,
      columnClickWeights: new Float32Array([0]),
      burstDurationS: 0.03,
      vMin: rInv.vMin,
      vMax: rInv.vMax,
      f0Hz: 2.5e6,
      aliasing: true,
      prfHz: 5000,
      wallFilterMps: sInv.wallFilterMps,
      signalPower: 1,
      gainDb: 0,
      tissue: false,
      invert: true,
      modality: 'pw',
      clicks: [],
    };
    const L = new Float32Array(2048);
    const R = new Float32Array(2048);
    for (let off = 0; off < 2048; off += 128) {
      if (off % 512 === 0) synth.handleMessage(batch);
      synth.processBlock(L.subarray(off, off + 128), R.subarray(off, off + 128));
    }
    const rmsL = rms(L, 512);
    const rmsR = rms(R, 512);
    assert.ok(rmsL > rmsR * 3.5, `Worklet inverted toward flow must stay in Left ear (${rmsL} vs ${rmsR})`);
    assert.ok(colNorm[0] !== undefined);
  });

  it('tightens equal-power stereo contrast during aliasing wrap and calibrates perceptual volume & gain trim', () => {
    const normal = stereoCrossfeedGains(0.1);
    const aliased = stereoCrossfeedGains(0.95);
    assert.ok(aliased.crossfeed < normal.crossfeed * 0.5, 'Aliasing wrap should tighten stereo contrast');
    assert.ok(
      Math.abs(aliased.primary ** 2 + aliased.crossfeed ** 2 - 1) < 1e-12,
      'Aliased stereo blend must remain equal-power normalized',
    );

    assert.equal(perceptualVolumeGain(0), 0);
    assert.equal(perceptualVolumeGain(-0.2), 0);
    assert.ok(Math.abs(perceptualVolumeGain(1) - 0.65) < 1e-12);
    assert.ok(perceptualVolumeGain(0.5) > 0.15 && perceptualVolumeGain(0.5) < 0.22);
    assert.ok(perceptualVolumeGain(0.25) < perceptualVolumeGain(0.5));

    assert.equal(receiverGainTrim(0), 1);
    const maxBound = Math.pow(10, 4.5 / 20);
    const minBound = Math.pow(10, -4.5 / 20);
    assert.ok(receiverGainTrim(20) > 1.3 && receiverGainTrim(20) <= maxBound);
    assert.ok(receiverGainTrim(-20) < 0.8 && receiverGainTrim(-20) >= minBound);
    assert.ok(receiverGainTrim(100) <= maxBound + 1e-9);
    assert.ok(receiverGainTrim(-100) >= minBound - 1e-9);
  });

  it('fires zero worker IPC on audioOn/volume changes and attaches zero-copy spectrumAudioBatch in SimulatorCore', () => {
    const a = baseInput({ modality: 'pw' });
    const b = { ...a, spectral: { ...a.spectral, audioOn: !a.spectral.audioOn, volume: 0.93 } };
    assert.equal(simInputKey(a), simInputKey(b), 'Changing audioOn or volume must produce zero worker IPC');

    // Run real SimulatorCore PW mitral inflow + TDI to verify spectrumAudioBatch & directional clicks
    const c = loadCaseById('normal-excellent-window');
    const init: SimInput = {
      ...baseInput(),
      modality: '2d',
      quality: 'low',
      rendererBackend: 'procedural',
      display: { width: 480, height: 380 },
    };
    const core = new SimulatorCore(c, init);
    try {
      const { heart, thorax } = core.models;
      const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
      core.setInput({ ...init, probe });
      for (let i = 0; i < 18; i++) core.step(0.05, false);
      const tgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);

      core.setInput({
        ...init,
        probe,
        modality: 'pw',
        cursorThetaRad: tgt.result.thetaRad,
        gateDepthCm: tgt.result.rCm,
        spectral: spectralDefaultsFor('pw'),
      });
      let batches = 0;
      let dirClicks = 0;
      let transferredBatchBuf = false;
      for (let i = 0; i < 36; i++) {
        const out = core.step(0.05);
        if (!out?.spectrumAudioBatch) continue;
        batches++;
        const batch = out.spectrumAudioBatch;
        assert.ok(batch.columnCount >= 1 && batch.columnCount <= 4);
        assert.equal(batch.columns.length, batch.columnCount * SPECTRAL_BINS);
        assert.ok(batch.columnDtS > 0 && batch.burstDurationS > 0);
        const transfers = frameTransferList(out);
        if (transfers.includes(batch.columns.buffer)) transferredBatchBuf = true;
        const ai = dopplerAudioInput(out);
        assert.equal(ai.audioBatch, batch);
        assert.equal(ai.opts.modality, 'pw');
        for (const ck of batch.clicks) {
          assert.ok(ck.offsetS >= 0 && ck.offsetS <= batch.burstDurationS + 1e-6);
          if (Math.abs(ck.direction) > 0.05) dirClicks++;
        }
      }
      assert.ok(batches >= 25, `Expected live spectral audio batches, got ${batches}`);
      assert.ok(transferredBatchBuf, 'spectrumAudioBatch.columns.buffer must be in frameTransferList()');
      assert.ok(dirClicks >= 2, `Expected directional PW mitral valve clicks, got ${dirClicks}`);

      // Verify TDI emits 0 audio clicks
      const tdiTgt = core.request({ kind: 'autoDopplerTarget', target: 'tdi-lateral' });
      assert.ok(tdiTgt?.kind === 'autoDopplerTarget' && tdiTgt.result.ok);
      core.setInput({
        ...init,
        probe,
        modality: 'tdi',
        cursorThetaRad: tdiTgt.result.thetaRad,
        gateDepthCm: tdiTgt.result.rCm,
        spectral: spectralDefaultsFor('tdi'),
      });
      let tdiClicks = 0;
      for (let i = 0; i < 24; i++) {
        const out = core.step(0.05);
        if (out?.spectrumAudioBatch) tdiClicks += out.spectrumAudioBatch.clicks.length;
      }
      assert.equal(tdiClicks, 0, 'TDI must produce zero valve clicks in audioBatch');
    } finally {
      core.dispose();
    }
  });

  it('runs AudioWorklet lifecycle (Blob URL revoke, gesture unlock, suspend/resume) and falls back cleanly on addModule failure', async () => {
    const prevCtx = (globalThis as Record<string, unknown>).AudioContext;
    const prevNode = (globalThis as Record<string, unknown>).AudioWorkletNode;
    const prevCreateUrl = URL.createObjectURL;
    const prevRevokeUrl = URL.revokeObjectURL;

    const posted: unknown[] = [];
    const revoked: string[] = [];
    let failAddModule = false;
    let suspendCalls = 0;
    let resumeCalls = 0;
    let closeCalls = 0;
    let constructedContexts = 0;

    const mockParam = (init: number) => ({
      value: init,
      setTargetAtTime() {},
      setValueAtTime() {},
      linearRampToValueAtTime() {},
      cancelScheduledValues() {},
    });

    class WorkletAudioContext {
      sampleRate = 48000;
      currentTime = 0;
      state = 'running';
      destination = {};
      audioWorklet = {
        addModule: async (_url: string) => {
          if (failAddModule) throw new Error('CSP blocked blob');
        },
      };
      constructor() {
        constructedContexts++;
      }
      resume() {
        resumeCalls++;
        this.state = 'running';
        return Promise.resolve();
      }
      suspend() {
        suspendCalls++;
        this.state = 'suspended';
        return Promise.resolve();
      }
      close() {
        closeCalls++;
        this.state = 'closed';
        return Promise.resolve();
      }
      createBuffer(_ch: number, len: number) {
        const arr = [new Float32Array(len), new Float32Array(len)];
        return { getChannelData: (i: number) => arr[i]! };
      }
      createBufferSource() {
        return { buffer: null, loop: false, connect() {}, start() {}, stop() {} };
      }
      createChannelSplitter() {
        return { connect() {} };
      }
      createChannelMerger() {
        return { connect() {} };
      }
      createDynamicsCompressor() {
        return {
          threshold: mockParam(0),
          knee: mockParam(0),
          ratio: mockParam(0),
          attack: mockParam(0),
          release: mockParam(0),
          connect() {},
        };
      }
      createBiquadFilter() {
        return { type: 'lowpass', frequency: mockParam(350), Q: mockParam(1), connect() {} };
      }
      createGain() {
        return { gain: mockParam(1), connect() {} };
      }
    }

    class MockWorkletNode {
      port = {
        postMessage: (msg: unknown) => {
          posted.push(msg);
        },
      };
      connect() {}
      disconnect() {}
    }

    (globalThis as Record<string, unknown>).AudioContext = WorkletAudioContext;
    (globalThis as Record<string, unknown>).AudioWorkletNode = MockWorkletNode;
    URL.createObjectURL = () => 'blob:mock-worklet-url';
    URL.revokeObjectURL = (u: string) => {
      revoked.push(u);
    };

    try {
      // 1. Gesture unlock pre-creates shared context; DopplerAudio.start() adopts it without creating a second one
      const unlocked = unlockDopplerAudioGesture();
      assert.ok(unlocked);
      assert.equal(constructedContexts, 1);

      const audio = new DopplerAudio();
      audio.start();
      assert.equal(constructedContexts, 1, 'DopplerAudio.start() must adopt gesture-unlocked AudioContext');
      await new Promise((r) => setTimeout(r, 10));
      assert.equal(audio.isWorkletActive, true);
      assert.deepEqual(revoked, ['blob:mock-worklet-url'], 'Blob URL must be revoked immediately after addModule');

      // 2. Posting a frame batch reaches worklet port
      const col = new Float32Array(SPECTRAL_BINS).fill(0.5);
      audio.update(col, -1, 1, 2.5e6, { aliasing: true, prfHz: 5000, wallFilterMps: 0.08, modality: 'pw' }, 0);
      assert.ok(posted.some((m) => (m as { type?: string }).type === 'batch'));

      // 3. Persistent suspend / resume preserves AudioContext without closing it, and toggling ON again
      //    inside a user click gesture resumes the ACTIVE context without leaking a second AudioContext!
      audio.suspend();
      assert.equal(audio.isSuspended, true);
      assert.equal(closeCalls, 0);
      assert.ok(posted.some((m) => (m as { type?: string }).type === 'silence'));

      const resumesBeforeToggleOn = resumeCalls;
      const reUnlocked = unlockDopplerAudioGesture();
      assert.equal(reUnlocked, unlocked, 'Toggle ON->OFF->ON must resume the active AudioContext');
      assert.equal(constructedContexts, 1, 'Toggle ON->OFF->ON must NEVER leak a second AudioContext');
      assert.ok(resumeCalls > resumesBeforeToggleOn, 'Toggle ON gesture must synchronously invoke resume() for Safari/iOS');

      audio.resume();
      assert.equal(audio.isSuspended, false);
      assert.ok(posted.some((m) => (m as { type?: string }).type === 'resume'));
      assert.equal(closeCalls, 0);

      audio.stop();

      // 4. Seamless Biquad fallback when audioWorklet.addModule fails
      failAddModule = true;
      const fallbackAudio = new DopplerAudio();
      fallbackAudio.start();
      await new Promise((r) => setTimeout(r, 10));
      assert.equal(fallbackAudio.isWorkletActive, false, 'Failed addModule must fall back to Biquad graph');
      assert.equal(revoked.length, 2, 'Blob URL must still be revoked even when addModule throws');
      // Calling update on fallback must not throw
      fallbackAudio.update(col, -1, 1, 2.5e6, { aliasing: true, prfHz: 5000, wallFilterMps: 0.08, modality: 'pw' }, 0.5);
      fallbackAudio.stop();
      assert.ok(suspendCalls >= 0 && resumeCalls >= 0);
    } finally {
      delete (globalThis as Record<string, unknown>).__echotwinSharedAudioCtx;
      delete (globalThis as Record<string, unknown>).__echotwinActiveAudioCtx;
      (globalThis as Record<string, unknown>).AudioContext = prevCtx;
      (globalThis as Record<string, unknown>).AudioWorkletNode = prevNode;
      URL.createObjectURL = prevCreateUrl;
      URL.revokeObjectURL = prevRevokeUrl;
    }
  });

  it('drains 30 consecutive 30 fps (4-col) and 60 fps (3-col) batches in real time with zero dropped columns', () => {
    const col = new Float32Array(SPECTRAL_BINS).fill(0.4);
    for (const cfg of [
      { label: '30fps 4-col', frameDtS: 1 / 30, cols: 4 },
      { label: '60fps 3-col', frameDtS: 1 / 60, cols: 3 },
      { label: '60fps 4-col', frameDtS: 1 / 60, cols: 4 },
    ]) {
      const synth = new DopplerWorkletSynth(48000);
      const packed = new Float32Array(cfg.cols * SPECTRAL_BINS);
      for (let i = 0; i < cfg.cols; i++) packed.set(col, i * SPECTRAL_BINS);
      const weights = new Float32Array(cfg.cols);
      const blockL = new Float32Array(128);
      const blockR = new Float32Array(128);
      let sampleBudget = 0;

      for (let frame = 0; frame < 30; frame++) {
        synth.handleMessage({
          type: 'batch',
          columns: packed,
          columnCount: cfg.cols,
          columnClickWeights: weights,
          burstDurationS: cfg.frameDtS,
          vMin: -1.2,
          vMax: 1.2,
          f0Hz: 2.5e6,
          aliasing: true,
          prfHz: 5000,
          wallFilterMps: 0.08,
          signalPower: 1,
          gainDb: 0,
          tissue: false,
          invert: false,
          modality: 'pw',
          clicks: [],
        });
        sampleBudget += cfg.frameDtS * 48000;
        while (sampleBudget >= 128) {
          synth.processBlock(blockL, blockR);
          sampleBudget -= 128;
        }
      }
      assert.equal(
        synth.getDroppedCount(),
        0,
        `${cfg.label}: exact time-carrying hop scheduler must drop 0 columns (dropped=${synth.getDroppedCount()})`,
      );
      assert.ok(
        synth.getQueueLength() <= cfg.cols,
        `${cfg.label}: queue must stay bounded (len=${synth.getQueueLength()})`,
      );
    }
  });
});
