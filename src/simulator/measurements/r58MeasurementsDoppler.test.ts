import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { autoMeasureMitralInflow, autoMeasureRvotAt } from '@/simulator/core/strip/autoMeasureSpectral';
import { autoMeasureTapse } from '@/simulator/core/strip/autoMeasureTapse';
import { autoMeasureTdiEPrime } from '@/simulator/core/strip/autoMeasureTdi';
import { computeDopplerAudioFrame, weightToClickLevel } from '@/simulator/doppler/audio/dopplerAudioModel';
import {
  presentSpectralColumn,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralRange,
} from '@/simulator/doppler/spectral/spectrum';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { extractIvcDiameter } from './autoIvc';
import { extractLaContour } from './autoLaVolume';
import { extractPlaxLaAp } from './autoPlax';
import { mitralCwCursor } from './mitralCwCursor';
import { trCursorInPlane } from './tricuspidWindow';
import type { CineFrame } from '@/simulator/core/cineBuffer';

describe('Ronda 58 — Clinical Measurements & Doppler Accuracy / Physical Fixes', () => {
  it('P0-1: autoMeasureTapse tracks beats wrapping across cols-1 -> 0 and preserves real stripBeatIndex', () => {
    const samples = 220;
    const cols = 160;
    const depth = 16;
    const ed = 11.4;
    const excursion = 1.9;
    // Place head at col 48 so a single complete beat spans cols 52..159 -> 0..45 (wrapped across 159 -> 0!)
    const head = 48;
    const grey = new Uint8ClampedArray(samples * cols);
    const phases = new Float32Array(cols);
    const times = new Float64Array(cols);
    const beats = new Uint32Array(cols);
    const dt = 0.008;
    const startCol = (head + 2) % cols;
    const totalActive = cols - 4;
    const bump = (z: number, c: number, s: number) => Math.exp(-0.5 * ((z - c) / s) ** 2);
    for (let k = 0; k < totalActive; k++) {
      const c = (startCol + k) % cols;
      const ph = k / (totalActive - 1);
      phases[c] = ph;
      times[c] = 10.0 + k * dt;
      beats[c] = 7;
      const prog =
        ph < 0.05
          ? 0
          : ph < 0.36
            ? 0.5 - 0.5 * Math.cos((Math.PI * (ph - 0.05)) / 0.31)
            : ph <= 0.44
              ? 1
              : Math.max(0, 1 - (ph - 0.44) / 0.35);
      const ridge = ed - excursion * prog;
      for (let s = 0; s < samples; s++) {
        const z = ((s + 0.5) * depth) / samples;
        grey[s * cols + c] = 22 + 165 * bump(z, ridge + 0.09, 0.09) + 120 * bump(z, 13.6, 0.12);
      }
    }
    const marks = {
      ejectionStart: 0.07,
      ejectionEnd: 0.37,
      endSystole: 0.37,
      mitralOpen: 0.45,
      eEnd: 0.72,
      aStart: 0.83,
      aPeak: 0.89,
      aEnd: 0.99,
      hasAWave: true,
    };
    const res = autoMeasureTapse(
      grey,
      samples,
      cols,
      cols,
      head,
      depth,
      ed,
      phases,
      times,
      marks,
      'm-mode',
      undefined,
      beats,
    );
    assert.ok(res.ok && res.target === 'tapse', `Wrapped TAPSE beat must succeed, got ${JSON.stringify(res)}`);
    assert.equal(res.beatIndex, 7, `Expected real stripBeatIndex=7, got ${res.beatIndex}`);
    assert.ok(
      Math.abs(res.tapseCm - excursion) < 0.15,
      `Wrapped TAPSE expected ~${excursion} cm, got ${res.tapseCm.toFixed(2)} cm`,
    );
  });

  it('P0-2: computeDopplerAudioFrame strips broadband valve-click pedestal from bandpass flow channels', () => {
    const s = { ...spectralDefaultsFor('cw'), scaleMps: 4.0, baselineShiftMps: 0, wallFilterMps: 0.2 };
    const { vMin, vMax } = spectralRange(s);
    const makeCol = (clickW: number) => {
      const col = new Float32Array(SPECTRAL_BINS);
      // Narrow laminar flow peak near +1.5 m/s (bin index around 80)
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * (vMax - vMin);
        col[b] = 0.8 * Math.exp(-0.5 * ((v - 1.5) / 0.18) ** 2);
      }
      presentSpectralColumn(col, s, 10, 42, 2.5, 0.7, clickW, undefined, 0.1, false, 0, 1, 0, 1, clickW);
      return col;
    };
    const clean = computeDopplerAudioFrame(makeCol(0), vMin, vMax, 2.5e6, {
      aliasing: false,
      wallFilterMps: s.wallFilterMps,
      gainDb: s.gainDb,
      clickWeight: 0,
    });
    const clicked = computeDopplerAudioFrame(makeCol(0.85), vMin, vMax, 2.5e6, {
      aliasing: false,
      wallFilterMps: s.wallFilterMps,
      gainDb: s.gainDb,
      clickWeight: 0.85,
    });
    assert.ok(
      Math.abs(clicked.clickLevel - weightToClickLevel(0.85, 1)) < 1e-9,
      'Dedicated click channel preserves physical clickLevel',
    );
    // Away (negative-velocity) channel has zero real flow: click pedestal must not cause a broadband burst
    const awaySumClean = clean.away.reduce((acc, b) => acc + b.gain, 0);
    const awaySumClicked = clicked.away.reduce((acc, b) => acc + b.gain, 0);
    assert.ok(
      awaySumClicked <= awaySumClean + 0.25,
      `Away bandpass channel must stay quiet during valve click (clean=${awaySumClean.toFixed(3)} vs clicked=${awaySumClicked.toFixed(3)})`,
    );
  });

  it('P0-3: mitralCwCursor and trCursorInPlane query flow.anatomy.classifier when present (Rodero CT)', () => {
    const c = loadCaseById('mitral-stenosis-severe');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const core = new SimulatorCore(c, {
      ...baseInput(),
      probe: ctrl,
      modality: '2d',
      quality: 'low',
      rendererBackend: 'procedural',
    });
    try {
      core.step(0.032);
      const frame = (core as unknown as { cine: { select: (o: number) => CineFrame | null } }).cine.select(0)!;
      assert.ok(frame, 'Expected a rendered CineFrame');
      let mvCalls = 0;
      let trCalls = 0;
      const mvFrame: CineFrame = {
        ...frame,
        flow: {
          ...frame.flow,
          anatomy: {
            classifier: () => (_x: number, _y: number, _z: number, out: { tissue: number; structure: number }) => {
              mvCalls++;
              out.tissue = Tissue.Blood;
              out.structure = Structure.LvCavity;
              return true;
            },
          } as unknown as CineFrame['flow']['anatomy'],
        },
      };
      mitralCwCursor(mvFrame);
      assert.ok(mvCalls > 20, `mitralCwCursor must use flow.anatomy.classifier (calls=${mvCalls})`);

      const trFrame: CineFrame = {
        ...frame,
        flow: {
          ...frame.flow,
          anatomy: {
            classifier: () => (_x: number, _y: number, _z: number, out: { tissue: number; structure: number }) => {
              trCalls++;
              out.tissue = Tissue.Blood;
              out.structure = Structure.RaCavity;
              return true;
            },
          } as unknown as CineFrame['flow']['anatomy'],
        },
      };
      trCursorInPlane(trFrame);
      assert.ok(trCalls > 20, `trCursorInPlane must use flow.anatomy.classifier (calls=${trCalls})`);
    } finally {
      core.dispose();
    }
  });

  it('P0-5: diastolicArCwCursorFromCine aligns directly to the diastolic AR jet in severe AR and falls back in normal', () => {
    for (const caseId of ['aortic-regurgitation-severe', 'normal-excellent-window'] as const) {
      const c = loadCaseById(caseId);
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const base = canonicalControl(getViewTarget('a5c'), heart, thorax);
      const core = new SimulatorCore(c, {
        ...baseInput(),
        probe: base,
        modality: '2d',
        quality: 'low',
        rendererBackend: 'procedural',
      });
      try {
        core.step(0.032);
        const aim = core.request({ kind: 'canonicalControl', viewId: 'a5c', focus: 'ar-cw' });
        assert.ok(aim?.kind === 'canonicalControl');
        core.setInput({ ...baseInput(), probe: aim.control, modality: '2d', quality: 'low', rendererBackend: 'procedural' });
        for (let i = 0; i < 30; i++) core.step(0.04);
        const res = core.request({ kind: 'autoDopplerTarget', target: 'av-cw', forAr: true });
        assert.ok(res?.kind === 'autoDopplerTarget' && res.result.ok, `${caseId}: forAr target failed: ${JSON.stringify(res)}`);
        if (caseId === 'aortic-regurgitation-severe') {
          assert.ok(res.result.aorticEjection, 'AR CW target must report alignment metrics');
          assert.ok(
            res.result.aorticEjection.angleDeg <= 24,
            `AR diastolic CW angle expected <= 24°, got ${res.result.aorticEjection.angleDeg.toFixed(1)}°`,
          );
          assert.ok(
            res.result.aorticEjection.signalMps >= 1.5,
            `AR diastolic CW must detect high-velocity AR jet, got ${res.result.aorticEjection.signalMps.toFixed(2)} m/s`,
          );
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('P1-6 & P1-7: PLAX la-ap accepts DescendingAorta as posterior LA border and ivsd/lvpwd remove stepCm negative bias', () => {
    // 1. Verify ivsd & lvpwd sub-cell 0.5-crossing accuracy on normal PLAX (<= 10% error)
    const c = loadCaseById('normal-excellent-window');
    const truth = computeGroundTruth(c);
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('plax'), heart, thorax);
    const core = new SimulatorCore(c, {
      ...baseInput(),
      probe: ctrl,
      settings: { ...baseInput().settings, sectorDeg: 100 },
      modality: '2d',
      quality: 'low',
      rendererBackend: 'procedural',
    });
    try {
      for (let i = 0; i < 42; i++) core.step(0.035);
      const res = core.request({ kind: 'autoPlax' });
      assert.ok(res?.kind === 'autoPlax' && res.result.ok, 'normal autoPlax failed');
      const byId = new Map(res.result.calipers.map((cal) => [cal.measurementId, cal.valueCm]));
      const ivsd = byId.get('ivsd')!;
      const lvpwd = byId.get('lvpwd')!;
      assert.ok(
        Math.abs(ivsd - truth.lv.ivsdCm) / truth.lv.ivsdCm <= 0.1,
        `Normal ivsd expected <=10% error, got ${ivsd.toFixed(3)} vs ${truth.lv.ivsdCm}`,
      );
      assert.ok(
        Math.abs(lvpwd - truth.lv.lvpwdCm) / truth.lv.lvpwdCm <= 0.1,
        `Normal lvpwd expected <=10% error, got ${lvpwd.toFixed(3)} vs ${truth.lv.lvpwdCm}`,
      );

      // 2. Verify extractPlaxLaAp accepts a dilated LA whose posterior boundary abuts DescendingAorta directly
      const f = (core as unknown as { cine: { select: (o: number) => CineFrame | null } }).cine.select(0)!;
      const patched = new Uint8Array(f.structure);
      // Replace Pericardium/LaWall/PosteriorMediastinum immediately posterior to LaCavity with DescendingAorta
      const { lines, samples } = f.spec;
      for (let li = 0; li < lines; li++) {
        let lastLa = -1;
        for (let si = 0; si < samples; si++) {
          if (patched[li * samples + si] === Structure.LaCavity) lastLa = si;
        }
        if (lastLa > 0) {
          for (let k = 1; k <= 8 && lastLa + k < samples; k++) {
            patched[li * samples + lastLa + k] = Structure.DescendingAorta;
          }
        }
      }
      const laSeg = extractPlaxLaAp(patched, f.spec);
      assert.ok(
        laSeg && laSeg.lengthCm >= 2.2,
        `extractPlaxLaAp must accept DescendingAorta posterior boundary, got ${JSON.stringify(laSeg)}`,
      );
    } finally {
      core.dispose();
    }
  });

  it('P1-8: extractIvcDiameter preserves strongly collapsed inspiratory IVC (< 0.45 cm) without hard-cutoff jump', () => {
    const spec = { lines: 160, samples: 320, sectorRad: 1.4, depthCm: 16 };
    const measureSynth = (halfHeightCm: number) => {
      const structure = new Uint8Array(spec.lines * spec.samples).fill(Structure.Liver);
      const display = new Uint8ClampedArray(spec.lines * spec.samples).fill(90);
      for (let li = 0; li < spec.lines; li++) {
        const th = -0.5 * spec.sectorRad + ((li + 0.5) / spec.lines) * spec.sectorRad;
        for (let si = 0; si < spec.samples; si++) {
          const r = ((si + 0.5) * spec.depthCm) / spec.samples;
          const x = r * Math.sin(th);
          const y = r * Math.cos(th);
          const k = li * spec.samples + si;
          // RA at x > 1.5, horizontal IVC channel from x = -3.5..1.5 centred at y = 8.5
          if (x > 1.5 && Math.hypot(x - 2.6, y - 8.5) < 1.3) {
            structure[k] = Structure.RaCavity;
            display[k] = 20;
          } else if (x >= -3.5 && x <= 1.6 && Math.abs(y - 8.5) <= halfHeightCm) {
            structure[k] = Structure.Ivc;
            // Bright vessel wall specular edge within 0.06 cm of boundary
            display[k] = Math.abs(y - 8.5) >= halfHeightCm - 0.05 ? 150 : 18;
          }
        }
      }
      return extractIvcDiameter(structure, spec, display);
    };
    const collapsed = measureSynth(0.18); // 0.36 cm geometric lumen -> trims smoothly to ~0.26–0.32 cm
    const ultraCollapsed = measureSynth(0.13); // 0.26 cm geometric lumen -> must NOT return null
    const mid = measureSynth(0.24); // 0.48 cm lumen
    assert.ok(
      ultraCollapsed && ultraCollapsed.valueCm >= 0.15 && ultraCollapsed.valueCm <= 0.30,
      `Severely collapsed 0.26 cm IVC must succeed, got ${JSON.stringify(ultraCollapsed)}`,
    );
    assert.ok(collapsed && collapsed.valueCm >= 0.15, `Collapsed inspiratory IVC must succeed, got ${JSON.stringify(collapsed)}`);
    assert.ok(mid, 'Mid inspiratory IVC must succeed');
    assert.ok(
      mid.valueCm >= collapsed.valueCm - 0.04 && collapsed.valueCm >= ultraCollapsed.valueCm - 0.04,
      `IVC diameter must increase monotonically across 0.26..0.48 cm (${ultraCollapsed.valueCm.toFixed(3)}, ${collapsed.valueCm.toFixed(3)}, ${mid.valueCm.toFixed(3)})`,
    );
  });

  it('P1-10: extractLaContour anchors to MitralAnnulus hinges despite severe posterior leaflet prolapse into LA', () => {
    const spec = { lines: 150, samples: 300, sectorRad: 1.4, depthCm: 16 };
    const labels = new Uint8Array(spec.lines * spec.samples);
    for (let l = 0; l < spec.lines; l++) {
      for (let j = 0; j < spec.samples; j++) {
        const r = ((j + 0.5) * spec.depthCm) / spec.samples;
        const a = ((l + 0.5) / spec.lines - 0.5) * spec.sectorRad;
        const x = r * Math.sin(a);
        const y = r * Math.cos(a);
        const k = l * spec.samples + j;
        if (y < 9 && Math.abs(x) < 1.8 && y > 4.5) labels[k] = Structure.LvCavity;
        if (y >= 9 && ((y - 9) / 3.8) ** 2 + (x / 2.1) ** 2 < 1) labels[k] = Structure.LaCavity;
        if (y >= 8.9 && y <= 13.0 && x <= -2.1 && x >= -2.45) labels[k] = Structure.InteratrialSeptum;
        if (y >= 8.9 && y <= 13.0 && x >= 2.1 && x <= 2.45) labels[k] = Structure.LaWall;
        // Severe P2 prolapse billowing +0.55 cm deep into LaCavity (y = 9.55)
        if (Math.abs(x) < 1.9 && Math.abs(y - (9.0 + 0.55 * (1 - (x / 1.9) ** 2))) < 0.1)
          labels[k] = Structure.MitralPosterior;
        // True fibrous mitral annular hinges at x = ±2.05, y = 9.0
        if ((Math.abs(x + 2.05) < 0.16 || Math.abs(x - 2.05) < 0.16) && Math.abs(y - 9.0) < 0.14)
          labels[k] = Structure.MitralAnnulus;
      }
    }
    const la = extractLaContour(labels, spec);
    assert.ok(la, 'LA contour with prolapsing PML must succeed');
    const h1 = la.contourCm[0]!;
    const h2 = la.contourCm[la.contourCm.length - 1]!;
    assert.ok(
      Math.max(h1.y, h2.y) < 9.28 && Math.abs(h2.x - h1.x) > 3.6,
      `LA closing plane must stay on MitralAnnulus (y~9.0), got h1=${JSON.stringify(h1)} h2=${JSON.stringify(h2)}`,
    );

    // Also test a 12.4°-tilted mitral annulus (`yAnn = 9.0 + 0.22 * x`) with severe P2 prolapse:
    // rotation-invariant normal projection must still snap to the tilted fibrous hinges!
    const tilted = new Uint8Array(spec.lines * spec.samples);
    for (let l = 0; l < spec.lines; l++) {
      for (let j = 0; j < spec.samples; j++) {
        const r = ((j + 0.5) * spec.depthCm) / spec.samples;
        const a = ((l + 0.5) / spec.lines - 0.5) * spec.sectorRad;
        const x = r * Math.sin(a);
        const y = r * Math.cos(a);
        const yAnn = 9.0 + 0.22 * x;
        const k = l * spec.samples + j;
        if (y < yAnn && Math.abs(x) < 1.8 && y > 4.5) tilted[k] = Structure.LvCavity;
        if (y >= yAnn && ((y - yAnn) / 3.8) ** 2 + (x / 2.1) ** 2 < 1) tilted[k] = Structure.LaCavity;
        if (y >= yAnn - 0.1 && y <= yAnn + 4.0 && x <= -2.1 && x >= -2.45) tilted[k] = Structure.InteratrialSeptum;
        if (y >= yAnn - 0.1 && y <= yAnn + 4.0 && x >= 2.1 && x <= 2.45) tilted[k] = Structure.LaWall;
        if (Math.abs(x) < 1.9 && Math.abs(y - (yAnn + 0.55 * (1 - (x / 1.9) ** 2))) < 0.1)
          tilted[k] = Structure.MitralPosterior;
        if ((Math.abs(x + 2.05) < 0.16 || Math.abs(x - 2.05) < 0.16) && Math.abs(y - yAnn) < 0.14)
          tilted[k] = Structure.MitralAnnulus;
      }
    }
    const laTilt = extractLaContour(tilted, spec);
    assert.ok(laTilt, 'Tilted LA contour with prolapsing PML must succeed');
    const th1 = laTilt.contourCm[0]!;
    const th2 = laTilt.contourCm[laTilt.contourCm.length - 1]!;
    const err1 = Math.abs(th1.y - (9.0 + 0.22 * th1.x));
    const err2 = Math.abs(th2.y - (9.0 + 0.22 * th2.x));
    assert.ok(
      err1 < 0.25 && err2 < 0.25,
      `Tilted LA hinges must track tilted annulus plane (err1=${err1.toFixed(2)}, err2=${err2.toFixed(2)})`,
    );
  });

  it('P2-11 & P2-12: TDI e′ succeeds on AF phaseMarks (hasAWave:false, aStart:0), and RVOT AT / Mitral DT reduce quantization & spike bias', () => {
    // 1. TDI e' on AF with hasAWave:false, aStart:0
    const cols = 160;
    const tdiSettings = spectralDefaultsFor('tdi');
    const { vMin, vMax } = spectralRange(tdiSettings);
    const strip = new Float32Array(cols * SPECTRAL_BINS);
    const phases = new Float32Array(cols);
    const beats = new Uint32Array(cols);
    const times = new Float64Array(cols);
    for (let c = 0; c < cols; c++) {
      const ph = c / (cols - 1);
      phases[c] = ph;
      beats[c] = 1;
      times[c] = 1 + c * 0.005;
      // Negative diastolic e' wave peaking at -0.10 m/s around phase 0.56
      const vPeak = ph >= 0.45 && ph <= 0.72 ? -0.1 * Math.sin(((ph - 0.45) / 0.27) * Math.PI) : 0;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * (vMax - vMin);
        strip[c * SPECTRAL_BINS + b] =
          vPeak < -0.01 ? 0.85 * Math.exp(-0.5 * ((v - vPeak) / 0.012) ** 2) : 0.02;
      }
    }
    const afMarks = {
      ejectionStart: 0.08,
      ejectionEnd: 0.36,
      endSystole: 0.36,
      mitralOpen: 0.44,
      eEnd: 0.78,
      aStart: 0,
      aPeak: 0,
      aEnd: 0,
      hasAWave: false,
    };
    const tdiRes = autoMeasureTdiEPrime(strip, cols, cols, cols, phases, beats, times, tdiSettings, afMarks, 'tdi');
    assert.ok(tdiRes.ok && tdiRes.target === 'tdi-e-prime', `AF TDI e′ must succeed, got ${JSON.stringify(tdiRes)}`);
    const ePrimeCmPerS = Math.abs(tdiRes.ePrime.velocityMps) * 100;
    assert.ok(
      Math.abs(ePrimeCmPerS - 10.0) <= 1.2,
      `AF TDI e′ expected ~10 cm/s, got ${ePrimeCmPerS.toFixed(2)} cm/s`,
    );

    // 2. Mitral E-wave DT resilience against a single-column peak speckle spike
    const pwSettings = { ...spectralDefaultsFor('pw'), scaleMps: 1.2, baselineShiftMps: -0.4, sweepSpeedMmPerS: 50 as const };
    const pwRange = spectralRange(pwSettings);
    const pwStrip = new Float32Array(cols * SPECTRAL_BINS);
    const pwTimes = new Float64Array(cols);
    const pwPhases = new Float32Array(cols);
    const pwBeats = new Uint32Array(cols);
    const spc = 2.0 / cols; // 12.5 ms/col
    // Synthetic linear E deceleration: peaks at 0.85 m/s at col 80, falls linearly at 4.25 m/s² (true DT = 200 ms)
    // Add a +0.12 m/s single-column upward spike right at col 80!
    for (let c = 0; c < cols; c++) {
      pwTimes[c] = 1 + c * spc;
      pwPhases[c] = c / (cols - 1);
      pwBeats[c] = 1;
      let vE = 0;
      if (c >= 74 && c < 80) vE = 0.85 * ((c - 74) / 6);
      else if (c === 80) vE = 0.85 + 0.12; // single-column speckle spike
      else if (c > 80 && c <= 96) vE = Math.max(0, 0.85 - (c - 80) * spc * 4.25);
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = pwRange.vMax - ((b + 0.5) / SPECTRAL_BINS) * (pwRange.vMax - pwRange.vMin);
        pwStrip[c * SPECTRAL_BINS + b] = vE > 0.05 && v >= 0 && v <= vE ? 0.82 : 0.02;
      }
    }
    const mvRes = autoMeasureMitralInflow(
      pwStrip,
      cols,
      cols,
      cols,
      pwPhases,
      pwBeats,
      pwTimes,
      pwSettings,
      { ...afMarks, mitralOpen: 0.44, eEnd: 0.72 },
      'pw',
    );
    assert.ok(mvRes.ok && mvRes.target === 'mitral-inflow' && mvRes.dt, `Mitral inflow DT must succeed`);
    assert.ok(
      Math.abs(mvRes.dt.dtMs - 200) <= 35,
      `Unconstrained OLS DT expected ~200 ms despite peak spike, got ${mvRes.dt.dtMs.toFixed(0)} ms`,
    );

    // 3. RVOT AT sub-column smoothness (half-column shift produces < 0.75 * colDt change instead of 1-col jump)
    const rvSettings = { ...spectralDefaultsFor('pw'), scaleMps: 1.0, baselineShiftMps: 0.4, sweepSpeedMmPerS: 50 as const };
    const rvRange = spectralRange(rvSettings);
    const runRvotAt = (shiftCols: number) => {
      const st = new Float32Array(cols * SPECTRAL_BINS);
      for (let c = 0; c < cols; c++) {
        const u = (c - (20 + shiftCols)) / 10; // ~125 ms rise to peak at u=1
        const v = u > 0 && u < 2.6 ? -0.75 * Math.sin((Math.min(2.6, u) / 2.6) * Math.PI) : 0;
        for (let b = 0; b < SPECTRAL_BINS; b++) {
          const vb = rvRange.vMax - ((b + 0.5) / SPECTRAL_BINS) * (rvRange.vMax - rvRange.vMin);
          st[c * SPECTRAL_BINS + b] = v < -0.04 && vb <= 0 && vb >= v ? 0.82 : 0.02;
        }
      }
      return autoMeasureRvotAt(st, cols, cols, cols, pwPhases, pwBeats, pwTimes, rvSettings, afMarks, 'pw');
    };
    const at0 = runRvotAt(0);
    const atHalf = runRvotAt(0.5);
    assert.ok(at0.ok && at0.target === 'rvot-at' && atHalf.ok && atHalf.target === 'rvot-at');
    assert.ok(
      Math.abs(at0.atMs - atHalf.atMs) < 5.0,
      `Sub-column RVOT AT must stay invariant to 0.5-col phase shift (${at0.atMs.toFixed(1)} vs ${atHalf.atMs.toFixed(1)} ms)`,
    );
    // Caliper X interval must match atMs (sub-column fractional onsetXPx/peakXPx, zero quantization mismatch)
    const caliperMs = (atHalf.peakXPx - atHalf.onsetXPx) * spc * 1000;
    assert.ok(
      Math.abs(caliperMs - atHalf.atMs) < 0.5,
      `RVOT AT caliper span (${caliperMs.toFixed(2)} ms) must match atMs (${atHalf.atMs.toFixed(2)} ms)`,
    );
  });

  it('Adversarial guards: bilateral stripClickPedestal preserves shifted turbulent CW jets, and TAPSE prefers contiguous over wrapped beats', () => {
    // 1. Shifted-baseline CW turbulent MR/AS jet with instantWeight=0, clickWeight=0.85 must NOT be hollowed out
    const cwShifted = { ...spectralDefaultsFor('cw'), scaleMps: 3.0, baselineShiftMps: -2.4, wallFilterMps: 0.2 };
    const { vMin, vMax } = spectralRange(cwShifted);
    const colJet = new Float32Array(SPECTRAL_BINS);
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * (vMax - vMin);
      colJet[b] = v <= -0.2 && v >= -4.8 ? 0.85 * Math.exp(-0.5 * ((v + 1.8) / 1.5) ** 2) + 0.18 : 0;
    }
    presentSpectralColumn(colJet, cwShifted, 10, 42, 2.5, 0.7, 0.85, undefined, 0.1, false, 0, 1, 0, 1, 0);
    const refAudio = computeDopplerAudioFrame(colJet, vMin, vMax, 2.5e6, {
      aliasing: false,
      wallFilterMps: cwShifted.wallFilterMps,
      gainDb: 0,
      clickWeight: 0,
    });
    const clkAudio = computeDopplerAudioFrame(colJet, vMin, vMax, 2.5e6, {
      aliasing: false,
      wallFilterMps: cwShifted.wallFilterMps,
      gainDb: 0,
      clickWeight: 0.85,
    });
    const refAway = refAudio.away.reduce((s, b) => s + b.gain, 0);
    const clkAway = clkAudio.away.reduce((s, b) => s + b.gain, 0);
    assert.ok(
      clkAway >= refAway * 0.96,
      `Shifted turbulent CW jet (instantWeight=0) must not lose flow energy (ref=${refAway.toFixed(3)}, got=${clkAway.toFixed(3)})`,
    );

    // 2. Reduced-power quiet receiver hiss must not be stripped when instantWeight=0, clickWeight=0.8
    const cwUnshifted = { ...spectralDefaultsFor('cw'), scaleMps: 2.0, baselineShiftMps: 0, wallFilterMps: 0.15 };
    const uRange = spectralRange(cwUnshifted);
    const colQuiet = new Float32Array(SPECTRAL_BINS);
    presentSpectralColumn(colQuiet, cwUnshifted, 12, 42, 2.5, 0.7, 0.8, undefined, 0.1, false, 0, 1, 0, 0.05, 0);
    const qRef = computeDopplerAudioFrame(colQuiet, uRange.vMin, uRange.vMax, 2.5e6, {
      aliasing: false,
      wallFilterMps: cwUnshifted.wallFilterMps,
      gainDb: 0,
      signalPower: 0.05,
      clickWeight: 0,
    });
    const qClk = computeDopplerAudioFrame(colQuiet, uRange.vMin, uRange.vMax, 2.5e6, {
      aliasing: false,
      wallFilterMps: cwUnshifted.wallFilterMps,
      gainDb: 0,
      signalPower: 0.05,
      clickWeight: 0.8,
    });
    const qRefSum = qRef.toward.reduce((s, b) => s + b.gain, 0);
    const qClkSum = qClk.toward.reduce((s, b) => s + b.gain, 0);
    assert.ok(
      Math.abs(qClkSum - qRefSum) < 0.005,
      `Reduced-power receiver hiss must be preserved (ref=${qRefSum.toFixed(4)}, got=${qClkSum.toFixed(4)})`,
    );

    // 3. TAPSE prefers a contiguous beat (beat 6) over a newer wrapped beat (beat 7)
    const samples = 220;
    const cols = 240;
    const depth = 16;
    const ed = 11.4;
    const excursion = 1.9;
    const head = 104;
    const startCol = (head + 2) % cols; // 106 -> beat 6 = cols 106..223 (contiguous), beat 7 = 224..239->0..101 (wrapped)
    const grey = new Uint8ClampedArray(samples * cols);
    const phases = new Float32Array(cols);
    const times = new Float64Array(cols);
    const beats = new Uint32Array(cols);
    const bump = (z: number, c: number, s: number) => Math.exp(-0.5 * ((z - c) / s) ** 2);
    for (let bi = 0; bi < 2; bi++) {
      for (let j = 0; j < 118; j++) {
        const k = bi * 118 + j;
        const c = (startCol + k) % cols;
        const ph = j / 117;
        phases[c] = ph;
        times[c] = 1.0 + k * 0.008;
        beats[c] = 6 + bi;
        const tSys = Math.max(0, Math.min(1, (ph - 0.06) / 0.32));
        const dAnn =
          ph < 0.06
            ? ed
            : ph <= 0.38
              ? ed - excursion * Math.sin(tSys * Math.PI * 0.5)
              : ed - excursion * Math.cos(Math.min(1, (ph - 0.38) / 0.35) * Math.PI * 0.5);
        for (let s = 0; s < samples; s++) {
          const z = ((s + 0.5) * depth) / samples;
          grey[s * cols + c] = Math.round(14 + 175 * bump(z, dAnn, 0.14) + 120 * bump(z, 3.2, 0.25));
        }
      }
    }
    const tapseRes = autoMeasureTapse(
      grey,
      samples,
      cols,
      cols,
      head,
      depth,
      ed,
      phases,
      times,
      {
        ejectionStart: 0.07,
        ejectionEnd: 0.38,
        endSystole: 0.38,
        mitralOpen: 0.44,
        eEnd: 0.72,
        aStart: 0.82,
        aEnd: 0.97,
        hasAWave: true,
      },
      'm-mode',
      undefined,
      beats,
    );
    assert.ok(tapseRes.ok && tapseRes.target === 'tapse', `TAPSE must succeed: ${JSON.stringify(tapseRes)}`);
    assert.equal(tapseRes.beatIndex, 6, 'TAPSE must prefer contiguous beat 6 over newer wrapped beat 7');
    assert.ok(tapseRes.ed.xPx < tapseRes.es.xPx, `Contiguous TAPSE must have ed.xPx < es.xPx`);
  });
});
