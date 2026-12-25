import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { useHudStore, useSimStore } from '@/app/store';
import { frameBus } from '@/app/frameBus';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { heartDirToTorso, heartToTorso } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose, ROOT_EXCURSION } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { applySpectralRejectCurve } from '@/simulator/core/strip/stripPainter';
import { buildFlowParams, sampleFlow, type FlowSample } from '@/simulator/doppler/flow-primitives/flowField';
import { aorticRegurgitantFrame } from '@/simulator/doppler/flow-primitives/regurgitantJets';
import {
  isClickColumn,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralDisplayLevel,
  spectralRange,
} from '@/simulator/doppler/spectral/spectrum';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { buildLineKernels } from '@/simulator/renderer/acoustic/psf';
import { MmodeLineBuffers, synthesizeMmodeLine } from '@/simulator/renderer/procedural/mmodeScatter';
import { sceneLattice } from '@/core/noise';
import { add, dot, normalize, radToDeg, scale, sub } from '@/core/vec3';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

describe('R98 Wave 3 · Spectral CW/TDI, Severe AS PLAX Color, and M-Mode Visual Fidelity (PR #109)', () => {
  it('focusAvCw and focusArCw return exact valve/AR-orifice cursors aligned within 20° and store stays immune to stale HUD', async () => {
    for (const caseId of ['aortic-regurgitation-severe', 'aortic-stenosis-severe'] as const) {
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const flow = buildFlowParams(c, heart, tables, thorax);
      const canon = canonicalControl(getViewTarget('a5c'), heart, thorax);
      const isAr = caseId === 'aortic-regurgitation-severe';
      const core = new SimulatorCore(c, {
        ...baseInput(),
        probe: canon,
        modality: '2d',
        quality: 'low',
        rendererBackend: 'procedural',
        display: { width: 480, height: 380 },
      });
      try {
        core.step(0.05);
        const focused = core.request({ kind: 'canonicalControl', viewId: 'a5c', focus: isAr ? 'ar-cw' : 'av-cw' });
        assert.ok(focused?.kind === 'canonicalControl', `${caseId}: canonicalControl request failed`);
        assert.ok(
          focused.cursorThetaRad !== undefined && Number.isFinite(focused.cursorThetaRad),
          `${caseId}: cursorThetaRad must be finite`,
        );
        assert.ok(
          focused.gateDepthCm !== undefined &&
            Number.isFinite(focused.gateDepthCm) &&
            focused.gateDepthCm > 6 &&
            focused.gateDepthCm < 20,
          `${caseId}: gateDepthCm=${focused.gateDepthCm} out of anatomical range`,
        );

        const beam = beamFrameFromPose(poseFromControl(thorax, focused.control));
        const ph = isAr
          ? Math.min(0.95, (tables.timings.ejectionEndS + 0.06) / tables.rrS)
          : (tables.timings.ejectionStartS + tables.timings.ejectionEndS) / (2 * tables.rrS);
        const hp = computeHeartPose(heart, cycleStateAt(tables, ph, flow.flowPeaks));
        const arFrame = isAr ? aorticRegurgitantFrame(flow, hp) : null;
        const axisH = arFrame ? arFrame.axis : flow.avAxis;
        const axisT = heartDirToTorso(heart.frame, axisH);
        const ray = add(
          scale(beam.forward, Math.cos(focused.cursorThetaRad)),
          scale(beam.lateral, Math.sin(focused.cursorThetaRad)),
        );
        const angleDeg = radToDeg(Math.acos(Math.min(1, Math.abs(dot(normalize(ray), axisT)))));
        assert.ok(angleDeg <= 20.0, `${caseId}: expected aligned CW angle <= 20°, got ${angleDeg.toFixed(1)}°`);

        // Verify end-to-end CW spectrum on focused control + cursor captures the primary pathology jet
        const sp = {
          ...spectralDefaultsFor('cw'),
          scaleMps: 4.5,
          baselineShiftMps: isAr ? 1.0 : -1.5,
        };
        core.setInput({
          ...baseInput(),
          probe: focused.control,
          modality: 'cw',
          cursorThetaRad: focused.cursorThetaRad,
          gateDepthCm: focused.gateDepthCm,
          spectral: sp,
          quality: 'low',
          rendererBackend: 'procedural',
          display: { width: 480, height: 380 },
        });
        for (let i = 0; i < 42; i++) core.step(0.05, false);
        const st = core.spectralStrip;
        const { vMin, vMax } = spectralRange(sp);
        const span = vMax - vMin;
        let maxJet = 0;
        const bodyGrays: number[] = [];
        for (let col = 0; col < Math.min(st.cols, st.head); col++) {
          const env = st.data!.subarray(col * SPECTRAL_BINS, (col + 1) * SPECTRAL_BINS);
          if (isClickColumn(env, sp, true)) continue;
          for (let b = 0; b < SPECTRAL_BINS; b++) {
            const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
            const signed = isAr ? v : -v;
            if (signed > sp.wallFilterMps * 1.2 && env[b]! > 0.32) {
              if (signed > maxJet) maxJet = signed;
              if (signed >= 0.8 && signed <= 3.2) {
                bodyGrays.push(
                  applySpectralRejectCurve(spectralDisplayLevel(st.display![col * SPECTRAL_BINS + b]!, 0), 0) * 255,
                );
              }
            }
          }
        }
        assert.ok(
          maxJet >= (isAr ? 3.6 : 4.2),
          `${caseId}: expected strong CW jet peak >= ${isAr ? 3.6 : 4.2} m/s, got ${maxJet.toFixed(2)} m/s`,
        );
        // 1-look CW ultrasonic speckle keeps interior granular (SD >= 30, vs ~21 with 2-look flat paint)
        assert.ok(bodyGrays.length > 200, `${caseId}: expected populated CW jet interior`);
        const mean = bodyGrays.reduce((a, b) => a + b, 0) / bodyGrays.length;
        const sd = Math.sqrt(bodyGrays.reduce((a, b) => a + (b - mean) ** 2, 0) / bodyGrays.length);
        assert.ok(
          sd >= 30,
          `${caseId}: expected granular 1-look CW speckle SD >= 30, got ${sd.toFixed(1)} (mean=${mean.toFixed(1)})`,
        );
      } finally {
        core.dispose();
      }
    }

    // Store handoff: stale HUD still reporting PLAX must NEVER hijack untouched A5C -> CW scale or cursor
    const savedSim = useSimStore.getState();
    const savedHud = useHudStore.getState();
    const savedReq = frameBus.request;
    try {
      const c = loadCaseById('aortic-regurgitation-severe');
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const canon = canonicalControl(getViewTarget('a5c'), heart, thorax);
      const plax = canonicalControl(getViewTarget('plax'), heart, thorax);
      const arCore = new SimulatorCore(c, { ...baseInput(), probe: canon, modality: '2d', quality: 'low', rendererBackend: 'procedural' });
      arCore.step(0.05);
      const arFocus = arCore.request({ kind: 'canonicalControl', viewId: 'a5c', focus: 'ar-cw' });
      arCore.dispose();
      assert.ok(arFocus?.kind === 'canonicalControl' && arFocus.cursorThetaRad !== undefined && arFocus.gateDepthCm !== undefined);

      frameBus.request = async (req) => {
        if (req.kind === 'canonicalControl' && req.viewId === 'a5c') {
          return req.focus === 'ar-cw'
            ? arFocus
            : { kind: 'canonicalControl', control: canon };
        }
        return null;
      };
      useSimStore.setState({
        mode: 'sandbox',
        examFinished: false,
        caseId: 'aortic-regurgitation-severe',
        anatomy: 'analytic',
        patient: REST_PATIENT,
        modality: '2d',
        frozen: false,
        presetAnim: null,
        a5cFramedPreset: null,
        trCwPreset: null,
        pwAlignPreset: null,
        spectralByMode: {},
        cursorByMode: {},
        cursorCustom: false,
      });
      await useSimStore.getState().startPresetView('a5c', { byLearner: true });
      const anim = useSimStore.getState().presetAnim;
      assert.ok(anim, 'expected A5C preset animation');
      useSimStore.getState().tickPresetAnimation(anim.startMs + anim.durationMs + 50);

      // Inject stale PLAX HUD frame (reproducing post-loadCase worker lag)
      useHudStore.setState({
        hud: {
          acquisition: { caseId: 'aortic-regurgitation-severe' },
          view: { bestViewId: 'plax', score: 96, probe: plax },
        } as unknown as SimOutput,
      });

      useSimStore.getState().setModality('cw');
      const cw = useSimStore.getState();
      assert.equal(cw.spectral.scaleMps, 4.5, 'Severe AR A5C CW must keep 4.5 m/s AR scale despite stale PLAX HUD');
      assert.equal(cw.spectral.baselineShiftMps, 1.0, 'Severe AR A5C CW must shift baseline +1.0 m/s for upward AR jet');
      assert.ok(
        Math.abs(cw.cursorThetaRad - arFocus.cursorThetaRad) < 1e-4,
        `expected exact AR cursor theta ${arFocus.cursorThetaRad.toFixed(3)}, got ${cw.cursorThetaRad.toFixed(3)}`,
      );
      assert.ok(
        Math.abs(cw.gateDepthCm - arFocus.gateDepthCm) < 1e-3,
        `expected exact AR gate depth ${arFocus.gateDepthCm.toFixed(2)}, got ${cw.gateDepthCm.toFixed(2)}`,
      );
    } finally {
      frameBus.request = savedReq;
      useSimStore.setState(savedSim);
      useHudStore.setState(savedHud);
    }
  });

  it('bridges severe AS PLAX proximal LVOT convergence smoothly into post-stenotic STJ/AscAo turbulent mosaic while keeping pre-valve LVOT laminar', () => {
    const c = loadCaseById('aortic-stenosis-severe');
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const flow = buildFlowParams(c, heart, tables, thorax);
    const ph = 0.22;
    const hp = computeHeartPose(heart, cycleStateAt(tables, ph, flow.flowPeaks));
    const plaxBeam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)));
    const cz = flow.avCenter.z + hp.zAnn * ROOT_EXCURSION;
    const ax = flow.avAxis;

    const sampleStation = (tAv: number, st: Structure) => {
      const x0 = flow.avCenter.x + hp.swingX + ax.x * tAv;
      const y = flow.avCenter.y + ax.y * tAv;
      const z = cz + ax.z * tAv;
      const f: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, mixingWidthMps: 0, present: 0 };
      sampleFlow(flow, tables, hp, ph, x0, y, z, f, st);
      const ptT = heartToTorso(heart.frame, { x: x0, y, z });
      const ray = normalize(sub(ptT, plaxBeam.origin));
      const vT = heartDirToTorso(heart.frame, { x: f.vx, y: f.vy, z: f.vz });
      return { f, vPlax: -dot(vT, ray), speed: Math.hypot(f.vx, f.vy, f.vz) };
    };

    // PW LVOT VTI reference plane at tAv = -0.5 cm remains exact Q/A_LVOT and strictly laminar
    const pwPlane = sampleStation(-0.5, Structure.Lvot);
    assert.ok(pwPlane.f.dispersion <= 0.08 && (pwPlane.f.mixingWidthMps ?? 0) === 0);

    // Immediate proximal stenotic convergence at tAv = -0.2 cm bridges above the 0.20 m/s PLAX color wall filter
    // without triggering false upstream mosaic turbulence
    const preConv = sampleStation(-0.2, Structure.Lvot);
    assert.ok(
      Math.abs(preConv.vPlax) > 0.23,
      `expected proximal AS convergence |vPlax| > 0.23 m/s (no dark gap), got ${Math.abs(preConv.vPlax).toFixed(3)} m/s`,
    );
    assert.ok(
      preConv.f.dispersion <= 0.08 && (preConv.f.mixingWidthMps ?? 0) === 0,
      `proximal AS LVOT convergence must remain laminar (disp=${preConv.f.dispersion.toFixed(3)}, mix=${preConv.f.mixingWidthMps})`,
    );

    // Post-stenotic turbulent jet remains richly turbulent across sinuses, STJ, and proximal ascending aorta
    for (const [tAv, st] of [
      [0.6, Structure.AorticRoot],
      [1.6, Structure.AorticRoot],
      [2.6, Structure.AscendingAorta],
      [3.2, Structure.AscendingAorta],
    ] as const) {
      const post = sampleStation(tAv, st);
      assert.ok(
        post.f.dispersion >= 0.55 && (post.f.mixingWidthMps ?? 0) >= 0.35,
        `expected sustained post-stenotic mosaic at tAv=${tAv} cm (disp=${post.f.dispersion.toFixed(2)}, mix=${(post.f.mixingWidthMps ?? 0).toFixed(2)})`,
      );
    }
  });

  it('decorrelates M-mode LV myocardial layers across pulses with exact pulse-0 identity and period-128 closure', () => {
    const c = loadCaseById('normal-excellent-window');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)));
    const depthCm = 16;
    const samples = 256;
    const spec = {
      lines: 96,
      samples,
      depthCm,
      sectorRad: (80 * Math.PI) / 180,
      focusCm: 9,
      elevationSamples: 1,
    };
    const kernels = buildLineKernels(spec, samples, 2.5, true);
    const ctx = { latA: sceneLattice(101, 0), latB: sceneLattice(101, 1), latC: sceneLattice(101, 2) };
    const bufs = new MmodeLineBuffers();

    const st = new Uint8Array(samples).fill(Structure.LvCavity);
    const ti = new Uint8Array(samples).fill(Tissue.Blood);
    for (let i = 70; i < 110; i++) {
      st[i] = Structure.LvWallSeptal;
      ti[i] = Tissue.Myocardium;
    }

    const runPulse = (pulse: number): Float32Array => {
      bufs.prepare(samples, kernels, beam, heart.frame, 0, pulse);
      bufs.re.fill(0);
      bufs.im.fill(0);
      for (let i = 70; i < 110; i++) {
        bufs.sigma[i] = 1.0;
        bufs.along[i] = Number.NaN;
        bufs.across[i] = 0.2;
        bufs.elevation[i] = 0.1;
      }
      const amp = new Float32Array(samples);
      synthesizeMmodeLine(bufs, ctx, kernels, depthCm, samples, st, ti, amp);
      return amp;
    };

    const p0 = runPulse(0);
    const p32 = runPulse(32);
    const p128 = runPulse(128);

    // Exact period-128 wrap closure
    for (let i = 70; i < 110; i++) {
      assert.ok(
        Math.abs(p0[i]! - p128[i]!) < 1e-6,
        `expected exact period-128 wrap at sample ${i}: ${p0[i]} vs ${p128[i]}`,
      );
    }

    // Pulse 32 decorrelates myocardial interior visibly from pulse 0
    let diffEnergy = 0;
    let baseEnergy = 0;
    for (let i = 75; i < 105; i++) {
      diffEnergy += (p32[i]! - p0[i]!) ** 2;
      baseEnergy += p0[i]! ** 2;
    }
    const relDiff = Math.sqrt(diffEnergy / Math.max(1e-9, baseEnergy));
    assert.ok(relDiff > 0.2, `expected visible LV myocardial speckle modulation across pulses, got relDiff=${relDiff.toFixed(3)}`);
  });
});
