import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { atrialReferenceHeart } from '@/simulator/anatomy/anchors';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { ivcCardiacPulse } from '@/simulator/anatomy/heartPose';
import { arLeafletFlutter, rheumaticDomingFactor, rheumaticOpeningCurve } from '@/simulator/anatomy/mitralValve';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, lvedpBBump } from '@/simulator/cardiac-cycle/cycleState';
import { findDopplerTargetFromPolar } from '@/simulator/measurements/autoDopplerTarget';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { applyConsole, createConsoleState, NO_ARTIFACTS } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { focusAnalyticRightVentricle } from '@/simulator/windows/rightAtrialFocus';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

describe('R111 Wave 16 · M-Mode Critical Rescue (TAPSE, Dynamic IVC, HOCM SAM+Diastole, Calcific AS VAo)', () => {
  it('delivers continuous high-SNR lateral tricuspid annulus TAPSE echo across ED and ES in Normal and PH', () => {
    const renderer = new ProceduralSliceRenderer();
    const settings = { ...DEFAULT_ACQUISITION, depthCm: 16 };
    const specLow = polarSpecFor(settings, 'low');
    const specHigh = polarSpecFor(settings, 'high');
    const S = 800;
    const amp = new Float32Array(S);
    const st = new Uint8Array(S);
    const tr = new Float32Array(S);
    const ti = new Uint8Array(S);
    const grey = new Uint8ClampedArray(S);
    const seg = new Uint8Array(S);

    for (const [cid, rMin, rMax, minExc, maxExc] of [
      ['normal-excellent-window', 9.8, 13.0, 1.5, 2.5],
      ['pulmonary-hypertension-rv', 11.4, 13.5, 0.75, 1.65],
    ] as const) {
      const c = loadCaseById(cid);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const ctrl = focusAnalyticRightVentricle(
        canonicalControl(getViewTarget('rv-focused')!, heart, thorax),
        heart,
        thorax,
        tables,
      );
      const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));
      const frame = allocPolarFrame(specLow);
      const physics = scenePhysicsFor(c, settings);
      renderer.render(
        { heart, thorax, heartPose: computeHeartPose(heart, cycleStateAt(tables, 0.04)), physics },
        beam,
        specLow,
        0,
        frame,
      );
      const tgt = findDopplerTargetFromPolar(frame.structure, specLow, 'tapse');
      assert.ok(tgt.ok, `${cid}: TAPSE auto-target must succeed`);

      const leadingEdgeAndPeakGrey = (phase: number, bandLo: number, bandHi: number) => {
        const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
        renderer.renderMmodeLine(
          { heart, thorax, heartPose: hp, physics },
          beam,
          specHigh,
          S,
          tgt.thetaRad,
          1,
          amp,
          st,
          tr,
          ti,
        );
        const cst = createConsoleState(1);
        applyConsole(
          { spec: { ...specHigh, lines: 1, samples: S }, amplitude: amp, structure: st, transmission: tr, tissue: ti, segment: seg },
          settings,
          cst,
          grey,
          NO_ARTIFACTS,
        );
        let bestGrey = 0;
        let leadR = 0;
        for (let i = 0; i < S; i++) {
          const r = ((i + 0.5) * 16) / S;
          if (r < bandLo || r > bandHi) continue;
          const g = grey[i]!;
          if (g > bestGrey) bestGrey = g;
          if (leadR === 0 && g >= 95) leadR = r;
        }
        return { bestGrey, leadR };
      };

      const ed = leadingEdgeAndPeakGrey(0.02, rMin, rMax);
      const midSys = leadingEdgeAndPeakGrey(0.28, rMin, rMax);
      const es = leadingEdgeAndPeakGrey(tables.timings.pulmonaryCloseS / tables.rrS, rMin, rMax);
      const midDia = leadingEdgeAndPeakGrey(0.72, rMin, rMax);
      for (const [label, res] of [
        ['ED', ed],
        ['midSys', midSys],
        ['ES', es],
        ['midDia', midDia],
      ] as const) {
        assert.ok(
          res.bestGrey >= 100 && res.leadR > 0,
          `${cid} ${label}: lateral TV annulus M-mode TGC display grey=${res.bestGrey} (leadR=${res.leadR.toFixed(2)}) must be >= 100 (no black dropout)`,
        );
      }
      const exc = ed.leadR - es.leadR;
      assert.ok(
        exc >= minExc && exc <= maxExc,
        `${cid}: TAPSE leading-edge excursion ${exc.toFixed(2)} cm (ED ${ed.leadR.toFixed(2)} -> ES ${es.leadR.toFixed(2)}) outside [${minExc}, ${maxExc}] cm`,
      );
    }
  });

  it('recovers continuous HOCM PLAX diastolic AML alongside systolic SAM while keeping Normal, MS, AR, and HFrEF PLAX mitral lines razor-sharp with zero blood smearing', () => {
    const renderer = new ProceduralSliceRenderer();
    const settings = { ...DEFAULT_ACQUISITION, depthCm: 16 };
    const spec = polarSpecFor(settings, 'high');
    const S = 800;
    const dr = 16 / S;
    const amp = new Float32Array(S);
    const st = new Uint8Array(S);
    const tr = new Float32Array(S);
    const ti = new Uint8Array(S);
    const grey = new Uint8ClampedArray(S);
    const seg = new Uint8Array(S);

    // 1. HOCM PLAX theta=0.10 recovers late-diastolic AML echo alongside systolic SAM
    const hocm = loadCaseById('hocm-sam');
    {
      const { heart, thorax, tables } = buildCaseModels(hocm, REST_PATIENT);
      const beam = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget('plax')!, heart, thorax)),
      );
      const physics = scenePhysicsFor(hocm, settings);

      const maxMitralBandAmp = (phase: number, rLo: number, rHi: number) => {
        const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
        renderer.renderMmodeLine({ heart, thorax, heartPose: hp, physics }, beam, spec, S, 0.10, 1, amp, st, tr, ti);
        let mx = 0;
        for (let i = 0; i < S; i++) {
          const r = (i + 0.5) * dr;
          if (r >= rLo && r <= rHi && (ti[i] === Tissue.Blood || ti[i] === Tissue.Valve)) {
            if (amp[i]! > mx) mx = amp[i]!;
          }
        }
        return mx;
      };

      const samAmp = maxMitralBandAmp(0.32, 5.2, 8.2);
      const diaLateAmp = maxMitralBandAmp(0.85, 6.2, 8.6);
      assert.ok(samAmp >= 0.015, `HOCM systolic SAM echo amp=${samAmp.toFixed(4)} must be strong`);
      assert.ok(
        diaLateAmp >= 0.008,
        `HOCM late-diastolic AML echo at theta=0.10 amp=${diaLateAmp.toFixed(4)} must recover via off-axis beamwidth`,
      );
    }

    // 2. Directly intersected PLAX mitral leaflets in Normal, MS, AR, and HFrEF must NEVER smear onto adjacent blood
    const checks: ReadonlyArray<readonly [string, number, readonly number[], number]> = [
      ['normal-excellent-window', 0.15, [0.25, 0.65], 0.22],
      ['mitral-stenosis-severe', 0.11, [0.25, 0.68], 0.24],
      ['aortic-regurgitation-severe', 0.20, [0.25, 0.68], 0.24],
      ['hfref-severe-mr', 0.11, [0.25, 0.72], 0.24],
    ];
    for (const [cid, theta, phases, maxBloodSmearedCm] of checks) {
      const c = loadCaseById(cid);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const beam = beamFrameFromPose(
        poseFromControl(thorax, canonicalControl(getViewTarget('plax')!, heart, thorax)),
      );
      const physics = scenePhysicsFor(c, settings);
      for (const ph of phases) {
        const hp = computeHeartPose(heart, cycleStateAt(tables, ph));
        renderer.renderMmodeLine({ heart, thorax, heartPose: hp, physics }, beam, spec, S, theta, 1, amp, st, tr, ti);
        const cst = createConsoleState(1);
        applyConsole(
          { spec: { ...spec, lines: 1, samples: S }, amplitude: amp, structure: st, transmission: tr, tissue: ti, segment: seg },
          settings,
          cst,
          grey,
          NO_ARTIFACTS,
        );
        // Count bright (>=135 grey) LvCavity blood samples far (>0.12 cm) from actual Valve/Myocardium transitions
        let smearedBloodSamples = 0;
        for (let i = 6; i < S - 6; i++) {
          const r = (i + 0.5) * dr;
          if (r < 5.5 || r > 12.0) continue;
          if (st[i] !== Structure.LvCavity || ti[i] !== Tissue.Blood) continue;
          if (grey[i]! < 135) continue;
          let nearSolid = false;
          for (let k = -6; k <= 6; k++) {
            if (ti[i + k] !== Tissue.Blood) {
              nearSolid = true;
              break;
            }
          }
          if (!nearSolid) smearedBloodSamples++;
        }
        const smearedCm = smearedBloodSamples * dr;
        assert.ok(
          smearedCm <= maxBloodSmearedCm,
          `${cid} ph=${ph} theta=${theta}: bright smeared LV blood ${smearedCm.toFixed(2)} cm exceeded ${maxBloodSmearedCm} cm`,
        );
      }
    }
  });

  it('adds physiological cardiac venous IVC pulsatility (zero at ED & Rodero, scaled by compliance) without perturbing respiratory ivcCollapse', () => {
    assert.equal(ivcCardiacPulse(0, 55), 0);
    assert.equal(ivcCardiacPulse(1, 55), 0);
    assert.equal(ivcCardiacPulse(0.25, 0), 0);

    const normPulse = ivcCardiacPulse(0.25, 55);
    const phPulse = ivcCardiacPulse(0.25, 10);
    assert.ok(normPulse >= 0.10 && normPulse <= 0.16, `Normal x-descent IVC pulse=${normPulse.toFixed(3)}`);
    assert.ok(phPulse > 0 && phPulse < normPulse * 0.35, `Plethoric PH IVC pulse=${phPulse.toFixed(3)} must stay stiff vs Normal ${normPulse.toFixed(3)}`);

    const norm = loadCaseById('normal-excellent-window');
    const { heart, tables } = buildCaseModels(norm, REST_PATIENT);
    const refHeart = atrialReferenceHeart(heart);

    const hpEd = computeHeartPose(heart, cycleStateAt(tables, 0.0));
    const hpSys = computeHeartPose(heart, cycleStateAt(tables, 0.25));
    const hpRefSys = computeHeartPose(refHeart, cycleStateAt(tables, 0.25));

    assert.equal(hpEd.ivcWallCollapse, 0, 'ED IVC wall collapse must stay 0 in expiration');
    assert.equal(hpSys.ivcCollapse, 0, 'Respiratory ivcCollapse must remain untouched for venous Doppler');
    assert.ok(hpSys.ivcWallCollapse >= 0.10, `Systolic IVC wall collapse=${hpSys.ivcWallCollapse.toFixed(3)} must pulse physiologically`);
    assert.equal(hpRefSys.ivcWallCollapse, 0, 'Reference/Rodero heart must keep zero analytic IVC cardiac pulse');
  });

  it('preserves open systolic blood separation in calcific severe AS PLAX VAo M-mode and smooth mitral waveform dynamics', () => {
    const renderer = new ProceduralSliceRenderer();
    const settings = { ...DEFAULT_ACQUISITION, depthCm: 16 };
    const spec = polarSpecFor(settings, 'high');
    const S = 800;
    const amp = new Float32Array(S);
    const st = new Uint8Array(S);
    const tr = new Float32Array(S);
    const ti = new Uint8Array(S);

    const asCase = loadCaseById('aortic-stenosis-severe');
    const { heart, thorax, tables } = buildCaseModels(asCase, REST_PATIENT);
    const beam = beamFrameFromPose(
      poseFromControl(thorax, canonicalControl(getViewTarget('plax')!, heart, thorax)),
    );
    const hpSys = computeHeartPose(heart, cycleStateAt(tables, 0.22));
    renderer.renderMmodeLine(
      { heart, thorax, heartPose: hpSys, physics: scenePhysicsFor(asCase, settings) },
      beam,
      spec,
      S,
      0.49,
      1,
      amp,
      st,
      tr,
      ti,
    );
    let avMin = S,
      avMax = 0,
      darkGap = 0;
    for (let i = 0; i < S; i++) {
      const r = ((i + 0.5) * 16) / S;
      if (r < 6.0 || r > 9.5) continue;
      if (st[i] === Structure.AorticValve) {
        avMin = Math.min(avMin, i);
        avMax = Math.max(avMax, i);
      }
    }
    for (let i = avMin; i <= avMax; i++) {
      if (ti[i] === Tissue.Blood && amp[i]! < 0.008) darkGap++;
    }
    assert.ok(
      darkGap * (16 / S) >= 0.45,
      `Severe AS open systolic lumen dark gap=${(darkGap * (16 / S)).toFixed(2)} cm must stay discernible (>=0.45 cm)`,
    );

    // Mitral waveform invariants: gentler MS E-F slope, asymmetric HFrEF B-bump, smooth periodic AR flutter
    const msDome = rheumaticDomingFactor(loadCaseById('mitral-stenosis-severe').anatomy.mitral.maxOpeningDeg);
    const msEarly = rheumaticOpeningCurve(0.578, msDome);
    const msPeak = rheumaticOpeningCurve(0.967, msDome);
    assert.ok(msPeak - msEarly >= 0.03 && msPeak - msEarly < 0.05, `MS gentle E-F slope Δ=${(msPeak - msEarly).toFixed(3)}`);

    const hfTables = buildCaseModels(loadCaseById('hfref-severe-mr'), REST_PATIENT).tables;
    const b78 = lvedpBBump(hfTables, 0.78);
    assert.ok(b78 >= 0.16 && b78 <= 0.22, `HFrEF asymmetric B-bump at u=0.78: ${b78.toFixed(3)}`);
    assert.ok(Math.abs(arLeafletFlutter(1, 0.8, 0, 0.857) - arLeafletFlutter(1, 0.8, 1, 0.857)) < 1e-12);
  });
});
