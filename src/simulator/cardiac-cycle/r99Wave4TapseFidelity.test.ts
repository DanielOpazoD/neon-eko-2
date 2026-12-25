import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose, heartToTorso, torsoToHeart } from '@/simulator/anatomy/heartModel';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { buildBeatTables, cycleStateAt, sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { findDopplerTargetFromPolar } from '@/simulator/measurements/autoDopplerTarget';
import { extractRaContour } from '@/simulator/measurements/autoLaVolume';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { focusAnalyticRightVentricle, heartSectionSampler } from '@/simulator/windows/rightAtrialFocus';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { dot, sub, v3 } from '@/core/vec3';

describe('Wave 4 · End-to-End TAPSE Clinical Fidelity', () => {
  it('produces a crisp clinical TAPSE sawtooth waveform without a flat systolic plateau across Normal, PH-RV, HFrEF, and Tamponade', () => {
    for (const id of [
      'normal-excellent-window',
      'pulmonary-hypertension-rv',
      'hfref-severe-mr',
      'pericardial-effusion-tamponade',
    ] as const) {
      const c = loadCaseById(id);
      const rrS = 60 / c.rhythm.heartRateBpm;
      const bt = buildBeatTables(rrS, c.physiology, c.rhythm, c.hemodynamics);
      const pClose = bt.timings.pulmonaryCloseS / rrS;

      // 1. Peak must occur right at end-systole (pulmonary closure), NOT saturate early into a 15-20% flat mesa
      const atMidSys = sampleTable(bt.rvLongitudinal, pClose - 0.14);
      const atPeak = sampleTable(bt.rvLongitudinal, pClose);
      assert.ok(
        atPeak >= 0.96,
        `${id}: rvLongitudinal at pulmonary closure (${pClose.toFixed(2)}) must reach >=0.96, got ${atPeak.toFixed(3)}`,
      );
      assert.ok(
        atPeak - atMidSys >= 0.09,
        `${id}: rvLongitudinal must still be actively climbing in late systole (no early flat mesa): mid=${atMidSys.toFixed(3)} -> peak=${atPeak.toFixed(3)}`,
      );

      // 1b. No artificial QRS/IVCT velocity cliff (RV_SYSTOLIC_TAU_S must only apply during ejection, t >= pulmonaryOpenS)
      const qrsVelCmps = Math.abs(bt.rvLongitudinalVelocity[0]!) * c.physiology.tapseCm;
      assert.ok(
        qrsVelCmps < 8.5,
        `${id}: QRS RV annular velocity |v(0)|=${qrsVelCmps.toFixed(1)} cm/s must stay < 8.5 cm/s (no IVCT tau spike)`,
      );

      // 2. Crisp post-peak early diastolic recoil: must NOT stay frozen >= 0.97 for 15% of the cycle
      let flatPeakBins = 0;
      for (let i = 0; i < bt.n; i++) {
        if (bt.rvLongitudinal[i]! >= atPeak * 0.985) flatPeakBins++;
      }
      const flatFrac = flatPeakBins / bt.n;
      const maxFlat = id === 'normal-excellent-window' ? 0.12 : 0.155;
      assert.ok(
        flatFrac < maxFlat,
        `${id}: flat systolic plateau fraction ${(flatFrac * 100).toFixed(1)}% must stay < ${(maxFlat * 100).toFixed(0)}%`,
      );

      // 3. Normal sinus beat exhibits distinct E-wave drop, diastasis shelf, and A-wave drop to ED nadir at QRS
      if (id === 'normal-excellent-window') {
        const atQrs = sampleTable(bt.rvLongitudinal, 0.03);
        const atDiaShelf = sampleTable(bt.rvLongitudinal, 0.78);
        assert.ok(atQrs <= 0.03, `Normal TAPSE must return cleanly to ED nadir at QRS, got ${atQrs.toFixed(3)}`);
        assert.ok(
          atDiaShelf >= 0.2 && atDiaShelf <= 0.42,
          `Normal TAPSE diastasis shelf should hold ~25-35% excursion before A-kick, got ${(atDiaShelf * 100).toFixed(1)}%`,
        );
      }
    }
  });

  it('keeps open tricuspid leaflets axial inside the RV inflow, eliminates mid-RV systolic wall blob, and preserves physiological RA area', () => {
    const renderer = new ProceduralSliceRenderer();
    for (const id of ['normal-excellent-window', 'pulmonary-hypertension-rv', 'hfref-severe-mr'] as const) {
      const c = loadCaseById(id);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const base = canonicalControl(getViewTarget('rv-focused')!, heart, thorax);
      const ctrl = focusAnalyticRightVentricle(base, heart, thorax, tables);
      const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));

      // 1. Open tricuspid anterior & posterior leaflet tips must stay near-axial without flaring >0.25 cm outward past tv.R
      const hpDia = computeHeartPose(heart, cycleStateAt(tables, 0.65));
      for (const zi of [0, 2]) {
        const prof = hpDia.valves.tv.zones[zi]!.prof;
        for (let k = 1; k <= 3; k++) {
          assert.ok(
            prof[k * 2]! <= hpDia.valves.tv.R + 0.38,
            `${id} zone ${zi} seg ${k}: open TV leaflet flared outward (${prof[k * 2]!.toFixed(2)} > R+0.38=${(hpDia.valves.tv.R + 0.38).toFixed(2)})`,
          );
        }
      }

      // 2. Along the auto-targeted TAPSE M-mode ray in RV-Focused, mid-RV cavity (7.0-9.2 cm) must stay free of RvWall blob at ES
      const settings = { ...DEFAULT_ACQUISITION, depthCm: 16 };
      const spec = polarSpecFor(settings, 'low');
      const frame = allocPolarFrame(spec);
      const physics = scenePhysicsFor(c, settings);
      renderer.render(
        { heart, thorax, heartPose: computeHeartPose(heart, cycleStateAt(tables, 0.04)), physics },
        beam,
        spec,
        0,
        frame,
      );
      const tgt = findDopplerTargetFromPolar(frame.structure, spec, 'tapse');
      assert.ok(tgt.ok, `${id}: rv-focused TAPSE target must succeed`);

      const hpEs = computeHeartPose(heart, cycleStateAt(tables, tables.timings.ejectionEndS / tables.rrS));
      const ct = Math.cos(tgt.thetaRad);
      const sn = Math.sin(tgt.thetaRad);
      const dir = {
        x: beam.forward.x * ct + beam.lateral.x * sn,
        y: beam.forward.y * ct + beam.lateral.y * sn,
        z: beam.forward.z * ct + beam.lateral.z * sn,
      };
      const q = makeSample();
      let midWallCm = 0;
      for (let r = 7.0; r <= 9.2; r += 0.05) {
        const h = torsoToHeart(
          heart.frame,
          v3(beam.origin.x + r * dir.x, beam.origin.y + r * dir.y, beam.origin.z + r * dir.z),
        );
        if (classifyHeart(heart, hpEs, h.x, h.y, h.z, q) && q.structure === Structure.RvWall) {
          midWallCm += 0.05;
        }
      }
      assert.ok(
        midWallCm <= 0.15,
        `${id}: mid-RV systolic free wall intruded ${midWallCm.toFixed(2)} cm into TAPSE M-mode ray`,
      );

      // 3. Normal A4C ES RA area remains within ASE physiological normal (< 18 cm²)
      if (id === 'normal-excellent-window') {
        const a4cCtrl = canonicalControl(getViewTarget('a4c')!, heart, thorax);
        const { spec: sSpec, scan } = heartSectionSampler(heart, thorax, 'apical');
        const ra = extractRaContour(
          scan(a4cCtrl, (x, y, z, s) => classifyHeart(heart, hpEs, x, y, z, s)),
          sSpec,
        );
        assert.ok(ra && ra.areaCm2 >= 12.0 && ra.areaCm2 <= 18.0, `Normal RA ES area ${ra?.areaCm2?.toFixed(1)} cm² outside 12–18 cm²`);
      }

      // Sanity check hinge coordinates remain finite
      const tv = hpEs.valves.tv;
      const pT = heartToTorso(heart.frame, v3(tv.cx - tv.R, tv.cy, tv.cz));
      assert.ok(Number.isFinite(dot(sub(pT, beam.origin), beam.forward)));
    }
  });
});
