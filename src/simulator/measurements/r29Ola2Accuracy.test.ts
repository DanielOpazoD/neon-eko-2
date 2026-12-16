import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { evaluateCapture } from '@/app/measurementCapture';
import { loadCaseById } from '@/cases';
import { evaluateTechnique } from '@/education/technique';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyHeart, computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { autoMeasureTapse } from '@/simulator/core/strip/autoMeasureTapse';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { focusRightAtrium } from '@/simulator/windows/rightAtrialFocus';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { findDopplerTargetFromPolar } from './autoDopplerTarget';
import { extractLaContour, extractRaContour } from './autoLaVolume';
import { polygonAreaCm2, sectorCmToPixel } from './autoVolume';
import { polygonHasSelfIntersection } from './endocardialBoundary';
import { getMeasurementSpec } from './protocol';

describe('Ronda 29 Ola 2 clinical & visual accuracy regressions', () => {
  it('commits desktop 1200x850 PH & tamponade IVC exp + insp with edges=ok while flagging -45% short collapsed IVCs and 0.10 cm short LVOT calipers', () => {
    for (const caseId of ['pulmonary-hypertension-rv', 'pericardial-effusion-tamponade'] as const) {
      const c = loadCaseById(caseId);
      for (const respiration of ['expiration', 'inspiration'] as const) {
        const patient = { ...REST_PATIENT, position: 'subcostal-supine' as const, respiration };
        const { heart, thorax } = buildCaseModels(c, patient);
        const ctrl = canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax);
        const inp = {
          ...baseInput(),
          probe: ctrl,
          patient,
          modality: '2d' as const,
          quality: 'high' as const,
          rendererBackend: 'procedural' as const,
          display: { width: 1200, height: 850 },
        };
        const core = new SimulatorCore(c, inp);
        try {
          for (let i = 0; i < 6; i++) core.step(0.032);
          const resp = core.request({ kind: 'autoIvc' });
          assert.ok(
            resp?.kind === 'autoIvc' && resp.result.ok,
            `${caseId} (${respiration}) desktop autoIvc should succeed`,
          );
          const r = resp.result;
          const spec = getMeasurementSpec(r.measurementId)!;

          // Auto IVC path (`autoIvc.ts` length-scaled physical-cm probe) must report edges === 'ok'
          const autoTech = evaluateTechnique(spec, {
            modality: r.acquisition.modality,
            viewId: r.viewId,
            viewScore: r.viewScore,
            phase: r.phase,
            phaseMarks: r.acquisition.phaseMarks,
            gate: null,
            segmentStructures: r.segmentStructures,
            segmentEndsOutside: r.segmentEndsOutside,
            userAssisted: true,
          });
          assert.equal(
            autoTech.findings.find((f) => f.code === 'edges')?.level,
            'ok',
            `${caseId} (${respiration}) autoIvc desktop 1200x850 false edges warning: ${JSON.stringify(autoTech.findings)}`,
          );

          // Manual capture path (`measurementCapture.ts`) on exact endpoints must also report edges === 'ok'
          core.setInput({ ...inp, frozen: true, cineOffset: r.offset, needStructure: true });
          const hud = core.step(0)!;
          const manualExact = evaluateCapture(spec, hud, '2d', r.acquisition.phaseMarks, {
            segment: [r.aPx, r.bPx],
          })!;
          assert.equal(
            manualExact.findings.find((f) => f.code === 'edges')?.level,
            'ok',
            `${caseId} (${respiration}) manual IVC exact caliper false edges warning: ${JSON.stringify(manualExact.findings)}`,
          );

          // Pulling both endpoints 0.40 cm inside the IVC lumen must still emit edges === 'warn'
          const dx = r.bPx.x - r.aPx.x;
          const dy = r.bPx.y - r.aPx.y;
          const len = Math.hypot(dx, dy);
          const frac = (0.4 * r.sector.pxPerCm) / len;
          assert.ok(
            frac < 0.42,
            `expected ${caseId} IVC wide enough for 0.40 cm inset test (len=${r.valueCm})`,
          );
          const manualShort = evaluateCapture(spec, hud, '2d', r.acquisition.phaseMarks, {
            segment: [
              { x: r.aPx.x + dx * frac, y: r.aPx.y + dy * frac },
              { x: r.bPx.x - dx * frac, y: r.bPx.y - dy * frac },
            ],
          })!;
          assert.equal(
            manualShort.findings.find((f) => f.code === 'edges')?.level,
            'warn',
            `${caseId} (${respiration}) short manual IVC caliper (0.40 cm inside lumen) must warn on edges`,
          );
        } finally {
          core.dispose();
        }
      }
    }

    // Collapsed inspiratory IVCs (`normal`, `inferior-rwma`): a -45% short manual caliper MUST still trigger [warn:edges]
    for (const caseId of ['normal-excellent-window', 'inferior-rwma'] as const) {
      const c = loadCaseById(caseId);
      const patient = { ...REST_PATIENT, position: 'subcostal-supine' as const, respiration: 'inspiration' as const };
      const { heart, thorax } = buildCaseModels(c, patient);
      const ctrl = canonicalControl(getViewTarget('subcostal-ivc'), heart, thorax);
      const inp = {
        ...baseInput(),
        probe: ctrl,
        patient,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 1200, height: 850 },
      };
      const core = new SimulatorCore(c, inp);
      try {
        for (let i = 0; i < 6; i++) core.step(0.032);
        const resp = core.request({ kind: 'autoIvc' });
        assert.ok(resp?.kind === 'autoIvc' && resp.result.ok, `${caseId} insp autoIvc should succeed`);
        const r = resp.result;
        assert.ok(r.valueCm < 0.85, `${caseId} expected collapsed inspiratory IVC, got ${r.valueCm}`);
        core.setInput({ ...inp, frozen: true, cineOffset: r.offset, needStructure: true });
        const hud = core.step(0)!;
        const dx = r.bPx.x - r.aPx.x;
        const dy = r.bPx.y - r.aPx.y;
        const short45 = evaluateCapture(
          getMeasurementSpec(r.measurementId)!,
          hud,
          '2d',
          r.acquisition.phaseMarks,
          {
            segment: [
              { x: r.aPx.x + 0.225 * dx, y: r.aPx.y + 0.225 * dy },
              { x: r.bPx.x - 0.225 * dx, y: r.bPx.y - 0.225 * dy },
            ],
          },
        )!;
        assert.equal(
          short45.findings.find((f) => f.code === 'edges')?.level,
          'warn',
          `${caseId} -45% short caliper on collapsed inspiratory IVC must warn on edges`,
        );
      } finally {
        core.dispose();
      }
    }

    // Tightened non-IVC beyond (0.08 cm): a 0.10 cm short lvot-diameter caliper still warns on desktop 1200x850
    {
      const c = loadCaseById('normal-excellent-window');
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const ctrl = canonicalControl(getViewTarget('plax'), heart, thorax);
      const inp = {
        ...baseInput(),
        probe: ctrl,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 1200, height: 850 },
      };
      const core = new SimulatorCore(c, inp);
      try {
        for (let i = 0; i < 42; i++) core.step(0.032);
        const plax = core.request({ kind: 'autoPlax' });
        assert.ok(plax?.kind === 'autoPlax' && plax.result.ok);
        const cal = plax.result.calipers.find((x) => x.measurementId === 'lvot-diameter')!;
        core.setInput({ ...inp, frozen: true, cineOffset: cal.offset, needStructure: true });
        const hud = core.step(0)!;
        const dx = cal.bPx.x - cal.aPx.x;
        const dy = cal.bPx.y - cal.aPx.y;
        const frac = (0.1 * cal.sector.pxPerCm) / Math.hypot(dx, dy);
        const shortLvot = evaluateCapture(
          getMeasurementSpec('lvot-diameter')!,
          hud,
          '2d',
          cal.acquisition.phaseMarks,
          {
            segment: [
              { x: cal.aPx.x + frac * dx, y: cal.aPx.y + frac * dy },
              { x: cal.bPx.x - frac * dx, y: cal.bPx.y - frac * dy },
            ],
          },
        )!;
        assert.equal(
          shortLvot.findings.find((f) => f.code === 'edges')?.level,
          'warn',
          '0.10 cm short lvot-diameter caliper on desktop 1200x850 must warn on edges',
        );
      } finally {
        core.dispose();
      }
    }
  });

  it('produces smooth RA (normal, PH) and LA (mitral-stenosis-severe) contours with <= 48 vertices, smooth RA septal arm, and no LA basal overhang', () => {
    const rdr = new ProceduralSliceRenderer();

    // 1. RA contours on high quality (normal + PH, RA-focused)
    for (const caseId of ['normal-excellent-window', 'pulmonary-hypertension-rv'] as const) {
      const c = loadCaseById(caseId);
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const raPhase = (tables.timings.tricuspidOpenS - 0.004) / tables.rrS;
      const raPose = computeHeartPose(heart, cycleStateAt(tables, raPhase));
      const settings = {
        ...DEFAULT_ACQUISITION,
        depthCm: caseId === 'normal-excellent-window' ? 16 : 18,
      };
      const base = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
      const ctrl = focusRightAtrium(
        base,
        heart,
        thorax,
        heart,
        () => (x, y, z, q) => classifyHeart(heart, raPose, x, y, z, q),
        'apical',
      );
      const spec = polarSpecFor(settings, 'high');
      const frame = allocPolarFrame(spec);
      rdr.render(
        { heart, thorax, heartPose: raPose, physics: scenePhysicsFor(c, settings) },
        beamFrameFromPose(poseFromControl(thorax, ctrl)),
        spec,
        raPhase,
        frame,
      );
      const ra = extractRaContour(frame.structure, spec);
      assert.ok(ra, `${caseId}: expected RA contour`);
      assert.ok(
        ra.contourCm.length >= 10 && ra.contourCm.length <= 48,
        `${caseId} RA expected smooth vertex count in [10, 48], got ${ra.contourCm.length}`,
      );

      // Exact polygon area parity between cm contour and display pixel contour
      const sector = computeSectorMapping(spec, 1200, 850, false, 1);
      const contourPx = ra.contourCm.map((p) => sectorCmToPixel(sector, p));
      assert.ok(
        Math.abs(polygonAreaCm2(contourPx, sector.pxPerCm) - ra.areaCm2) < 1e-6,
        `${caseId} RA area parity violated`,
      );

      // Smooth RA septal arm: no jagged muscular-IAS inward notch (> 0.15 cm)
      const h1 = ra.contourCm[0]!;
      const h2 = ra.contourCm[ra.contourCm.length - 1]!;
      const span = Math.hypot(h2.x - h1.x, h2.y - h1.y);
      const bx = 0.5 * (h1.x + h2.x);
      const by = 0.5 * (h1.y + h2.y);
      const tx = (h2.x - h1.x) / span;
      const ty = (h2.y - h1.y) / span;
      const nx = -ty;
      const ny = tx;
      const uvs = ra.contourCm.map((p) => ({
        u: (p.x - bx) * nx + (p.y - by) * ny,
        v: (p.x - bx) * tx + (p.y - by) * ty,
      }));
      let roofIdx = 0;
      for (let i = 1; i < uvs.length; i++) {
        if (uvs[i]!.u > uvs[roofIdx]!.u) roofIdx = i;
      }
      const arm = uvs.slice(roofIdx);
      let maxInwardDip = 0;
      for (let i = 1; i < arm.length - 1; i++) {
        for (let a = 0; a < i; a++) {
          for (let b = i + 1; b < arm.length; b++) {
            const ua = arm[a]!.u;
            const ub = arm[b]!.u;
            const ui = arm[i]!.u;
            if (
              ua > ui &&
              ui > ub &&
              ua - ub >= 0.25 &&
              Math.abs(arm[a]!.v - arm[b]!.v) / (ua - ub) <= 1.5
            ) {
              const vh = arm[b]!.v + ((ui - ub) / (ua - ub)) * (arm[a]!.v - arm[b]!.v);
              maxInwardDip = Math.max(maxInwardDip, vh - arm[i]!.v);
            }
          }
        }
      }
      assert.ok(
        maxInwardDip < 0.15,
        `${caseId} RA septal arm still has inward IAS dip ${maxInwardDip.toFixed(3)} cm`,
      );
    }

    // 2. RA wall-hinge fallback when TricuspidAnnulus is absent OR single-sided (2+ clustered cells on one hinge)
    for (const singleSidedFragment of [false, true]) {
      const spec = { lines: 150, samples: 300, sectorRad: 1.4, depthCm: 16 };
      const labels = new Uint8Array(spec.lines * spec.samples);
      for (let l = 0; l < spec.lines; l++) {
        for (let j = 0; j < spec.samples; j++) {
          const r = ((j + 0.5) * spec.depthCm) / spec.samples;
          const a = ((l + 0.5) / spec.lines - 0.5) * spec.sectorRad;
          const x = r * Math.sin(a);
          const y = r * Math.cos(a);
          const k = l * spec.samples + j;
          if (y < 9 && Math.abs(x) < 2.0 && y > 5) labels[k] = Structure.RvCavity;
          if (y >= 9 && ((y - 9) / 3.4) ** 2 + (x / 2.0) ** 2 < 1) labels[k] = Structure.RaCavity;
          if (y >= 8.9 && y <= 12.6 && x <= -2.0 && x >= -2.35) labels[k] = Structure.RaWall;
          if (y >= 8.9 && y <= 12.6 && x >= 2.0 && x <= 2.35)
            labels[k] = Structure.InteratrialSeptum;
          // Deeply sagging central tricuspid leaflet
          if (Math.abs(x) < 1.95 && Math.abs(y - (9.0 + 0.7 * (1 - (x / 1.95) ** 2))) < 0.08)
            labels[k] = Structure.TricuspidValve;
          if (singleSidedFragment && Math.abs(x + 2.0) < 0.14 && Math.abs(y - 9.0) < 0.1)
            labels[k] = Structure.TricuspidAnnulus;
        }
      }
      const ra = extractRaContour(labels, spec);
      assert.ok(ra, `RA contour should succeed (singleSidedFragment=${singleSidedFragment})`);
      assert.equal(polygonHasSelfIntersection(ra.contourCm), false);
      const h1 = ra.contourCm[0]!;
      const h2 = ra.contourCm[ra.contourCm.length - 1]!;
      assert.ok(
        Math.abs(h2.x - h1.x) > 3.7 && Math.max(h1.y, h2.y) < 9.3,
        `Wall-anchored RA hinges must sit at walls (y~9), got h1=${JSON.stringify(h1)} h2=${JSON.stringify(h2)}`,
      );
    }

    // 2b. hfref-severe-mr subcostal-4c (high) RA contour has 0 self-intersections
    {
      const c = loadCaseById('hfref-severe-mr');
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const raPhase = (tables.timings.tricuspidOpenS - 0.004) / tables.rrS;
      const raPose = computeHeartPose(heart, cycleStateAt(tables, raPhase));
      const settings = { ...DEFAULT_ACQUISITION, depthCm: 18 };
      const spec = polarSpecFor(settings, 'high');
      const frame = allocPolarFrame(spec);
      const ctrl = canonicalControl(getViewTarget('subcostal-4c'), heart, thorax);
      rdr.render(
        { heart, thorax, heartPose: raPose, physics: scenePhysicsFor(c, settings) },
        beamFrameFromPose(poseFromControl(thorax, ctrl)),
        spec,
        raPhase,
        frame,
      );
      const ra = extractRaContour(frame.structure, spec);
      assert.ok(ra, 'hfref subcostal-4c RA contour should succeed');
      assert.equal(
        polygonHasSelfIntersection(ra.contourCm),
        false,
        `hfref subcostal-4c RA contour must have 0 self-intersections`,
      );
    }

    // 2c. 180°-rotated (horizontally mirrored, IAS on -x) PH RA bridges the anatomical septal arm symmetrically
    {
      const c = loadCaseById('pulmonary-hypertension-rv');
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const raPhase = (tables.timings.tricuspidOpenS - 0.004) / tables.rrS;
      const raPose = computeHeartPose(heart, cycleStateAt(tables, raPhase));
      const settings = { ...DEFAULT_ACQUISITION, depthCm: 18 };
      const base = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
      const ctrl = focusRightAtrium(
        base,
        heart,
        thorax,
        heart,
        () => (x, y, z, q) => classifyHeart(heart, raPose, x, y, z, q),
        'apical',
      );
      const spec = polarSpecFor(settings, 'high');
      const frame = allocPolarFrame(spec);
      rdr.render(
        { heart, thorax, heartPose: raPose, physics: scenePhysicsFor(c, settings) },
        beamFrameFromPose(poseFromControl(thorax, ctrl)),
        spec,
        raPhase,
        frame,
      );
      const mirrored = new Uint8Array(frame.structure.length);
      for (let li = 0; li < spec.lines; li++) {
        const mLi = spec.lines - 1 - li;
        for (let si = 0; si < spec.samples; si++) {
          mirrored[mLi * spec.samples + si] = frame.structure[li * spec.samples + si]!;
        }
      }
      const raNorm = extractRaContour(frame.structure, spec);
      const raMir = extractRaContour(mirrored, spec);
      assert.ok(raNorm && raMir, 'Both normal and 180°-rotated PH RA contours should succeed');
      assert.equal(polygonHasSelfIntersection(raNorm.contourCm), false);
      assert.equal(polygonHasSelfIntersection(raMir.contourCm), false);
      assert.ok(
        Math.abs(raNorm.areaCm2 - raMir.areaCm2) < 1e-3,
        `180°-rotated RA must bridge the anatomical septal arm identically: normal=${raNorm.areaCm2.toFixed(3)} vs mirrored=${raMir.areaCm2.toFixed(3)}`,
      );
    }

    // 3. LA contour on mitral-stenosis-severe A4C (high quality): smooth, <= 48 vertices, no horizontal basal overhang
    {
      const c = loadCaseById('mitral-stenosis-severe');
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const laPhase = (tables.timings.mitralOpenS - 0.004) / tables.rrS;
      const laPose = computeHeartPose(heart, cycleStateAt(tables, laPhase));
      const settings = { ...DEFAULT_ACQUISITION, depthCm: 18 };
      const ctrl = canonicalControl(getViewTarget('a4c'), heart, thorax);
      const spec = polarSpecFor(settings, 'high');
      const frame = allocPolarFrame(spec);
      rdr.render(
        { heart, thorax, heartPose: laPose, physics: scenePhysicsFor(c, settings) },
        beamFrameFromPose(poseFromControl(thorax, ctrl)),
        spec,
        laPhase,
        frame,
      );
      const la = extractLaContour(frame.structure, spec);
      assert.ok(la, 'mitral-stenosis-severe LA contour should succeed');
      assert.ok(
        la.contourCm.length >= 10 && la.contourCm.length <= 48,
        `MS LA expected smooth vertex count in [10, 48], got ${la.contourCm.length}`,
      );
      const sector = computeSectorMapping(spec, 1200, 850, false, 1);
      const contourPx = la.contourCm.map((p) => sectorCmToPixel(sector, p));
      assert.ok(
        Math.abs(polygonAreaCm2(contourPx, sector.pxPerCm) - la.areaCm2) < 1e-6,
        'MS LA area parity violated',
      );
      const h1 = la.contourCm[0]!;
      const h2 = la.contourCm[la.contourCm.length - 1]!;
      const span = Math.hypot(h2.x - h1.x, h2.y - h1.y);
      const bx = 0.5 * (h1.x + h2.x);
      const by = 0.5 * (h1.y + h2.y);
      const tx = (h2.x - h1.x) / span;
      const ty = (h2.y - h1.y) / span;
      const nx = -ty;
      const ny = tx;
      for (let i = 1; i < la.contourCm.length - 1; i++) {
        const p = la.contourCm[i]!;
        const u = (p.x - bx) * nx + (p.y - by) * ny;
        const v = (p.x - bx) * tx + (p.y - by) * ty;
        assert.ok(
          u >= 0.04,
          `MS LA interior vertex ${i} overhangs basal plane with u=${u.toFixed(3)} cm < 0.04 cm`,
        );
        if (u < 0.5) {
          assert.ok(
            Math.abs(v) <= 0.5 * span + 1.15 * u + 0.05,
            `MS LA interior vertex ${i} shoots horizontally past hinge: u=${u.toFixed(2)}, |v|=${Math.abs(v).toFixed(2)}`,
          );
        }
      }
    }
  });

  it('tracks TAPSE accurately across normal, PH, HFrEF, and tamponade (with stale 9 cm hint and smooth Beat-1 cold fill)', () => {
    // 1. Beat-1 deterministic cold fill on tamponade (>= 4 traced bins on very first M-mode tick)
    {
      const c = loadCaseById('pericardial-effusion-tamponade');
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const ctrl = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
      const inp = {
        ...baseInput(),
        probe: ctrl,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 640, height: 480 },
      };
      const core = new SimulatorCore(c, inp);
      try {
        core.step(0.032);
        const dop = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
        assert.ok(dop?.kind === 'autoDopplerTarget' && dop.result.ok);
        core.setInput({
          ...inp,
          modality: 'm-mode',
          cursorThetaRad: dop.result.thetaRad,
          gateDepthCm: dop.result.rCm,
        });
        core.step(0.032);
        const tick1 = core.mmodeStrip;
        assert.ok(
          tick1 && tick1.traced >= 4,
          `Beat-1 M-mode tick 1 must trace >= 4 bins deterministically (not 1), got ${tick1?.traced}`,
        );
      } finally {
        core.dispose();
      }
    }

    // 2. Endocardial PH TAPSE targeting shifts medial off outer epicardial wall while staying lateral of rvCx + 0.2
    {
      const c = loadCaseById('pulmonary-hypertension-rv');
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const ctrl = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
      const settings = { ...DEFAULT_ACQUISITION, depthCm: 18 };
      const spec = polarSpecFor(settings, 'high');
      const frame = allocPolarFrame(spec);
      new ProceduralSliceRenderer().render(
        {
          heart,
          thorax,
          heartPose: computeHeartPose(heart, cycleStateAt(tables, 0)),
          physics: scenePhysicsFor(c, settings),
        },
        beamFrameFromPose(poseFromControl(thorax, ctrl)),
        spec,
        0,
        frame,
      );
      const res = findDopplerTargetFromPolar(frame.structure, spec, 'tapse');
      assert.ok(res.ok, 'PH high-quality TAPSE target should succeed');
      const deg = (res.thetaRad * 180) / Math.PI;
      assert.ok(
        deg > -19.5 && deg < -16.0,
        `PH TAPSE cursor expected medial of outer wall (-19.5°..-16.0°), got ${deg.toFixed(2)}°`,
      );
    }

    // 3. Clinical TAPSE accuracy + >= 1.7 cm tamponade parity even with stale manual gateDepthCm = 9.0 cm
    for (const caseId of [
      'normal-excellent-window',
      'pulmonary-hypertension-rv',
      'hfref-severe-mr',
      'pericardial-effusion-tamponade',
    ] as const) {
      const c = loadCaseById(caseId);
      const truth = computeGroundTruth(c).rightHeart.tapseCm;
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const ctrl = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
      const inp = {
        ...baseInput(),
        probe: ctrl,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 640, height: 480 },
      };
      const core = new SimulatorCore(c, inp);
      try {
        for (let i = 0; i < 20; i++) core.step(0.032);
        const dop = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
        assert.ok(dop?.kind === 'autoDopplerTarget' && dop.result.ok, `${caseId}: tapse aim failed`);
        // Pass stale manual gateDepthCm = 9.0 cm to prove tapseCine ED depth overrides stale hint
        core.setInput({
          ...inp,
          modality: 'm-mode',
          cursorThetaRad: dop.result.thetaRad,
          gateDepthCm: 9.0,
        });
        for (let i = 0; i < 70; i++) core.step(0.032);
        const m = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
        assert.ok(
          m?.kind === 'autoMeasureStrip' && m.result.ok && m.result.target === 'tapse',
          `${caseId}: TAPSE with stale 9 cm hint failed: ${JSON.stringify(m)}`,
        );
        const measured = m.result.tapseCm;
        const errPct = (Math.abs(measured - truth) / truth) * 100;
        assert.ok(
          errPct <= 16,
          `${caseId} TAPSE: measured ${measured.toFixed(2)} cm vs truth ${truth.toFixed(2)} cm (${errPct.toFixed(1)}%)`,
        );
        if (caseId === 'pulmonary-hypertension-rv') {
          assert.ok(measured < 1.6, `PH TAPSE must be < 1.6 cm, got ${measured.toFixed(2)}`);
        } else if (caseId === 'normal-excellent-window' || caseId === 'pericardial-effusion-tamponade') {
          assert.ok(
            measured >= 1.7,
            `${caseId} TAPSE must meet >= 1.7 cm clinical parity, got ${measured.toFixed(2)}`,
          );
        }
      } finally {
        core.dispose();
      }
    }

    // 4. Out-of-bounds finite annulus (e.g. () => 999 or () => 1.0) must fall back cleanly to annularBandSeeds
    {
      const cols = 220;
      const samples = 500;
      const depth = 16;
      const ed = 12;
      const excursion = 1.65;
      const phases = Float32Array.from({ length: cols }, (_, i) => i / cols);
      const times = Float64Array.from(phases, (p) => 1 + p);
      const marks = {
        ejectionStart: 0.08,
        ejectionEnd: 0.42,
        endSystole: 0.49,
        mitralOpen: 0.54,
        eEnd: 0.78,
        aStart: 0.83,
        aEnd: 0.99,
        hasAWave: true,
      };
      const bump = (p: number, centre: number, width: number) =>
        Math.exp(-((p - centre) ** 2) / (2 * width ** 2));
      const ridge = (p: number) =>
        ed -
        excursion *
          (p < 0.05
            ? 0
            : p < 0.32
              ? 0.5 - 0.5 * Math.cos((Math.PI * (p - 0.05)) / 0.27)
              : p <= 0.45
                ? 1
                : Math.max(0, 1 - (p - 0.45) / 0.25));
      const grey = new Uint8ClampedArray(samples * cols);
      for (let c = 0; c < cols; c++) {
        for (let s = 0; s < samples; s++) {
          const z = ((s + 0.5) * depth) / samples;
          grey[s * cols + c] =
            25 + 160 * bump(z, ridge(phases[c]!) + 0.09, 0.09) + 170 * bump(z, 12.6, 0.1);
        }
      }
      for (const badDepth of [999, 1.0]) {
        const r = autoMeasureTapse(
          grey,
          samples,
          cols,
          2 * cols,
          cols,
          depth,
          ed,
          phases,
          times,
          marks,
          'm-mode',
          () => badDepth,
        );
        assert.ok(
          r.ok && r.target === 'tapse' && Math.abs(r.tapseCm - excursion) < 0.12,
          `Out-of-bounds annulus (${badDepth}) must fall back to annularBandSeeds, got ${JSON.stringify(r)}`,
        );
      }
    }
  });
});
