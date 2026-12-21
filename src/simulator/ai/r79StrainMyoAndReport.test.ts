import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { v3 } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { selectCt4dAssetId } from '@/simulator/anatomy/ct4dManifest';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { loadCt4dVolume, type AssetFetcher } from '@/simulator/anatomy/roderoAsset';
import { Structure } from '@/simulator/anatomy/tissue';
import { volumeHeart, type VolumeHeart } from '@/simulator/anatomy/volumeHeart';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { computeSectorMapping, pixelToPolar, scanConvert } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { controlThroughCrux, getViewTarget } from '@/simulator/windows/viewTargets';
import { AiBullseyeSvg } from '@/ui/AiBullseyeSvg';
import { ReportScreen } from '@/ui/ReportScreen';
import { glsStatusColor } from '@/ui/display/aiStrainOverlay';
import {
  classifyGlsStrain,
  filterAiReportByManualMeasurements,
  formatAiReportLines,
  formatStrainPctEs,
  GLS_ASE_REFERENCE_LINE,
  summarizeAiStrain,
  type AiStrainSnapshot,
} from './aiReportTypes';
import { extractLvWallKnotsFromMask, FLOW_INPUT_SIZE } from './echoStrainFlow';
import { AI_INPUT_SIZE, sectorCropBox, segmentGrayscale128 } from './mobileEchoUnet';

const fsFetch: AssetFetcher = async (path) => {
  const bytes = await readFile(new URL(`../../../public/${path}`, import.meta.url));
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
};

const MYO_STRUCTURES = new Set<number>([
  Structure.LvWallSeptal,
  Structure.LvWallLateral,
  Structure.LvWallAnterior,
  Structure.LvWallInferior,
  Structure.LvApex,
]);

const VALVE_OR_LVOT_STRUCTURES = new Set<number>([
  Structure.MitralAnterior,
  Structure.MitralPosterior,
  Structure.MitralAnnulus,
  Structure.AorticValve,
  Structure.AorticRoot,
  Structure.AortomitralCurtain,
  Structure.Lvot,
  Structure.TricuspidValve,
  Structure.TricuspidAnnulus,
  Structure.Chordae,
]);

function renderApicalMaskAndStructure(
  renderer: ProceduralSliceRenderer,
  caseId: string,
  viewId: 'a4c' | 'a2c' | 'a3c' | 'a5c',
  vh: VolumeHeart | null,
) {
  const c = loadCaseById(caseId);
  const models = buildCaseModels(c, REST_PATIENT);
  const ed = computeHeartPose(models.heart, cycleStateAt(models.tables, 0));
  const ctrl = controlThroughCrux(
    getViewTarget(viewId)!,
    models.heart,
    models.thorax,
    vh ? v3(...vh.crux()) : null,
    vh ?? undefined,
  );
  const settings = {
    ...DEFAULT_ACQUISITION,
    depthCm: 18,
    sectorDeg: 80,
    persistence: 0,
    neuralRefiner: 1,
    neuralStyle: 'vivid' as const,
  };
  const spec = polarSpecFor(settings, 'high');
  const frame = allocPolarFrame(spec);
  const hc = vh ? vh.classifier({ apparatus: ed, motion: { pose: ed, endDiastole: ed } }) : undefined;
  renderer.render(
    {
      heart: models.heart,
      thorax: models.thorax,
      heartPose: ed,
      physics: scenePhysicsFor(c, settings),
      heartClassifier: hc,
    },
    beamFrameFromPose(poseFromControl(models.thorax, ctrl), 1),
    spec,
    0,
    frame,
  );
  const display = new Uint8ClampedArray(spec.lines * spec.samples);
  applyConsole(frame, settings, createConsoleState(c.seed), display);
  const W = 512;
  const H = 400;
  const layout = computeSectorMapping(spec, W, H, false, 1);
  const rgba = new Uint8ClampedArray(W * H * 4);
  scanConvert(display, spec, layout, rgba);
  const crop = sectorCropBox(layout);
  const inp = new Float32Array(AI_INPUT_SIZE * AI_INPUT_SIZE);
  for (let iy = 0; iy < AI_INPUT_SIZE; iy++) {
    const fy = crop.sy + ((iy + 0.5) / AI_INPUT_SIZE) * crop.sh;
    const y0 = Math.max(0, Math.min(H - 1, Math.floor(fy)));
    const y1 = Math.min(H - 1, y0 + 1);
    const wy = fy - y0;
    for (let ix = 0; ix < AI_INPUT_SIZE; ix++) {
      const fx = crop.sx + ((ix + 0.5) / AI_INPUT_SIZE) * crop.sw;
      const x0 = Math.max(0, Math.min(W - 1, Math.floor(fx)));
      const x1 = Math.min(W - 1, x0 + 1);
      const wx = fx - x0;
      const p00 = rgba[(y0 * W + x0) * 4]!;
      const p10 = rgba[(y0 * W + x1) * 4]!;
      const p01 = rgba[(y1 * W + x0) * 4]!;
      const p11 = rgba[(y1 * W + x1) * 4]!;
      inp[iy * AI_INPUT_SIZE + ix] =
        ((p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy) / 255;
    }
  }
  const seg = segmentGrayscale128(inp, crop, layout.pxPerCm, false, 1);
  const sampleStructure = (x96: number, y96: number): number => {
    const fx = crop.sx + ((x96 + 0.5) / FLOW_INPUT_SIZE) * crop.sw;
    const fy = crop.sy + ((y96 + 0.5) / FLOW_INPUT_SIZE) * crop.sh;
    const pol = pixelToPolar(layout, fx, fy);
    if (pol.rCm < 0 || pol.rCm >= spec.depthCm || Math.abs(pol.thetaRad) > spec.sectorRad * 0.5) {
      return Structure.None;
    }
    const li = Math.min(
      spec.lines - 1,
      Math.max(0, Math.round(((pol.thetaRad + spec.sectorRad * 0.5) / spec.sectorRad) * (spec.lines - 1))),
    );
    const si = Math.min(spec.samples - 1, Math.max(0, Math.floor((pol.rCm / spec.depthCm) * spec.samples)));
    return frame.structure[li * spec.samples + si]!;
  };
  return { mask: seg.mask, aspectX: crop.sw / crop.sh, sampleStructure };
}

describe('R79 · Myocardial-only strain knots across all apical windows & clear ASE/EACVI strain report', () => {
  it('places strain knots strictly on LV myocardium (zero valve/LVOT/LA hooks, curved apical dome) across A4C/A2C/A3C/A5C on Analytic and TC 4D with exact mirror symmetry', async () => {
    const renderer = new ProceduralSliceRenderer();
    const cases = ['normal-excellent-window', 'hfref-severe-mr', 'hocm-sam', 'inferior-rwma'] as const;
    const views = ['a4c', 'a2c', 'a3c', 'a5c'] as const;

    let totalKnots = 0;
    let totalMyo = 0;
    let totalValveLvot = 0;
    let totalBasalValveOrLa = 0;
    let apexOnBlood = 0;
    let checkedMirror = false;

    for (const mode of ['analytic', 'ct4d'] as const) {
      for (const cid of cases) {
        let vh: VolumeHeart | null = null;
        if (mode === 'ct4d') {
          const c = loadCaseById(cid);
          const models = buildCaseModels(c, REST_PATIENT);
          const ed = computeHeartPose(models.heart, cycleStateAt(models.tables, 0));
          const vol = await loadCt4dVolume(fsFetch, selectCt4dAssetId(models.heart.anatomy));
          vh = volumeHeart(vol, models.heart, ed, { remodelLv: true });
        }

        for (const vid of views) {
          const { mask, aspectX, sampleStructure } = renderApicalMaskAndStructure(renderer, cid, vid, vh);
          const knots = extractLvWallKnotsFromMask(mask, aspectX);
          assert.ok(knots && knots.length === 37, `${mode} ${cid} ${vid} must yield 37 knots`);

          // Exact horizontal mirror symmetry check (invertLR invariance)
          if (!checkedMirror && mode === 'analytic' && cid === 'normal-excellent-window' && vid === 'a4c') {
            const M = AI_INPUT_SIZE;
            const flipped = new Uint8Array(M * M);
            for (let y = 0; y < M; y++) {
              for (let x = 0; x < M; x++) {
                flipped[y * M + (M - 1 - x)] = mask[y * M + x]!;
              }
            }
            const kFlip = extractLvWallKnotsFromMask(flipped, aspectX);
            assert.ok(kFlip && kFlip.length === 37);
            for (let k = 0; k < 37; k++) {
              const orig = knots[k]!;
              const mir = kFlip[36 - k]!;
              const expectedX = FLOW_INPUT_SIZE - 1 - orig.x;
              assert.ok(
                Math.abs(mir.x - expectedX) < 1e-4 && Math.abs(mir.y - orig.y) < 1e-4,
                `mirror mismatch at knot ${k}: (${mir.x.toFixed(3)},${mir.y.toFixed(3)}) vs (${expectedX.toFixed(3)},${orig.y.toFixed(3)})`,
              );
            }
            checkedMirror = true;
          }

          for (let k = 0; k < knots.length; k++) {
            const s = sampleStructure(knots[k]!.x, knots[k]!.y);
            totalKnots++;
            if (MYO_STRUCTURES.has(s)) totalMyo++;
            if (VALVE_OR_LVOT_STRUCTURES.has(s)) totalValveLvot++;
            if ((k <= 1 || k >= 35) && (VALVE_OR_LVOT_STRUCTURES.has(s) || s === Structure.LaCavity)) {
              totalBasalValveOrLa++;
            }
            if (k === 18 && s === Structure.LvCavity) apexOnBlood++;
          }
        }
      }
    }

    const myoPct = (100 * totalMyo) / totalKnots;
    assert.equal(checkedMirror, true);
    assert.equal(totalValveLvot, 0, `Expected 0 knots on valves/LVOT/aortic root across 32 apical views, got ${totalValveLvot}`);
    assert.equal(totalBasalValveOrLa, 0, `Expected 0 basal knots on valves/LVOT/LA across 32 apical views, got ${totalBasalValveOrLa}`);
    assert.equal(apexOnBlood, 0, `Expected apical knot k18 strictly on myocardium (0 on LvCavity), got ${apexOnBlood}`);
    assert.ok(myoPct >= 95.0, `Expected >= 95% of knots strictly on LV myocardium across 32 Analytic+TC4D views, got ${myoPct.toFixed(1)}%`);
  });

  it('classifies GLS with ASE/EACVI reference thresholds, summarizes regional levels & findings, and renders clear report UI with strict exam lockdown', () => {
    // 1. ASE/EACVI adult cutoffs & tone alignment with glsStatusColor
    assert.equal(classifyGlsStrain(-20.5).category, 'normal');
    assert.equal(classifyGlsStrain(-18.0).category, 'normal');
    assert.equal(classifyGlsStrain(-18.0).tone, 'normal');
    assert.equal(glsStatusColor(-18.0), '#34d399');

    assert.equal(classifyGlsStrain(-17.2).category, 'borderline');
    assert.equal(classifyGlsStrain(-16.0).category, 'borderline');
    assert.equal(classifyGlsStrain(-16.0).tone, 'borderline');
    assert.equal(glsStatusColor(-16.0), '#fbbf24');

    assert.equal(classifyGlsStrain(-15.5).category, 'mild');
    assert.equal(classifyGlsStrain(-12.0).category, 'mild');
    assert.equal(classifyGlsStrain(-11.5).category, 'moderate');
    assert.equal(classifyGlsStrain(-8.0).category, 'moderate');
    assert.equal(classifyGlsStrain(-6.0).category, 'severe');
    assert.equal(classifyGlsStrain(-6.0).tone, 'reduced');
    assert.equal(glsStatusColor(-6.0), '#fb7185');

    assert.equal(formatStrainPctEs(-18.44), '−18,4 %');
    assert.equal(formatStrainPctEs(0.0), '0,0 %');
    assert.equal(formatStrainPctEs(2.3), '+2,3 %');

    // 2. Normal 3P vs Focal RWMA vs Diffuse HFrEF summaries
    const baseSnap: AiStrainSnapshot = {
      kind: 'strain',
      studyKey: 's|1|analytic',
      sessionEpoch: 1,
      glsPct: -19.2,
      viewCount: 3,
      viewsAcquired: ['a4c', 'a2c', 'a3c'],
      primaryView: 'a4c',
      segments: {
        1: -19, 2: -18, 3: -20, 4: -19, 5: -20, 6: -19,
        7: -12.2, 8: -12.8, 9: -14.5, 10: -12.2, 11: -10.8, 12: -13.2,
        13: -21, 14: -20, 15: -19, 16: -20,
      },
      modelVersion: 'EchoFlowNet-Int8 v2',
      capturedAt: new Date().toISOString(),
    };
    const normSum = summarizeAiStrain(baseSnap);
    assert.equal(normSum.classification.label, 'Normal');
    assert.equal(normSum.acquiredCount, 16);
    assert.equal(normSum.diffuseImpairment, false);
    assert.equal(normSum.reducedSegments.length, 0);
    assert.equal(normSum.levels.apical, -20);

    const rwmaSnap: AiStrainSnapshot = {
      ...baseSnap,
      glsPct: -13.4,
      viewCount: 1,
      viewsAcquired: ['a2c'],
      primaryView: 'a2c',
      segments: { 4: -13.5, 10: -7.9, 15: -12.2, 13: -20.5, 7: -16.8, 1: -17.2 },
    };
    const rwmaSum = summarizeAiStrain(rwmaSnap);
    assert.equal(rwmaSum.classification.label, 'Reducido leve');
    assert.equal(rwmaSum.diffuseImpairment, false);
    assert.equal(rwmaSum.reducedSegments[0]?.id, 10);
    assert.equal(rwmaSum.reducedSegments[0]?.name, 'Inf. medio');

    const hfrefSnap: AiStrainSnapshot = {
      ...baseSnap,
      glsPct: -6.4,
      viewCount: 1,
      viewsAcquired: ['a4c'],
      primaryView: 'a4c',
      segments: { 3: -7.1, 9: -4.2, 14: -6.8, 16: -7.5, 12: -5.4, 6: -7.2 },
    };
    const hfrefSum = summarizeAiStrain(hfrefSnap);
    assert.equal(hfrefSum.classification.label, 'Reducido severo');
    assert.equal(hfrefSum.diffuseImpairment, true);

    // 3. Clipboard text export includes interpretation, ASE/EACVI reference values, levels, and distribution
    const rwmaLines = formatAiReportLines(
      filterAiReportByManualMeasurements({ studyKey: 's|1|analytic', strain: rwmaSnap }, []),
    );
    assert.ok(rwmaLines.some((l) => l.includes('Reducido leve') && l.includes(GLS_ASE_REFERENCE_LINE)));
    assert.ok(rwmaLines.some((l) => l.includes('Niveles VI (6/16 seg.)') && l.includes('Basal') && l.includes('Apical')));
    assert.ok(rwmaLines.some((l) => l.includes('Inf. medio')));

    const hfrefLines = formatAiReportLines(
      filterAiReportByManualMeasurements({ studyKey: 's|1|analytic', strain: hfrefSnap }, []),
    );
    assert.ok(hfrefLines.some((l) => l.includes('Reducido severo')));
    assert.ok(hfrefLines.some((l) => l.includes('compromiso difuso')));

    // 4. AiBullseyeSvg color scale legend toggle
    const svgWithLegend = renderToStaticMarkup(createElement(AiBullseyeSvg, { segments: baseSnap.segments }));
    assert.match(svgWithLegend, /cr-ai-color-legend/);
    assert.match(svgWithLegend, /≤ −18 %/);
    const svgNoLegend = renderToStaticMarkup(
      createElement(AiBullseyeSvg, { segments: baseSnap.segments, showLegend: false }),
    );
    assert.doesNotMatch(svgNoLegend, /cr-ai-color-legend/);

    // 5. ReportScreen markup in sandbox vs strict exam lockdown
    const store = useSimStore;
    store.getState().setMode('sandbox');
    store.getState().loadCase('hfref-severe-mr');
    const st = store.getState();
    const liveSnap: AiStrainSnapshot = {
      ...hfrefSnap,
      studyKey: `${st.caseId}|${st.sessionEpoch}|${st.anatomy}`,
      sessionEpoch: st.sessionEpoch,
    };
    store.getState().saveAiResult(liveSnap);

    const renderWithLiveStore = (): string => {
      const init = store.getInitialState();
      const cur = store.getState();
      const saved = {
        mode: init.mode,
        caseId: init.caseId,
        anatomy: init.anatomy,
        sessionEpoch: init.sessionEpoch,
        examFinished: init.examFinished,
        measurements: init.measurements,
        aiReport: init.aiReport,
        ui: init.ui,
      };
      Object.assign(init, {
        mode: cur.mode,
        caseId: cur.caseId,
        anatomy: cur.anatomy,
        sessionEpoch: cur.sessionEpoch,
        examFinished: cur.examFinished,
        measurements: cur.measurements,
        aiReport: cur.aiReport,
        ui: cur.ui,
      });
      try {
        return renderToStaticMarkup(createElement(ReportScreen));
      } finally {
        Object.assign(init, saved);
      }
    };

    const sandboxHtml = renderWithLiveStore();
    assert.match(sandboxHtml, /cr-ai-strain-card/);
    assert.match(sandboxHtml, /Reducido severo/);
    assert.match(sandboxHtml, /Referencia ASE\/EACVI/);
    assert.match(sandboxHtml, /Normal ≤ −18 %/);
    assert.match(sandboxHtml, /Compromiso difuso:/);
    assert.match(sandboxHtml, /cr-ai-color-legend/);

    // Exam lockdown: zero strain card / reference / bull's-eye
    store.getState().setMode('exam', 'hfref-severe-mr');
    const examHtml = renderWithLiveStore();
    assert.doesNotMatch(examHtml, /cr-ai-strain-card/);
    assert.doesNotMatch(examHtml, /Referencia ASE\/EACVI/);
    assert.doesNotMatch(examHtml, /cr-ai-bullseye/);

    // Restore clean store state
    store.getState().setMode('sandbox');
    store.getState().loadCase('normal-excellent-window');
  });
});
