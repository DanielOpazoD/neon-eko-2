import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose, ROOT_EXCURSION } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import type { CineBuffer } from '@/simulator/core/cineBuffer';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { colorBoxForView } from '@/simulator/doppler/color/colorDoppler';
import {
  buildFlowParams,
  sampleFlow,
  type FlowSample,
} from '@/simulator/doppler/flow-primitives/flowField';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

function fresh(): FlowSample {
  return { vx: 0, vy: 0, vz: 0, dispersion: 0, mixingWidthMps: 0, present: 0 };
}

describe('R95 · Color Doppler 3D Cross-Beam Turbulent Mosaic (HOCM+SAM & Severe AS, PR #104)', () => {
  it('ignites HOCM+SAM subaortic LVOT & aortic-root turbulent mosaic in sync with SAM-septal contact while keeping early systole and pre-SAM LVOT laminar', () => {
    const hocm = loadCaseById('hocm-sam');
    const { heart, tables, thorax } = buildCaseModels(hocm, REST_PATIENT);
    const flow = buildFlowParams(hocm, heart, tables, thorax);
    const sampleAt = (phase: number, tAv: number, st: Structure) => {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase, flow.flowPeaks));
      const cz = flow.avCenter.z + hp.zAnn * ROOT_EXCURSION;
      const out = fresh();
      sampleFlow(
        flow,
        tables,
        hp,
        phase,
        flow.avCenter.x + hp.swingX + flow.avAxis.x * tAv,
        flow.avCenter.y + flow.avAxis.y * tAv,
        cz + flow.avAxis.z * tAv,
        out,
        st,
      );
      return out;
    };

    // Early systole before SAM contact (ph = 0.18, narrowPeak === 0): strictly laminar
    const earlyLvot = sampleAt(0.18, -0.3, Structure.Lvot);
    const earlyAo = sampleAt(0.18, 0.8, Structure.AorticRoot);
    assert.ok(earlyLvot.dispersion <= 0.08 && (earlyLvot.mixingWidthMps ?? 0) === 0);
    assert.ok(earlyAo.dispersion <= 0.08 && (earlyAo.mixingWidthMps ?? 0) === 0);

    // Mid-systole right at SAM-septal contact (ph = 0.26): mosaic already ignites downstream of -0.6 cm
    const midSubAo = sampleAt(0.26, -0.3, Structure.Lvot);
    const midRoot = sampleAt(0.26, 0.8, Structure.AorticRoot);
    assert.ok(
      (midSubAo.mixingWidthMps ?? 0) >= 0.25,
      `mid-systole SAM-contact LVOT mixingWidthMps=${midSubAo.mixingWidthMps} must be >= 0.25`,
    );
    assert.ok(
      (midRoot.mixingWidthMps ?? 0) >= 0.25,
      `mid-systole SAM-contact AorticRoot mixingWidthMps=${midRoot.mixingWidthMps} must be >= 0.25`,
    );

    // Mid-late systole (ph = 0.32, 0.36):
    // - Proximal pre-SAM LVOT (tAv = -1.55 cm) stays strictly laminar (PW LVOT invariant)
    // - Post-SAM LVOT & AorticRoot carry rich 3D turbulent spectral broadening
    for (const ph of [0.32, 0.36]) {
      const prox = sampleAt(ph, -1.55, Structure.Lvot);
      assert.ok(
        prox.dispersion <= 0.06 && (prox.mixingWidthMps ?? 0) === 0,
        `pre-SAM proximal LVOT at ph=${ph} must stay laminar (disp=${prox.dispersion}, mix=${prox.mixingWidthMps})`,
      );
      const subAo = sampleAt(ph, -0.3, Structure.Lvot);
      const root = sampleAt(ph, 0.8, Structure.AorticRoot);
      assert.ok(
        (subAo.mixingWidthMps ?? 0) >= 0.35,
        `post-SAM LVOT at ph=${ph} must populate mixingWidthMps >= 0.35, got ${subAo.mixingWidthMps}`,
      );
      assert.ok(
        (root.mixingWidthMps ?? 0) >= 0.35,
        `post-SAM AorticRoot at ph=${ph} must populate mixingWidthMps >= 0.35, got ${root.mixingWidthMps}`,
      );
    }

    // Rendered HOCM PLAX Color:
    // - Early systole (ph in 0.14..0.20) stays laminar (AoRoot mosaic <= 15%)
    // - Mid-systolic SAM contact (ph in 0.25..0.29) already paints clear AoRoot mosaic (>= 40%)
    // - Late-systolic peak SAM (ph in 0.30..0.39) reaches LVOT >= 65% and AoRoot >= 85%
    const base = baseInput({ modality: 'color', quality: 'medium', rendererBackend: 'procedural' });
    const box = colorBoxForView('plax', base.settings.depthCm, (base.settings.sectorDeg * Math.PI) / 180);
    const core = new SimulatorCore(hocm, base);
    try {
      const probe = canonicalControl(getViewTarget('plax')!, heart, thorax);
      core.setInput({ ...base, probe, color: { ...base.color, ...box } });
      const cine = (core as unknown as { cine: CineBuffer }).cine;
      let earlyFrames = 0;
      let midFrames = 0;
      let lateFrames = 0;
      let earlyMaxAoMosPct = 0;
      let midAoMosPct = 0;
      let peakLvotMosPct = 0;
      let peakAoMosPct = 0;
      let lastId = -1;
      for (let i = 0; i < 280; i++) {
        core.step(0.013);
        const f = cine.newest;
        if (!f?.colorVel || f.frameId === lastId) continue;
        lastId = f.frameId;
        let lN = 0, lHi = 0, aN = 0, aHi = 0;
        for (let k = 0; k < f.colorVel.length; k++) {
          if (!Number.isFinite(f.colorVel[k])) continue;
          const st = f.structure[k];
          const vr = f.colorVar![k]!;
          if (st === Structure.Lvot) { lN++; if (vr > 0.25) lHi++; }
          else if (st === Structure.AorticRoot) { aN++; if (vr > 0.25) aHi++; }
        }
        if (f.phase >= 0.14 && f.phase <= 0.205 && aN >= 100) {
          earlyFrames++;
          earlyMaxAoMosPct = Math.max(earlyMaxAoMosPct, (100 * aHi) / aN);
        } else if (f.phase >= 0.24 && f.phase <= 0.295 && aN >= 150) {
          midFrames++;
          midAoMosPct = Math.max(midAoMosPct, (100 * aHi) / aN);
        } else if (f.phase >= 0.30 && f.phase <= 0.39) {
          lateFrames++;
          if (lN >= 60) peakLvotMosPct = Math.max(peakLvotMosPct, (100 * lHi) / lN);
          if (aN >= 200) peakAoMosPct = Math.max(peakAoMosPct, (100 * aHi) / aN);
        }
      }
      assert.ok(
        earlyFrames > 0 && midFrames > 0 && lateFrames > 0,
        `Expected sampled frames in early (${earlyFrames}), mid (${midFrames}), and late (${lateFrames}) systole`,
      );
      assert.ok(
        earlyMaxAoMosPct <= 15,
        `HOCM PLAX early systole before SAM contact must stay laminar (AoRoot mosaic=${earlyMaxAoMosPct.toFixed(1)}% <= 15%)`,
      );
      assert.ok(
        midAoMosPct >= 40,
        `HOCM PLAX mid-systolic SAM-contact AorticRoot mosaic=${midAoMosPct.toFixed(1)}% must reach >= 40%`,
      );
      assert.ok(
        peakLvotMosPct >= 65,
        `HOCM PLAX late-systolic LVOT mosaic=${peakLvotMosPct.toFixed(1)}% must reach >= 65%`,
      );
      assert.ok(
        peakAoMosPct >= 85,
        `HOCM PLAX late-systolic AorticRoot mosaic=${peakAoMosPct.toFixed(1)}% must reach >= 85%`,
      );
    } finally {
      core.dispose();
    }
  });

  it('populates post-valvular 3D mixingWidthMps in severe calcific AS (PLAX & A5C mosaic) while keeping upstream LVOT strictly laminar', () => {
    const asCase = loadCaseById('aortic-stenosis-severe');
    const { heart, tables, thorax } = buildCaseModels(asCase, REST_PATIENT);
    const flow = buildFlowParams(asCase, heart, tables, thorax);
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.24, flow.flowPeaks));
    const cz = flow.avCenter.z + hp.zAnn * ROOT_EXCURSION;

    const pre = fresh();
    sampleFlow(
      flow,
      tables,
      hp,
      0.24,
      flow.avCenter.x + hp.swingX + flow.avAxis.x * -0.5,
      flow.avCenter.y + flow.avAxis.y * -0.5,
      cz + flow.avAxis.z * -0.5,
      pre,
      Structure.Lvot,
    );
    const post = fresh();
    sampleFlow(
      flow,
      tables,
      hp,
      0.24,
      flow.avCenter.x + hp.swingX + flow.avAxis.x * 0.8,
      flow.avCenter.y + flow.avAxis.y * 0.8,
      cz + flow.avAxis.z * 0.8,
      post,
      Structure.AorticRoot,
    );
    assert.equal(pre.mixingWidthMps ?? 0, 0, 'AS upstream LVOT must keep mixingWidthMps = 0');
    assert.ok((post.mixingWidthMps ?? 0) >= 0.4, `AS post-valvular sinus mixingWidthMps=${post.mixingWidthMps}`);

    // STJ / proximal ascending aorta continuity (tAv = 2.2 cm, inAorta = true): post-stenotic mixing carries smoothly past STJ
    const stj = fresh();
    sampleFlow(
      flow,
      tables,
      hp,
      0.24,
      flow.avCenter.x + hp.swingX + flow.avAxis.x * 2.2,
      flow.avCenter.y + flow.avAxis.y * 2.2,
      cz + flow.avAxis.z * 2.2,
      stj,
      Structure.AscendingAorta,
    );
    assert.ok((stj.mixingWidthMps ?? 0) >= 0.25, `AS proximal ascending aorta (tAv=2.2 cm) mixingWidthMps=${stj.mixingWidthMps}`);

    for (const viewId of ['plax', 'a5c'] as const) {
      const base = baseInput({ modality: 'color', quality: 'medium', rendererBackend: 'procedural' });
      const box = colorBoxForView(viewId, base.settings.depthCm, (base.settings.sectorDeg * Math.PI) / 180);
      const core = new SimulatorCore(asCase, base);
      try {
        const probe = canonicalControl(getViewTarget(viewId)!, heart, thorax);
        core.setInput({ ...base, probe, color: { ...base.color, ...box } });
        const cine = (core as unknown as { cine: CineBuffer }).cine;
        let lvotFrames = 0;
        let aoFrames = 0;
        let peakAoMosPct = 0;
        let peakLvotMosPct = 0;
        let lastId = -1;
        for (let i = 0; i < 120; i++) {
          core.step(0.014);
          const f = cine.newest;
          if (!f?.colorVel || f.frameId === lastId) continue;
          lastId = f.frameId;
          if (f.phase < 0.16 || f.phase > 0.34) continue;
          let lN = 0, lHi = 0, aN = 0, aHi = 0;
          for (let k = 0; k < f.colorVel.length; k++) {
            if (!Number.isFinite(f.colorVel[k])) continue;
            const st = f.structure[k];
            const vr = f.colorVar![k]!;
            if (st === Structure.Lvot) { lN++; if (vr > 0.25) lHi++; }
            else if (st === Structure.AorticRoot) { aN++; if (vr > 0.25) aHi++; }
          }
          if (lN >= 50) { lvotFrames++; peakLvotMosPct = Math.max(peakLvotMosPct, (100 * lHi) / lN); }
          if (aN >= 150) { aoFrames++; peakAoMosPct = Math.max(peakAoMosPct, (100 * aHi) / aN); }
        }
        assert.ok(
          lvotFrames > 0 && aoFrames > 0,
          `Severe AS ${viewId.toUpperCase()} expected systolic LVOT (${lvotFrames}) and AoRoot (${aoFrames}) frames`,
        );
        assert.ok(
          peakLvotMosPct <= 20,
          `Severe AS ${viewId.toUpperCase()} upstream LVOT mosaic=${peakLvotMosPct.toFixed(1)}% must stay laminar (<= 20%)`,
        );
        assert.ok(
          peakAoMosPct >= 75,
          `Severe AS ${viewId.toUpperCase()} post-valvular AorticRoot mosaic=${peakAoMosPct.toFixed(1)}% must reach >= 75%`,
        );
      } finally {
        core.dispose();
      }
    }
  });
});
