import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { add, dot, scale } from '@/core/vec3';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, nudgedControl, poseFromControl, steerSectorInPlane } from '@/simulator/probe/pose';
import { frameBus } from '@/app/frameBus';
import { useSimStore } from '@/app/store';
import { A5C_2D_FRAMING_TILT_DEG, spectralCursorForView } from '@/app/store/acquisitionSlice';
import type { SimRequest } from '@/simulator/core/protocol';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { aha17FromCode } from './lvSegments';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { classifyHeart, computeHeartPose, torsoToHeart } from './heartModel';
import { sceneClassifier } from './sceneClassifier';
import { makeSample, Structure } from './tissue';

describe('R81 · Structure fidelity: clean A3C (no basal RV J-hook), full A5C LA & clean PSAX-AV', () => {
  it('eliminates the phantom basal RV blade below z=-0.75 in A3C, clears A3C right-margin RV via -6° steer, and preserves PLAX RVOT', () => {
    const def = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(def, REST_PATIENT);
    const es = computeHeartPose(heart, cycleStateAt(tables, 0.35));
    const cls = sceneClassifier({ heart, thorax, heartPose: es });
    const q = makeSample();

    const a3cCanon = canonicalControl(getViewTarget('a3c'), heart, thorax);
    const a3cSteered = steerSectorInPlane(a3cCanon, -6);
    const half = (80 * Math.PI) / 180 / 2;

    const scanA3c = (ctrl: typeof a3cCanon) => {
      const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
      let rvWall = 0,
        rvDeepBasal = 0,
        ao = 0,
        la = 0;
      const segs = new Set<number>();
      for (let li = 0; li < 75; li++) {
        const th = -half + (li / 74) * 2 * half;
        for (let ri = 8; ri < 120; ri++) {
          const r = (ri / 120) * 16;
          const pT = add(bm.origin, add(scale(bm.forward, r * Math.cos(th)), scale(bm.lateral, r * Math.sin(th))));
          cls(pT.x, pT.y, pT.z, q);
          if (q.segment > 0) segs.add(aha17FromCode(q.segment));
          const pH = torsoToHeart(heart.frame, pT);
          if (q.structure === Structure.RvCavity || q.structure === Structure.Rvot || q.structure === Structure.RvWall) {
            if (pH.z < -0.75) rvDeepBasal++;
            if (q.structure === Structure.RvWall) rvWall++;
          } else if (q.structure === Structure.AorticRoot || q.structure === Structure.AorticValve) {
            ao++;
          } else if (q.structure === Structure.LaCavity) {
            la++;
          }
        }
      }
      return { rvWall, rvDeepBasal, ao, la, segs: [...segs].sort((a, b) => a - b) };
    };

    const canon = scanA3c(a3cCanon);
    const steered = scanA3c(a3cSteered);
    assert.deepEqual(canon.segs, [2, 5, 8, 11, 14, 16, 17], `Expected canonical AHA-17 A3C segments, got ${canon.segs}`);
    assert.deepEqual(steered.segs, [2, 5, 8, 11, 14, 16, 17], `Expected steered A3C AHA-17 segments, got ${steered.segs}`);
    assert.equal(canon.rvDeepBasal, 0, `Expected zero phantom basal RV blade below z=-0.75 in A3C, got ${canon.rvDeepBasal}`);
    assert.ok(
      steered.rvWall <= canon.rvWall * 0.55,
      `Expected -6° A3C steer to clear >=45% of right-margin RV free wall (canon=${canon.rvWall}, steered=${steered.rvWall})`,
    );
    assert.ok(steered.ao >= 160 && steered.la >= 300, `Expected crisp Ao (${steered.ao}) and LA (${steered.la}) in steered A3C`);

    // PLAX must retain a full RVOT cavity above the anteroseptum
    const plaxBm = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)), 1);
    let plaxRv = 0;
    for (let li = 0; li < 61; li++) {
      const th = -half + (li / 60) * 2 * half;
      for (let ri = 5; ri < 120; ri++) {
        const r = (ri / 120) * 16;
        const pT = add(plaxBm.origin, add(scale(plaxBm.forward, r * Math.cos(th)), scale(plaxBm.lateral, r * Math.sin(th))));
        cls(pT.x, pT.y, pT.z, q);
        if (q.structure === Structure.RvCavity || q.structure === Structure.Rvot) plaxRv++;
      }
    }
    assert.ok(plaxRv >= 550, `Expected full PLAX RV/RVOT cavity preserved, got ${plaxRv}`);
  });

  it('gives both canonical (+8.5°) and anatomical (+4.25°) A5C a clear, realistic Left Atrium across normal and pathological cases', () => {
    const q = makeSample();
    for (const cid of ['normal-excellent-window', 'aortic-stenosis-severe', 'hocm-sam', 'hfref-severe-mr', 'mitral-stenosis-severe'] as const) {
      const def = loadCaseById(cid);
      const { heart, thorax, tables } = buildCaseModels(def, REST_PATIENT);
      const es = computeHeartPose(heart, cycleStateAt(tables, 0.35));
      const cls = sceneClassifier({ heart, thorax, heartPose: es });
      const c0 = canonicalControl(getViewTarget('a5c'), heart, thorax);

      const scanA5c = (ctrl: typeof c0) => {
        const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
        let la = 0,
          ao = 0,
          minL = 99,
          maxL = -99,
          minR = 99,
          maxR = -99;
        for (let li = 0; li < 75; li++) {
          const th = -0.7 + (li / 74) * 1.4;
          for (let ri = 35; ri < 115; ri++) {
            const r = (ri / 115) * 18;
            const pT = add(bm.origin, add(scale(bm.forward, r * Math.cos(th)), scale(bm.lateral, r * Math.sin(th))));
            cls(pT.x, pT.y, pT.z, q);
            if (q.structure === Structure.LaCavity) {
              la++;
              minL = Math.min(minL, r * Math.sin(th));
              maxL = Math.max(maxL, r * Math.sin(th));
              minR = Math.min(minR, r * Math.cos(th));
              maxR = Math.max(maxR, r * Math.cos(th));
            } else if (q.structure === Structure.AorticRoot || q.structure === Structure.AorticValve) {
              ao++;
            }
          }
        }
        return { la, ao, w: maxL > minL ? maxL - minL : 0, h: maxR > minR ? maxR - minR : 0 };
      };

      const can = scanA5c(c0);
      const mid = scanA5c(nudgedControl(c0, -2.0, 0));
      const anat = scanA5c(nudgedControl(c0, -4.25, 0));
      assert.ok(can.la >= 8 && can.h >= 0.7, `${cid} canonical A5C (+8.5°) must keep continuous anterolateral LA (was 0 px), got la=${can.la} (${can.w.toFixed(2)}x${can.h.toFixed(2)} cm)`);
      assert.ok(can.ao >= 120, `${cid} canonical A5C must keep a full aortic root/LVOT, got ao=${can.ao}`);
      assert.ok(mid.la >= 25 && mid.w >= 1.2 && mid.h >= 1.5 && mid.ao >= 120, `${cid} mid-anterior A5C (+6.5°) must bridge LA smoothly without disappearing (got la=${mid.la} ${mid.w.toFixed(2)}x${mid.h.toFixed(2)} cm, ao=${mid.ao})`);
      assert.ok(anat.la >= 160 && anat.ao >= 55, `${cid} anatomical A5C (+4.25°) must show full LA (${anat.la}) and Ao (${anat.ao})`);
    }

    // 3D 26-connected LaCavity topology (no detached floating blood cysts > 5 voxels) & LaWall out.sdf <= 0
    for (const cid of ['normal-excellent-window', 'aortic-stenosis-severe', 'hocm-sam', 'hfpef-concentric-lvh', 'pulmonary-hypertension-rv'] as const) {
      const def = loadCaseById(cid);
      const { heart, tables } = buildCaseModels(def, REST_PATIENT);
      for (const ph of [0.0, 0.35] as const) {
        const hp = computeHeartPose(heart, cycleStateAt(tables, ph));
        const step = 0.2;
        const x0 = -3.6, x1 = 3.8, y0 = -3.8, y1 = 2.4, z0 = -4.6, z1 = 1.6;
        const nx = Math.ceil((x1 - x0) / step) + 1;
        const ny = Math.ceil((y1 - y0) / step) + 1;
        const nz = Math.ceil((z1 - z0) / step) + 1;
        const grid = new Uint8Array(nx * ny * nz);
        let wallPos = 0;
        for (let ix = 0; ix < nx; ix++) {
          const x = x0 + ix * step;
          for (let iy = 0; iy < ny; iy++) {
            const y = y0 + iy * step;
            for (let iz = 0; iz < nz; iz++) {
              const z = z0 + iz * step;
              if (classifyHeart(heart, hp, x, y, z, q)) {
                if (q.structure === Structure.LaCavity) grid[(ix * ny + iy) * nz + iz] = 1;
                else if (q.structure === Structure.LaWall && q.sdf > 1e-6) wallPos++;
              }
            }
          }
        }
        assert.equal(wallPos, 0, `${cid} phase=${ph} must keep LaWall out.sdf <= 0 (got ${wallPos} positive)`);
        const vis = new Uint8Array(grid.length);
        const comps: number[] = [];
        const stack: number[] = [];
        for (let idx = 0; idx < grid.length; idx++) {
          if (!grid[idx] || vis[idx]) continue;
          vis[idx] = 1;
          stack.push(idx);
          let cnt = 0;
          while (stack.length) {
            const cur = stack.pop()!;
            cnt++;
            const iz = cur % nz;
            const t = (cur - iz) / nz;
            const iy = t % ny;
            const ix = (t - iy) / ny;
            for (let dx = -1; dx <= 1; dx++) {
              const nx2 = ix + dx; if (nx2 < 0 || nx2 >= nx) continue;
              for (let dy = -1; dy <= 1; dy++) {
                const ny2 = iy + dy; if (ny2 < 0 || ny2 >= ny) continue;
                for (let dz = -1; dz <= 1; dz++) {
                  const nz2 = iz + dz; if (nz2 < 0 || nz2 >= nz) continue;
                  const nIdx = (nx2 * ny + ny2) * nz + nz2;
                  if (grid[nIdx] && !vis[nIdx]) { vis[nIdx] = 1; stack.push(nIdx); }
                }
              }
            }
          }
          comps.push(cnt);
        }
        comps.sort((a, b) => b - a);
        const maxDetached = comps[1] ?? 0;
        assert.ok(maxDetached <= 5, `${cid} phase=${ph} LaCavity must have no detached 3D blood cysts (comps=[${comps.join(',')}])`);
      }
    }
  });

  it('removes the floating 7 o-clock IAS tail in PSAX-AV', () => {
    const def = loadCaseById('normal-excellent-window');
    const { heart, thorax, tables } = buildCaseModels(def, REST_PATIENT);
    const ed = computeHeartPose(heart, cycleStateAt(tables, 0.0));
    const q = makeSample();

    // 1. Analytic PSAX-AV: no floating IAS tail below RA at r = 11.4..12.4 cm
    const psaxBm = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('psax-av'), heart, thorax)), 1);
    const clsEd = sceneClassifier({ heart, thorax, heartPose: ed });
    let deepFloatingIas = 0;
    for (let dep = 11.4; dep <= 12.4; dep += 0.2) {
      let rowHasRa = false;
      let rowIas = 0;
      for (let lat = -5.5; lat <= 2.0; lat += 0.2) {
        const pT = add(psaxBm.origin, add(scale(psaxBm.forward, dep), scale(psaxBm.lateral, lat)));
        clsEd(pT.x, pT.y, pT.z, q);
        if (q.structure === Structure.RaCavity || q.structure === Structure.RaWall) rowHasRa = true;
        if (q.structure === Structure.InteratrialSeptum) rowIas++;
      }
      if (!rowHasRa) deepFloatingIas += rowIas;
    }
    assert.equal(deepFloatingIas, 0, `Expected 0 floating IAS tail samples past RA in PSAX-AV, got ${deepFloatingIas}`);
  });

  it('steers A3C preset -6° in-plane and frames A5C at -4.25° on analytic anatomy', async (t) => {
    const def = loadCaseById('normal-excellent-window');
    const { heart, thorax } = buildCaseModels(def, REST_PATIENT);
    const a3cCanon = canonicalControl(getViewTarget('a3c'), heart, thorax);
    const a5cCanon = canonicalControl(getViewTarget('a5c'), heart, thorax);

    t.mock.method(frameBus, 'request', async (request: SimRequest) => {
      if (request.kind !== 'canonicalControl') return null;
      const control = request.viewId === 'a3c' ? a3cCanon : request.viewId === 'a5c' ? a5cCanon : a3cCanon;
      return { kind: 'canonicalControl', control };
    });

    const sim = useSimStore.getState();
    const acquire = async (view: string) => {
      await sim.startPresetView(view, { byLearner: true });
      sim.tickPresetAnimation(Infinity);
      return useSimStore.getState().probe;
    };

    const a3cCanonBm = beamFrameFromPose(poseFromControl(thorax, a3cCanon), 1);
    const beamSteerDeg = (probe: typeof a3cCanon) => {
      const bm = beamFrameFromPose(poseFromControl(thorax, probe), 1);
      const fwdCos = Math.max(-1, Math.min(1, dot(bm.forward, a3cCanonBm.forward)));
      const normDot = Math.abs(dot(bm.normal, a3cCanonBm.normal));
      return { angleDeg: (Math.acos(fwdCos) * 180) / Math.PI, normDot };
    };

    try {
      sim.setMode('sandbox');
      sim.setModality('2d');

      // Analytic: A3C steers -6° in-plane (0° plane error), A5C tilts -4.25°
      sim.setAnatomy('analytic');
      const anaA3c = await acquire('a3c');
      const anaSteer = beamSteerDeg(anaA3c);
      assert.ok(
        Math.abs(anaSteer.angleDeg - 6) < 0.05 && anaSteer.normDot > 0.9999 && anaA3c.grip?.steering != null,
        `analytic A3C preset must steer 6° in-plane (angle=${anaSteer.angleDeg.toFixed(3)}°, normDot=${anaSteer.normDot.toFixed(6)})`,
      );
      const anaA5c = await acquire('a5c');
      assert.ok(
        Math.abs(anaA5c.tiltDeg - nudgedControl(a5cCanon, A5C_2D_FRAMING_TILT_DEG, 0).tiltDeg) < 0.2,
        `analytic A5C preset must tilt ${A5C_2D_FRAMING_TILT_DEG}°`,
      );

      // Spectral cursor compensates -6° steering on A3C PW/CW
      const curSteered = spectralCursorForView('cw', 'a3c', 16, (80 * Math.PI) / 180, -6);
      assert.ok(Math.abs(curSteered.cursorThetaRad - (0.05 + (6 * Math.PI) / 180)) < 1e-4, 'A3C CW cursor must compensate -6° steer');
    } finally {
      sim.setAnatomy('analytic');
      sim.resetProbe();
    }
  });
});
