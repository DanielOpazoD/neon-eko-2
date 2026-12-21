import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { v3 } from '@/core/vec3';
import { START_PROBE } from '@/app/store/helpers';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { selectCt4dAssetId } from './ct4dManifest';
import { computeHeartPose } from './heartModel';
import { loadCt4dVolume, loadRoderoVolume, type AssetFetcher } from './roderoAsset';
import { makeSample, Structure } from './tissue';
import { edt, edtBounded, volumeHeart } from './volumeHeart';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import {
  buildFlowParams,
  sampleTrFlow,
  trRegurgitantOrigin,
  trRegurgitantOriginX,
} from '@/simulator/doppler/flow-primitives/flowField';
import { controlThroughCrux, getViewTarget } from '@/simulator/windows/viewTargets';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import type { SimInput } from '@/simulator/core/protocol';
import { DEFAULT_ACQUISITION } from '@/simulator/renderer/types';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { DEFAULT_SPECTRAL } from '@/simulator/doppler/spectral/spectrum';

const fsFetch: AssetFetcher = async (path) =>
  Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer;

function makeInput(probe = START_PROBE, anatomy: 'ct4d' | 'analytic' = 'ct4d'): SimInput {
  return {
    probe,
    patient: REST_PATIENT,
    settings: { ...DEFAULT_ACQUISITION, depthCm: 18 },
    modality: '2d',
    frozen: false,
    cineOffset: 0,
    color: { ...DEFAULT_COLOR },
    spectral: { ...DEFAULT_SPECTRAL },
    cursorThetaRad: 0,
    gateDepthCm: 8,
    quality: 'medium',
    display: { width: 640, height: 480 },
    rendererBackend: 'atlas',
    anatomy,
    imageFormation: 'lattice',
    artifactOverrides: null,
    needSegments: false,
    needStructure: true,
    sessionEpoch: 0,
    hintViewId: null,
    paused: false,
  };
}

test('R77.1: edtBounded matches full 3D edt bit-for-bit within maxDistVox and bounds exterior cleanly', () => {
  const dims: [number, number, number] = [28, 24, 22];
  const [nx, ny, nz] = dims;
  const n = nx * ny * nz;
  const mask = new Uint8Array(n);
  // Two disconnected clusters inside the volume
  for (let k = 8; k <= 10; k++) {
    for (let j = 7; j <= 9; j++) {
      for (let i = 9; i <= 12; i++) mask[i + nx * (j + ny * k)] = 1;
    }
  }
  mask[18 + nx * (14 + ny * 15)] = 1;

  const full = edt(dims, (v) => mask[v] === 1);
  const maxDistVox = 5;
  const bounded = edtBounded(dims, (v) => mask[v] === 1, maxDistVox);

  let checkedInside = 0;
  let checkedOutside = 0;
  for (let v = 0; v < n; v++) {
    if (full[v]! <= maxDistVox) {
      assert.equal(bounded[v], full[v], `voxel ${v}: bounded ${bounded[v]} !== full ${full[v]}`);
      checkedInside++;
    } else {
      assert.ok(bounded[v]! > maxDistVox, `voxel ${v}: exterior ${bounded[v]} must exceed ${maxDistVox}`);
      checkedOutside++;
    }
  }
  assert.ok(checkedInside > 400 && checkedOutside > 5000);

  // Empty feature set must return finite large values everywhere
  const empty = edtBounded(dims, () => false, 4);
  for (let v = 0; v < n; v++) assert.ok(empty[v]! > 1e5);
});

test('R77.2: remodeled ct4d A4C opens all four chambers with zero AV penalty and preserves legacy Rodero crux', async () => {
  for (const caseId of ['normal-excellent-window', 'hocm-sam'] as const) {
    const c = loadCaseById(caseId);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
    const vol = await loadCt4dVolume(fsFetch, selectCt4dAssetId(heart.anatomy));
    const vh = volumeHeart(vol, heart, ed, { remodelLv: true });
    const gpu = vh.gpu();

    // Verify 0 boundary voxels with CT4D_GRID_PAD_VOX = 8
    const [nx, ny, nz] = gpu.dims;
    let borderHits = 0;
    for (let k = 0; k < nz; k++) {
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          if (i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1) {
            if (gpu.labels[i + nx * (j + ny * k)] !== 0) borderHits++;
          }
        }
      }
    }
    assert.equal(borderHits, 0, `${caseId}: remodeled volume must keep 0 boundary voxels`);

    const ctrl = controlThroughCrux(getViewTarget('a4c'), heart, thorax, v3(...vh.crux()), vh);
    const core = new SimulatorCore(c, makeInput(ctrl, 'ct4d'), {
      fetchAsset: fsFetch,
      createGpu: () => ({ renderer: null, reason: 'r77-test' }),
    });
    await core.roderoReady();
    const out = core.step(1 / 30);
    assert.ok(out?.view, `${caseId}: step must return view score`);
    assert.equal(out.view.bestViewId, 'a4c', `${caseId}: bestViewId must be a4c`);
    assert.ok(out.view.score >= 78, `${caseId}: A4C score ${out.view.score} must be >= 78`);
    assert.ok(
      !out.view.penaltyLandmarksPresent.includes('av'),
      `${caseId}: A4C crux cap must not open the aortic valve`,
    );
    assert.ok(
      !out.view.missingLandmarks.includes('tv') && !out.view.missingLandmarks.includes('ra'),
      `${caseId}: A4C must keep TV and RA visible (missing: ${out.view.missingLandmarks.join(',')})`,
    );
  }

  // Legacy Rodero (remodelLv = false) keeps its native un-capped crux completely untouched
  const norm = loadCaseById('normal-excellent-window');
  const { heart, tables } = buildCaseModels(norm, REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const roderoVol = await loadRoderoVolume(fsFetch);
  const roderoVh = volumeHeart(roderoVol, heart, ed, { remodelLv: false });
  const rCrux = roderoVh.crux();
  assert.ok(rCrux[1] < -0.6, `Legacy Rodero crux.y (${rCrux[1].toFixed(2)}) must remain un-capped`);
});

test('R77.3: ct4d-rv anchors systolic TR jet & RV PISA flush on native tricuspidCentre while analytic TR stays exact', async () => {
  const ph = loadCaseById('pulmonary-hypertension-rv');
  const { heart, thorax, tables } = buildCaseModels(ph, REST_PATIENT);
  const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
  const sysPhase = (0.5 * tables.timings.ejectionStartS + 0.5 * tables.timings.ejectionEndS) / tables.rrS;
  const sysPose = computeHeartPose(heart, cycleStateAt(tables, sysPhase));

  // Analytic TR origin stays 100% identical to legacy trRegurgitantOriginX / tvCenter
  const analyticFlow = buildFlowParams(ph, heart, tables, thorax);
  const anOrig = trRegurgitantOrigin(analyticFlow, sysPose);
  assert.equal(anOrig.x, trRegurgitantOriginX(analyticFlow, sysPose));
  assert.equal(anOrig.y, analyticFlow.tvCenter.y);
  assert.equal(anOrig.annZ, analyticFlow.tvCenter.z + sysPose.tvZ);
  assert.equal(anOrig.z, analyticFlow.tvCenter.z + sysPose.tvZ + 0.3);

  // CT 4D PH anchors TR & RV PISA directly onto the native CT tricuspid valve plane
  const vol = await loadCt4dVolume(fsFetch, selectCt4dAssetId(heart.anatomy));
  const vh = volumeHeart(vol, heart, ed, { remodelLv: true });
  const ctFlow = buildFlowParams(ph, heart, tables, thorax, vh);
  const ctOrig = trRegurgitantOrigin(ctFlow, sysPose);
  const tc = vh.tricuspidCentre;
  assert.ok(Math.abs(ctOrig.x - (tc[0] - sysPose.swingX)) < 1e-9);
  assert.ok(Math.abs(ctOrig.y - tc[1]) < 1e-9);
  assert.ok(Math.abs(ctOrig.z - (tc[2] + (sysPose.tvZ - ed.tvZ))) < 1e-9);

  // Verify immediate RA jet velocity right across the CT TV leaflets + RV PISA convergence right on the RV side
  const cls = vh.classifier({ apparatus: sysPose, motion: { pose: sysPose, endDiastole: ed } });
  const q = makeSample();
  const fs = { vx: 0, vy: 0, vz: 0, dispersion: 0, mixingWidthMps: 0, present: 0 };

  let maxRaJetNearValve = 0;
  for (let dz = -0.55; dz <= -0.15; dz += 0.05) {
    const z = ctOrig.z + dz;
    if (cls(tc[0], tc[1], z, q) && q.structure === Structure.RaCavity) {
      fs.vx = fs.vy = fs.vz = fs.dispersion = fs.present = 0;
      sampleTrFlow(ctFlow, tables, sysPose, sysPhase, ctOrig.x, ctOrig.y, z, fs, undefined, Structure.RaCavity);
      if (fs.present) maxRaJetNearValve = Math.max(maxRaJetNearValve, Math.hypot(fs.vx, fs.vy, fs.vz));
    }
  }
  assert.ok(
    maxRaJetNearValve > 1.8,
    `CT4D PH TR jet must emerge immediately on RA side of CT TV (got ${maxRaJetNearValve.toFixed(2)} m/s)`,
  );

  let maxRvPisaNearValve = 0;
  for (let dz = 0.25; dz <= 0.85; dz += 0.1) {
    const z = ctOrig.z + dz;
    if (cls(tc[0], tc[1], z, q) && q.structure === Structure.RvCavity) {
      fs.vx = fs.vy = fs.vz = fs.dispersion = fs.present = 0;
      sampleTrFlow(ctFlow, tables, sysPose, sysPhase, ctOrig.x, ctOrig.y, z, fs, undefined, Structure.RvCavity);
      if (fs.present) maxRvPisaNearValve = Math.max(maxRvPisaNearValve, Math.hypot(fs.vx, fs.vy, fs.vz));
    }
  }
  assert.ok(
    maxRvPisaNearValve > 0.2,
    `CT4D PH RV PISA must converge directly on RV side of CT TV (got ${maxRvPisaNearValve.toFixed(2)} m/s)`,
  );
});
