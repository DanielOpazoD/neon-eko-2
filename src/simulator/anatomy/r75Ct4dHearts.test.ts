import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { ExperimentalLoaders } from '@/simulator/core/experimentalLoaders';
import { ANATOMY_LOAD_FAILED, isVolumeAnatomy, type SimInput } from '@/simulator/core/protocol';
import { interfaceEcho } from '@/simulator/renderer/acoustic/acoustics';
import { GLSL_VOLUME_HEART } from '@/simulator/renderer/gpu/glslVolumeHeart';
import { VOLUME_HEART_PROGRAM_KEY, volumeHeartGpu } from '@/simulator/renderer/gpu/volumeHeartGpu';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { CT4D_ASSET_IDS, CT4D_MANIFEST, selectCt4dAssetId } from './ct4dManifest';
import { computeHeartPose, type HeartPose } from './heartModel';
import { useSimStore } from '@/app/store';
import { START_PROBE } from '@/app/store/helpers';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { DEFAULT_SPECTRAL } from '@/simulator/doppler/spectral/spectrum';
import { DEFAULT_ACQUISITION } from '@/simulator/renderer/types';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { loadCt4dVolume, type AssetFetcher } from './roderoAsset';
import { makeSample, Structure, Tissue } from './tissue';
import { SECTORS, SLICE_CM, volumeHeart, type VolumeHeart } from './volumeHeart';

const fsFetch: AssetFetcher = async (path) =>
  Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer;

test('R75.1: all 4 real human CT hearts load cleanly with distinct morphometry and map all 11 clinical cases', async () => {
  const volumes = new Map<string, Awaited<ReturnType<typeof loadCt4dVolume>>>();
  const counts = new Map<string, Record<number, number>>();
  for (const id of CT4D_ASSET_IDS) {
    const vol = await loadCt4dVolume(fsFetch, id);
    volumes.set(id, vol);
    const c: Record<number, number> = {};
    for (let i = 0; i < vol.labels.length; i++) {
      const l = vol.labels[i]!;
      c[l] = (c[l] ?? 0) + 1;
    }
    counts.set(id, c);
    // Every human CT heart must carry all 4 main cavities + aortic root + all 4 valve planes
    assert.ok((c[31] ?? 0) > 80_000, `${id}: LV blood missing (${c[31]})`);
    assert.ok((c[32] ?? 0) > 80_000, `${id}: RV blood missing (${c[32]})`);
    assert.ok((c[33] ?? 0) > 40_000, `${id}: LA blood missing (${c[33]})`);
    assert.ok((c[34] ?? 0) > 40_000, `${id}: RA blood missing (${c[34]})`);
    assert.ok((c[35] ?? 0) > 10_000, `${id}: Ao root blood missing (${c[35]})`);
    for (const vTag of [7, 8, 9, 10]) {
      assert.ok((c[vTag] ?? 0) > 500, `${id}: valve tag ${vTag} missing (${c[vTag]})`);
    }
  }
  // Distinct human phenotypes: HFrEF severely dilated LV+LA, LVH thick LV myo, RV-overload high RV/LV ratio
  assert.ok((counts.get('ct4d-hfref')![31] ?? 0) > 200_000, 'Strocchi HFrEF LV EDV must exceed 200 mL');
  assert.ok((counts.get('ct4d-hfref')![33] ?? 0) > 120_000, 'Strocchi HFrEF LA volume must exceed 120 mL');
  assert.ok((counts.get('ct4d-lvh')![1] ?? 0) > 180_000, 'LVH CT LV myocardium mass must exceed 180 mL');
  const rvRatio = (counts.get('ct4d-rv')![32] ?? 0) / Math.max(1, counts.get('ct4d-rv')![31] ?? 0);
  assert.ok(rvRatio > 1.35, `RV-overload CT must have RV/LV > 1.35, got ${rvRatio.toFixed(2)}`);

  // Verify morphometric mapping across all 11 built-in cases
  const expected: Record<string, string> = {
    'normal-excellent-window': 'ct4d-normal',
    'inferior-rwma': 'ct4d-normal',
    'mvp-primary-mr': 'ct4d-normal',
    'aortic-regurgitation-severe': 'ct4d-normal',
    'mitral-stenosis-severe': 'ct4d-normal',
    'pericardial-effusion-tamponade': 'ct4d-normal',
    'hfref-severe-mr': 'ct4d-hfref',
    'hfpef-concentric-lvh': 'ct4d-lvh',
    'aortic-stenosis-severe': 'ct4d-lvh',
    'hocm-sam': 'ct4d-lvh',
    'pulmonary-hypertension-rv': 'ct4d-rv',
  };
  for (const [caseId, want] of Object.entries(expected)) {
    const c = loadCaseById(caseId);
    assert.equal(selectCt4dAssetId(c.anatomy), want, `${caseId} phenotype mapping`);
    assert.ok(CT4D_MANIFEST[want as keyof typeof CT4D_MANIFEST].licence === 'CC BY 4.0');
  }
  assert.equal(isVolumeAnatomy('ct4d'), true);
  assert.equal(isVolumeAnatomy('rodero'), true);
  assert.equal(isVolumeAnatomy('analytic'), false);
});

function countBoundaryNonZero(labels: Uint8Array, dims: readonly [number, number, number]): number {
  const [nx, ny, nz] = dims;
  let hits = 0;
  for (let k = 0; k < nz; k++) {
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        if (i === 0 || i === nx - 1 || j === 0 || j === ny - 1 || k === 0 || k === nz - 1) {
          if (labels[i + nx * (j + ny * k)] !== 0) hits++;
        }
      }
    }
  }
  return hits;
}

function makeTestSimInput(overrides: Partial<SimInput> = {}): SimInput {
  return {
    probe: { ...START_PROBE },
    patient: { ...REST_PATIENT },
    settings: { ...DEFAULT_ACQUISITION, depthCm: 16 },
    modality: '2d',
    frozen: false,
    cineOffset: 0,
    color: { ...DEFAULT_COLOR },
    spectral: { ...DEFAULT_SPECTRAL },
    cursorThetaRad: 0,
    gateDepthCm: 8,
    quality: 'low',
    display: { width: 640, height: 480 },
    rendererBackend: 'procedural',
    anatomy: 'ct4d',
    artifactOverrides: null,
    needSegments: false,
    needStructure: true,
    ...overrides,
  };
}

test('R75.2: HOCM calibrated asymmetric remodeling, AR eccentric dilation & PH fit preserve warps, papillary caliber & zero boundary clipping', async () => {
  const lvhVol = await loadCt4dVolume(fsFetch, 'ct4d-lvh');
  const hocm = buildCaseModels(loadCaseById('hocm-sam'), REST_PATIENT);
  const hocmEd = computeHeartPose(hocm.heart, cycleStateAt(hocm.tables, 0));
  const vhRaw = volumeHeart(lvhVol, hocm.heart, hocmEd, { remodelLv: false });
  const vhRemod = volumeHeart(lvhVol, hocm.heart, hocmEd, { remodelLv: true });
  const hocmGpu = vhRemod.gpu();
  assert.equal(
    countBoundaryNonZero(hocmGpu.labels, hocmGpu.dims),
    0,
    'Padded HOCM CT volume must have 0 non-zero voxels on grid boundaries',
  );

  // Calibrated HOCM asymmetric ratio: basal posterior wall trimmed vs thick anteroseptum
  const siPost = Math.round((0.14 * hocm.heart.lv.lengthCm) / SLICE_CM);
  const tiPost = (Math.floor(((-1.01 + Math.PI) / (2 * Math.PI)) * SECTORS) + SECTORS) % SECTORS;
  const rawPost = vhRaw.lvSlices.rEpi[siPost * SECTORS + tiPost]! - vhRaw.lvSlices.rEndo[siPost * SECTORS + tiPost]!;
  const remodPost =
    vhRemod.lvSlices.rEpi[siPost * SECTORS + tiPost]! - vhRemod.lvSlices.rEndo[siPost * SECTORS + tiPost]!;
  assert.ok(
    remodPost < rawPost - 0.12,
    `HOCM remodeling should trim basal posterior wall (raw=${rawPost.toFixed(2)} cm -> remod=${remodPost.toFixed(2)} cm)`,
  );
  assert.ok(vhRemod.aorticWarp(hocmEd) && vhRemod.mitralWarp(hocmEd) && vhRemod.pulmonaryWarp(hocmEd));
  assert.ok(vhRemod.crux().every(Number.isFinite));

  // Real SimulatorCore PLAX auto-measurement on HOCM TC 4D (both low and medium quality tiers)
  const hocmDef = loadCaseById('hocm-sam');
  for (const quality of ['low', 'medium'] as const) {
    const core = new SimulatorCore(hocmDef, makeTestSimInput({ anatomy: 'ct4d', quality }), {
      fetchAsset: fsFetch,
      createGpu: () => ({ renderer: null, reason: 'test-cpu' }),
    });
    await core.roderoReady();
    const plaxRes = await core.requestForDisplay({ kind: 'canonicalControl', viewId: 'plax' });
    assert.ok(plaxRes && plaxRes.kind === 'canonicalControl');
    core.setInput(makeTestSimInput({ anatomy: 'ct4d', quality, probe: plaxRes.control }));
    for (let i = 0; i < 42; i++) core.step(1 / 30);
    const auto = core.request({ kind: 'autoPlax' });
    assert.ok(auto && auto.kind === 'autoPlax' && auto.result.ok, `HOCM autoPlax failed at ${quality}`);
    const byId = new Map(auto.result.calipers.map((c) => [c.measurementId, c.valueCm]));
    const ivsd = byId.get('ivsd') ?? 0;
    const lvedd = byId.get('lv-edd') ?? 0;
    const lvpwd = byId.get('lvpwd') ?? 0;
    assert.ok(ivsd >= 1.85 && ivsd <= 2.35, `${quality} HOCM IVSd=${ivsd.toFixed(2)} cm out of [1.85, 2.35]`);
    assert.ok(lvedd >= 3.2 && lvedd <= 4.3, `${quality} HOCM LVEDD=${lvedd.toFixed(2)} cm out of [3.20, 4.30]`);
    assert.ok(lvpwd >= 0.92 && lvpwd <= 1.32, `${quality} HOCM LVPWd=${lvpwd.toFixed(2)} cm out of [0.92, 1.32]`);
    assert.ok(ivsd / lvpwd >= 1.55, `${quality} HOCM IVS/PW=${(ivsd / lvpwd).toFixed(2)} must be >= 1.55`);
    core.dispose();
  }

  // Severe AR eccentric LV cavity expansion: zero boundary clipping + papillary muscles (40) preserved untouched
  const normVol = await loadCt4dVolume(fsFetch, 'ct4d-normal');
  const ar = buildCaseModels(loadCaseById('aortic-regurgitation-severe'), REST_PATIENT);
  const arEd = computeHeartPose(ar.heart, cycleStateAt(ar.tables, 0));
  const arRaw = volumeHeart(normVol, ar.heart, arEd, { remodelLv: false });
  const arRemod = volumeHeart(normVol, ar.heart, arEd, { remodelLv: true });
  const arGpu = arRemod.gpu();
  assert.equal(
    countBoundaryNonZero(arGpu.labels, arGpu.dims),
    0,
    'Padded AR CT volume must have 0 non-zero voxels on grid boundaries',
  );
  let papRaw = 0;
  let papRemod = 0;
  for (const v of arRaw.gpu().labels) if (v === 40) papRaw++;
  for (const v of arGpu.labels) if (v === 40) papRemod++;
  assert.equal(papRemod, papRaw, `AR LV dilation must not inflate papillary muscles (raw=${papRaw}, remod=${papRemod})`);
  const arSi = Math.round((0.35 * ar.heart.lv.lengthCm) / SLICE_CM);
  let meanRawR = 0;
  let meanRemodR = 0;
  for (let t = 0; t < SECTORS; t++) {
    meanRawR += arRaw.lvSlices.rEndo[arSi * SECTORS + t]!;
    meanRemodR += arRemod.lvSlices.rEndo[arSi * SECTORS + t]!;
  }
  assert.ok(
    meanRemodR / SECTORS > meanRawR / SECTORS + 0.12,
    `Severe AR remodeling should dilate LV cavity (rawR=${(meanRawR / SECTORS).toFixed(2)} -> remodR=${(meanRemodR / SECTORS).toFixed(2)})`,
  );
  assert.ok(arRemod.aorticWarp(arEd) && arRemod.mitralWarp(arEd));

  // PH RV-overload padded volume must also have zero boundary clipping
  const rvVol = await loadCt4dVolume(fsFetch, 'ct4d-rv');
  const ph = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT);
  const phEd = computeHeartPose(ph.heart, cycleStateAt(ph.tables, 0));
  const phRemod = volumeHeart(rvVol, ph.heart, phEd, { remodelLv: true });
  const phGpu = phRemod.gpu();
  assert.equal(
    countBoundaryNonZero(phGpu.labels, phGpu.dims),
    0,
    'Padded PH CT volume must have 0 non-zero voxels on grid boundaries',
  );
});

test('R75.3: inferior-rwma 4D regional mechanics arrest akinetic inferior thickening (<=20% of remote) with exact ED closure', async () => {
  const normVol = await loadCt4dVolume(fsFetch, 'ct4d-normal');
  const inf = buildCaseModels(loadCaseById('inferior-rwma'), REST_PATIENT);
  const ed = computeHeartPose(inf.heart, cycleStateAt(inf.tables, 0));
  const es = computeHeartPose(inf.heart, cycleStateAt(inf.tables, inf.tables.timings.ejectionEndS / inf.tables.rrS));
  const vh = volumeHeart(normVol, inf.heart, ed, { remodelLv: true, regionalMotion: true });

  // Exact cycle closure at ED (phase 0)
  const backEd = vh.toReference(ed, ed);
  const ref = { x: 0, y: 0, z: 0, twist: 0 };
  backEd(1.2, -1.8, 3.5, ref);
  assert.ok(Math.hypot(ref.x - 1.2, ref.y + 1.8, ref.z - 3.5) < 1e-4, 'ED cycle closure must be exact');

  // Measure mid-LV endocardial & epicardial wall thickness at ES by finding where backward map hits ED rEndo / rEpi
  const zMid = 0.42 * inf.heart.lv.lengthCm;
  const si = Math.round(zMid / SLICE_CM);
  const cx = vh.lvSlices.cx[si]!;
  const cy = vh.lvSlices.cy[si]!;
  const backEs = vh.toReference(es, ed);

  const measureWallThickeningPct = (angle: number): { thickeningPct: number; endoExcursionCm: number } => {
    const ti = (Math.floor(((angle + Math.PI) / (2 * Math.PI)) * SECTORS) + SECTORS) % SECTORS;
    const rEndoEd = vh.lvSlices.rEndo[si * SECTORS + ti]!;
    const rEpiEd = vh.lvSlices.rEpi[si * SECTORS + ti]!;
    const thickEd = rEpiEd - rEndoEd;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    // Invert radial position r_now where radial distance of backEs(cx+r*cos, cy+r*sin, zMid) equals targetR
    const findRadius = (targetR: number): number => {
      let lo = 0.2;
      let hi = 5.5;
      for (let it = 0; it < 28; it++) {
        const mid = 0.5 * (lo + hi);
        backEs(cx + mid * cosA, cy + mid * sinA, zMid, ref);
        const rRef = Math.hypot(ref.x - cx, ref.y - cy);
        if (rRef < targetR) lo = mid;
        else hi = mid;
      }
      return 0.5 * (lo + hi);
    };
    const rEndoEs = findRadius(rEndoEd);
    const rEpiEs = findRadius(rEpiEd);
    const thickEs = rEpiEs - rEndoEs;
    return {
      thickeningPct: ((thickEs - thickEd) / thickEd) * 100,
      endoExcursionCm: rEndoEd - rEndoEs,
    };
  };

  // Inferior akinetic wall (seg 10, angle = -PI/2) vs remote healthy anterior wall (seg 7, angle = +PI/2)
  const infWall = measureWallThickeningPct(-Math.PI / 2);
  const antWall = measureWallThickeningPct(Math.PI / 2);
  assert.ok(
    antWall.thickeningPct > 20,
    `Remote healthy anterior wall must thicken robustly at ES (got ${antWall.thickeningPct.toFixed(1)}%)`,
  );
  assert.ok(
    infWall.thickeningPct <= 0.2 * antWall.thickeningPct,
    `Akinetic inferior thickening (${infWall.thickeningPct.toFixed(1)}%) must be <= 20% of remote (${antWall.thickeningPct.toFixed(1)}%)`,
  );
  assert.ok(
    infWall.endoExcursionCm <= 0.22 * antWall.endoExcursionCm,
    `Akinetic inferior inward excursion (${infWall.endoExcursionCm.toFixed(2)} cm) must be strongly reduced vs remote (${antWall.endoExcursionCm.toFixed(2)} cm)`,
  );

  // Dyskinesia (negative segment motion mLoc < 0) must stay continuous and strictly finite (0 NaNs)
  const dyskCase = structuredClone(loadCaseById('inferior-rwma'));
  dyskCase.anatomy.wallMotion = [
    ...dyskCase.anatomy.wallMotion.filter((w) => w.segment !== 10),
    { segment: 10, amplitude: -0.5, delayPhase: 0.04, score: 4 },
  ];
  const dysk = buildCaseModels(dyskCase, REST_PATIENT);
  const dyskEd = computeHeartPose(dysk.heart, cycleStateAt(dysk.tables, 0));
  const dyskEs = computeHeartPose(dysk.heart, cycleStateAt(dysk.tables, dysk.tables.timings.ejectionEndS / dysk.tables.rrS));
  const dyskVh = volumeHeart(normVol, dysk.heart, dyskEd, { remodelLv: true, regionalMotion: true });
  const dyskBack = dyskVh.toReference(dyskEs, dyskEd);
  for (let r = 0.05; r <= 3.8; r += 0.15) {
    dyskBack(cx, cy - r, zMid, ref);
    assert.ok(
      Number.isFinite(ref.x) && Number.isFinite(ref.y) && Number.isFinite(ref.z) && Number.isFinite(ref.twist),
      `Dyskinetic backward map must stay finite at r=${r.toFixed(2)} cm`,
    );
  }

  // Confirm GLSL_VOLUME_HEART mirrors regional alphaLoc (including dyskinesia clamp), lzLoc, volOcta sentinel & sub-voxel dIfMm
  assert.match(GLSL_VOLUME_HEART, /uniform vec2 uVolRegional;/);
  assert.match(GLSL_VOLUME_HEART, /uniform int uVolSubVoxelSdf;/);
  assert.match(GLSL_VOLUME_HEART, /alphaLoc = clamp\(uVolAlpha \* mLoc \* uVolRegional\.x, -0\.35, 0\.90\);/);
  assert.match(GLSL_VOLUME_HEART, /lzLoc = max\(0\.55, 1\.0 \+ \(lz - 1\.0\) \* \(1\.0 - uVolRegional\.y \+ uVolRegional\.y \* mLoc\)\);/);
  assert.match(GLSL_VOLUME_HEART, /\(leafletInterior \|\| alphaLoc < 0\.0\)/);
  assert.match(GLSL_VOLUME_HEART, /if \(abs\(e\.x\) \+ abs\(e\.y\) > 1\.5\) return vec3\(0\.0\);/);
  assert.match(GLSL_VOLUME_HEART, /dIfMm = max\(0\.0, dIfMm \+ fade \* \(dIfMm <= uVolVox \? -uVolVox \* proj : uVolVox \* proj\)\);/);
  assert.match(GLSL_VOLUME_HEART, /uniform float uVolSwingX;/);
  assert.match(GLSL_VOLUME_HEART, /uniform int uVolTvOn;/);
});

test('R75.4: sub-voxel dSpec recovers HIGH-tier and Write-Zoom specular energy from legacy collapse', async () => {
  const normVol = await loadCt4dVolume(fsFetch, 'ct4d-normal');
  const norm = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const ed = computeHeartPose(norm.heart, cycleStateAt(norm.tables, 0));
  const vhOld = volumeHeart(normVol, norm.heart, ed, { subVoxelSdf: false });
  const vhNew = volumeHeart(normVol, norm.heart, ed, { subVoxelSdf: true });
  const clsOld = vhOld.classifier({ apparatus: ed, motion: { pose: ed, endDiastole: ed } });
  const clsNew = vhNew.classifier({ apparatus: ed, motion: { pose: ed, endDiastole: ed } });
  const q = makeSample();

  const meanSpecular = (cls: ReturnType<VolumeHeart['classifier']>, dr: number): number => {
    let sum = 0;
    let count = 0;
    for (let z = 1.5; z <= 6.5; z += 0.35) {
      for (let y = -3.8; y <= 3.8; y += 0.11) {
        for (let x = -3.8; x <= 3.8; x += 0.11) {
          if (cls(x, y, z, q) && q.tissue === Tissue.Myocardium) {
            // Normal-to-oblique incidence test (nd = 0.8)
            sum += interfaceEcho(Math.abs(q.sdf), 0.8, dr);
            count++;
          }
        }
      }
    }
    return count > 0 ? sum / count : 0;
  };

  const oldHigh = meanSpecular(clsOld, 0.05);
  const newHigh = meanSpecular(clsNew, 0.05);
  const newMed = meanSpecular(clsNew, 0.0714);
  const newZoom = meanSpecular(clsNew, 0.036);
  assert.ok(
    newHigh > oldHigh * 2.5 && newHigh > 0.01,
    `HIGH-tier specular must recover dramatically with sub-voxel dSpec (old=${oldHigh.toFixed(5)} -> new=${newHigh.toFixed(5)})`,
  );
  assert.ok(
    newZoom > 0.005,
    `2x Write-Zoom (dr=0.036 cm) must retain non-zero specular borders (got ${newZoom.toFixed(5)})`,
  );
  const ratio = newHigh / Math.max(1e-8, newMed);
  assert.ok(
    ratio >= 0.55 && ratio <= 1.25,
    `HIGH/MEDIUM specular energy ratio must stay balanced (got ${ratio.toFixed(3)})`,
  );
});

test('R75.5: volumeHeartGpu shares fixed programKey and disposes 100% of textures across 100 heart switches', () => {
  let created = 0;
  let deleted = 0;
  const live = new Set<object>();
  const gl = {
    TEXTURE_3D: 1,
    TEXTURE_2D: 2,
    TEXTURE_MIN_FILTER: 3,
    TEXTURE_MAG_FILTER: 4,
    NEAREST: 5,
    UNPACK_ALIGNMENT: 6,
    R8UI: 7,
    RED_INTEGER: 8,
    UNSIGNED_BYTE: 9,
    RGBA16F: 10,
    RGBA: 11,
    FLOAT: 12,
    R32F: 13,
    RED: 14,
    createTexture: () => {
      created++;
      const t = { id: created };
      live.add(t);
      return t;
    },
    isTexture: (t: object) => live.has(t),
    deleteTexture: (t: object) => {
      if (live.delete(t)) deleted++;
    },
    isContextLost: () => false,
    bindTexture: () => {},
    texParameteri: () => {},
    pixelStorei: () => {},
    texImage3D: () => {},
    texImage2D: () => {},
  } as unknown as WebGL2RenderingContext;

  const stubVh = {
    gpu: () => ({
      dims: [2, 2, 2],
      labels: new Uint8Array(8),
      fields: new Float32Array(32),
      slices: new Float32Array(77),
      nSlices: 1,
    }),
  } as unknown as VolumeHeart;

  const programKeys = new Set<string>();
  const assetKeys = new Set<string>();
  for (let i = 0; i < 100; i++) {
    const gpu = volumeHeartGpu(stubVh, {} as HeartPose);
    programKeys.add(gpu.programKey ?? gpu.key);
    assetKeys.add(gpu.key);
    gpu.upload(gl);
    assert.equal(live.size, 3, 'exactly 3 textures (label, field, slices) resident per heart');
    gpu.dispose?.(gl);
    assert.equal(live.size, 0, 'dispose must free every WebGL texture immediately');
  }
  assert.equal(programKeys.size, 1, 'all 100 hearts must share ONE fixed shader programKey');
  assert.equal([...programKeys][0], VOLUME_HEART_PROGRAM_KEY);
  assert.equal(assetKeys.size, 100, 'each bound heart keeps a distinct asset instance key');
  assert.equal(created, 300);
  assert.equal(deleted, 300);
});

test('R75.6: ExperimentalLoaders lazy-loads phenotype-matched TC 4D hearts and reports clinical labels', async () => {
  let loadedCalls = 0;
  const loaders = new ExperimentalLoaders(fsFetch, () => {
    loadedCalls++;
  });
  const hfref = buildCaseModels(loadCaseById('hfref-severe-mr'), REST_PATIENT);
  assert.equal(loaders.anatomyStatus('analytic', false), 'analítica');
  await loaders.roderoReady('ct4d', hfref.heart, hfref.tables, hfref.thorax);
  const boundHf = loaders.roderoHeart('ct4d', hfref.heart, hfref.tables, hfref.thorax);
  assert.ok(boundHf, 'ct4d HFrEF heart must bind after roderoReady');
  assert.equal(boundHf.assetKey, 'ct4d-hfref');
  assert.equal(loaders.anatomyStatus('ct4d', false), 'TC 4D · Dilatado (GPU)');
  assert.ok(loadedCalls >= 1);

  const ph = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT);
  await loaders.roderoReady('ct4d', ph.heart, ph.tables, ph.thorax);
  const boundPh = loaders.roderoHeart('ct4d', ph.heart, ph.tables, ph.thorax);
  assert.ok(boundPh);
  assert.equal(boundPh.assetKey, 'ct4d-rv');
  assert.equal(loaders.anatomyStatus('ct4d', true), 'TC 4D · Sobrecarga VD (CPU)');
});

test('R75.7: adversarial regressions (exam anatomy lock, stale async fetch guard, cine/Color reset, fetch retry, null-normal sentinel & pure legacy Rodero)', async () => {
  // 1) Exam mode pins anatomy strictly to 'analytic' and rejects setAnatomy('ct4d') / ('rodero')
  const prevState = { mode: useSimStore.getState().mode, anatomy: useSimStore.getState().anatomy };
  try {
    useSimStore.getState().setMode('sandbox');
    useSimStore.getState().setAnatomy('ct4d');
    assert.equal(useSimStore.getState().anatomy, 'ct4d');
    useSimStore.getState().setMode('exam');
    assert.equal(useSimStore.getState().anatomy, 'analytic', 'Entering exam mode must pin anatomy to analytic');
    useSimStore.getState().setAnatomy('ct4d');
    assert.equal(useSimStore.getState().anatomy, 'analytic', 'setAnatomy(ct4d) must be blocked in exam mode');
    useSimStore.getState().setAnatomy('rodero');
    assert.equal(useSimStore.getState().anatomy, 'analytic', 'setAnatomy(rodero) must be blocked in exam mode');
  } finally {
    useSimStore.getState().setMode(prevState.mode);
    useSimStore.getState().setAnatomy(prevState.anatomy);
  }

  // 2a) Stale CT fetch resolving AFTER user switched back to 'analytic' PW must NOT reset live PW strip
  let releaseStale!: () => void;
  const staleGate = new Promise<void>((r) => {
    releaseStale = r;
  });
  const normDef = loadCaseById('normal-excellent-window');
  const staleCore = new SimulatorCore(normDef, makeTestSimInput({ anatomy: 'ct4d', modality: '2d' }), {
    fetchAsset: async (path) => {
      await staleGate;
      return fsFetch(path);
    },
    createGpu: () => ({ renderer: null, reason: 'test-cpu' }),
  });
  const provOut = staleCore.step(1 / 30);
  assert.ok(provOut);
  assert.equal(provOut.stats.anatomy, 'TC 4D (cargando…)');
  assert.equal(provOut.acquisition?.anatomy, 'analytic');
  // Switch back to analytic + PW before the CT fetch completes
  staleCore.setInput(makeTestSimInput({ anatomy: 'analytic', modality: 'pw' }));
  let pwOut = staleCore.step(1 / 30);
  for (let i = 0; i < 6 && (!pwOut || pwOut.strip.kind !== 'spectral'); i++) pwOut = staleCore.step(1 / 30);
  assert.ok(pwOut && pwOut.strip.kind === 'spectral');
  const pwAcqIdBefore = pwOut.strip.acquisitionId;
  assert.ok(pwAcqIdBefore !== undefined && pwAcqIdBefore > 0);
  // Now resolve the stale CT download: it must cache silently without restarting the live analytic PW strip!
  releaseStale();
  await new Promise((r) => setTimeout(r, 80));
  const pwOutAfter = staleCore.step(1 / 30);
  assert.ok(pwOutAfter);
  assert.equal(pwOutAfter.strip.acquisitionId, pwAcqIdBefore, 'Stale CT arrival must not reset live analytic PW strip');
  staleCore.dispose();

  // 2b) Active CT arrival while staying on 'ct4d' clears provisional analytic cine and switches anatomy to 'ct4d'
  let releaseLive!: () => void;
  const liveGate = new Promise<void>((r) => {
    releaseLive = r;
  });
  const liveCore = new SimulatorCore(normDef, makeTestSimInput({ anatomy: 'ct4d', modality: '2d' }), {
    fetchAsset: async (path) => {
      await liveGate;
      return fsFetch(path);
    },
    createGpu: () => ({ renderer: null, reason: 'test-cpu' }),
  });
  liveCore.step(1 / 30);
  const prov2 = liveCore.step(1 / 30);
  assert.ok(prov2 && prov2.cineLength >= 2, 'Provisional analytic frames accumulate before CT arrives');
  releaseLive();
  await liveCore.roderoReady();
  const ctOut = liveCore.step(1 / 30);
  assert.ok(ctOut);
  assert.equal(ctOut.acquisition?.anatomy, 'ct4d');
  assert.equal(ctOut.cineLength, 1, 'Provisional analytic cine must be cleared on CT arrival');
  assert.ok(String(ctOut.stats.anatomy).includes('TC 4D · Sano'), `unexpected status: ${ctOut.stats.anatomy}`);
  liveCore.dispose();

  // 2c) Transient fetch failure must NOT stay sticky: retry succeeds cleanly in ExperimentalLoaders
  let attempts = 0;
  const retryLoaders = new ExperimentalLoaders(
    async (p) => {
      attempts++;
      if (attempts === 1) throw new Error('network-blip');
      return fsFetch(p);
    },
    () => {},
  );
  const normModels = buildCaseModels(normDef, REST_PATIENT);
  await retryLoaders.roderoReady('ct4d', normModels.heart, normModels.tables, normModels.thorax);
  assert.ok(retryLoaders.anatomyStatus('ct4d', true).startsWith(ANATOMY_LOAD_FAILED));
  await retryLoaders.roderoReady('ct4d', normModels.heart, normModels.tables, normModels.thorax);
  assert.ok(retryLoaders.roderoHeart('ct4d', normModels.heart, normModels.tables, normModels.thorax));
  assert.equal(retryLoaders.anatomyStatus('ct4d', true), 'TC 4D · Sano (CPU)');

  // 3) Null-normal sentinel (2, 2) encoded for zero-gradient voxels & legacy 'rodero' stays pure unpadded
  const rodLoaders = new ExperimentalLoaders(fsFetch, () => {});
  await rodLoaders.roderoReady('rodero', normModels.heart, normModels.tables, normModels.thorax);
  const legacyBound = rodLoaders.roderoHeart('rodero', normModels.heart, normModels.tables, normModels.thorax);
  assert.ok(legacyBound);
  assert.equal(legacyBound.assetKey, 'rodero-mean');
  assert.deepEqual(legacyBound.vh.gpu().dims, [141, 120, 137], 'Legacy rodero must stay unpadded (141x120x137)');
  const fields = legacyBound.vh.gpu().fields;
  let sentinelCount = 0;
  for (let i = 0; i < fields.length; i += 4) {
    if (fields[i + 2] === 2 && fields[i + 3] === 2) sentinelCount++;
  }
  assert.ok(sentinelCount > 0, 'Zero-gradient voxels must encode octahedral null-normal sentinel (2, 2)');
});
