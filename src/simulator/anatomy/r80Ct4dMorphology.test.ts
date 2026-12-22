import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { GLSL_VOLUME_HEART } from '@/simulator/renderer/gpu/glslVolumeHeart';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { selectCt4dAssetId } from './ct4dManifest';
import { computeHeartPose } from './heartModel';
import { loadCt4dVolume, type AssetFetcher } from './roderoAsset';
import { makeSample, Structure } from './tissue';
import { FAT, SECTORS, SLICE_CM, volumeHeart } from './volumeHeart';

const fsFetch: AssetFetcher = async (path) =>
  Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer;

describe('R80 Wave A · TC 4D watertight atria, IAS integrity, valve warps, AR septum/papillaries & tamponade swing', () => {
  it('guarantees zero 26-connected LA/RA wall leaks and zero IAS holes across diverse clinical phenotypes', async () => {
    const cases = [
      'normal-excellent-window',
      'hfref-severe-mr',
      'hocm-sam',
      'pulmonary-hypertension-rv',
      'mitral-stenosis-severe',
      'pericardial-effusion-tamponade',
    ] as const;

    for (const cid of cases) {
      const def = loadCaseById(cid);
      const { heart, tables } = buildCaseModels(def, REST_PATIENT);
      const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
      const vol = await loadCt4dVolume(fsFetch, selectCt4dAssetId(heart.anatomy));
      const vh = volumeHeart(vol, heart, ed, { remodelLv: true });
      const { labels, dims } = vh.gpu();
      const [nx, ny, nz] = dims;
      const sz = nx * ny;
      const faces = [-1, 1, -nx, nx, -sz, sz];
      const nbr26: number[] = [];
      for (let dz = -1; dz <= 1; dz++)
        for (let dy = -1; dy <= 1; dy++)
          for (let dx = -1; dx <= 1; dx++)
            if (dx || dy || dz) nbr26.push(dx + dy * nx + dz * sz);

      let laOpen26 = 0;
      let raOpen26 = 0;
      let iasHoles = 0;
      for (let k = 1; k < nz - 1; k++) {
        for (let j = 1; j < ny - 1; j++) {
          const row = k * sz + j * nx;
          for (let i = 1; i < nx - 1; i++) {
            const v = row + i;
            const l = labels[v]!;
            if (l !== 33 && l !== 34) continue;
            const other = l === 33 ? 34 : 33;
            if (faces.some((o) => labels[v + o] === other)) iasHoles++;
            if (nbr26.some((o) => labels[v + o] === 0 || labels[v + o] === FAT)) {
              if (l === 33) laOpen26++;
              else raOpen26++;
            }
          }
        }
      }
      assert.equal(laOpen26, 0, `${cid}: LA blood has ${laOpen26} 26-conn air/fat leaks`);
      assert.equal(raOpen26, 0, `${cid}: RA blood has ${raOpen26} 26-conn air/fat leaks`);
      assert.equal(iasHoles, 0, `${cid}: IAS has ${iasHoles} direct 33<->34 hole voxels`);
    }
  });

  it('centers mitralWarp on CT annulus, registers tricuspidWarp onto CT ring, and preserves AR septum & papillary attachment', async () => {
    // 1. Mitral & Tricuspid warps on normal TC 4D
    const norm = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
    const normEd = computeHeartPose(norm.heart, cycleStateAt(norm.tables, 0));
    const normEs = computeHeartPose(norm.heart, cycleStateAt(norm.tables, 0.36));
    const normVol = await loadCt4dVolume(fsFetch, 'ct4d-normal');
    const vh = volumeHeart(normVol, norm.heart, normEd, { remodelLv: true });

    const mw = vh.mitralWarp(normEs);
    assert.ok(mw, 'mitralWarp must be active');
    let maxSc = 0;
    for (let t = 0; t < 36; t++) {
      const rR = mw.sectors[4 * t]!;
      const rA = mw.sectors[4 * t + 2]!;
      maxSc = Math.max(maxSc, rA / rR);
    }
    assert.ok(maxSc < 2.2, `Centered mitralWarp radial ratio must stay < 2.2 (got ${maxSc.toFixed(2)})`);

    const tw = vh.tricuspidWarp(normEs);
    assert.ok(tw, 'tricuspidWarp must be active on remodeled TC 4D');
    // Rim-measured tricuspid annulus must match analytic TV radius cleanly (scale near 1.0, never saturated at 1.38)
    assert.ok(tw.scale >= 0.72 && tw.scale <= 1.15, `tricuspidWarp scale should reflect true rim radius: ${tw.scale.toFixed(3)}`);

    // Verify tricuspid leaflets render directly at the CT tricuspid ring (zero detachment!)
    const clsEs = vh.classifier({ apparatus: normEs, motion: { pose: normEs, endDiastole: normEd } });
    const q = makeSample();
    const tc = tw.ctCentre;
    const tvZNow = tc[2] + (normEs.tvZ - normEd.tvZ);
    let tvHits = 0;
    for (let dx = -1.2; dx <= 1.2; dx += 0.2) {
      for (let dy = -1.2; dy <= 1.2; dy += 0.2) {
        for (let dz = -0.3; dz <= 0.9; dz += 0.15) {
          if (clsEs(tc[0] + dx, tc[1] + dy, tvZNow + dz, q) && q.structure === Structure.TricuspidValve) {
            tvHits++;
          }
        }
      }
    }
    assert.ok(tvHits >= 12, `Tricuspid leaflets must sit directly at CT tricuspid ring (got ${tvHits} hits)`);

    // 2. Severe AR preserves anteroseptal wall thickness & papillary muscle wall attachment
    const ar = buildCaseModels(loadCaseById('aortic-regurgitation-severe'), REST_PATIENT);
    const arEd = computeHeartPose(ar.heart, cycleStateAt(ar.tables, 0));
    const arVh = volumeHeart(normVol, ar.heart, arEd, { remodelLv: true });
    const siMid = Math.round((0.32 * ar.heart.lv.lengthCm) / SLICE_CM);
    const tiSept = (Math.floor(((2.4 + Math.PI) / (2 * Math.PI)) * SECTORS) + SECTORS) % SECTORS;
    const septThick =
      arVh.lvSlices.rEpi[siMid * SECTORS + tiSept]! - arVh.lvSlices.rEndo[siMid * SECTORS + tiSept]!;
    assert.ok(septThick >= 0.78, `AR remodeling must not crush anteroseptum (got ${septThick.toFixed(2)} cm)`);

    const { labels, dims } = arVh.gpu();
    const [nx, ny, nz] = dims;
    const sz = nx * ny;
    let papTouchingWall = 0;
    for (let k = 1; k < nz - 1; k++) {
      for (let j = 1; j < ny - 1; j++) {
        const row = k * sz + j * nx;
        for (let i = 1; i < nx - 1; i++) {
          const v = row + i;
          if (labels[v] !== 40) continue;
          if (
            labels[v - 1] === 1 || labels[v + 1] === 1 ||
            labels[v - nx] === 1 || labels[v + nx] === 1 ||
            labels[v - sz] === 1 || labels[v + sz] === 1
          ) {
            papTouchingWall++;
          }
        }
      }
    }
    assert.ok(papTouchingWall >= 25, `AR LV papillary muscles must stay rooted in LV wall (got ${papTouchingWall} wall contacts)`);
  });

  it('swings the TC 4D heart coherently in Tamponade while keeping all valves registered and GLSL mirrored', async () => {
    const tamp = buildCaseModels(loadCaseById('pericardial-effusion-tamponade'), REST_PATIENT);
    const ed = computeHeartPose(tamp.heart, cycleStateAt(tamp.tables, 0));
    const peakSwingPose = computeHeartPose(tamp.heart, cycleStateAt(tamp.tables, 0.25));
    assert.ok(Math.abs(peakSwingPose.swingX) > 0.15, `Expected tamponade swingX, got ${peakSwingPose.swingX}`);

    const normVol = await loadCt4dVolume(fsFetch, 'ct4d-normal');
    const vh = volumeHeart(normVol, tamp.heart, ed, { remodelLv: true });
    const mp = vh.motionParams(peakSwingPose, ed);
    assert.equal(mp.swingX, peakSwingPose.swingX);

    // Pulmonary & aortic valve cusps must remain visible inside the swinging CT roots at peak swing!
    const pw = vh.pulmonaryWarp(peakSwingPose);
    const aw = vh.aorticWarp(peakSwingPose);
    assert.ok(pw && aw, 'pulmonaryWarp and aorticWarp must exist');
    const cls = vh.classifier({ apparatus: peakSwingPose, motion: { pose: peakSwingPose, endDiastole: ed } });
    const q = makeSample();
    const scanBox = (centre: readonly [number, number, number], zShift: number, want: Structure) => {
      let hits = 0;
      for (let dx = -1.5; dx <= 1.5; dx += 0.15) {
        for (let dy = -1.5; dy <= 1.5; dy += 0.15) {
          for (let dz = -1.5; dz <= 1.5; dz += 0.15) {
            if (
              cls(centre[0] + peakSwingPose.swingX + dx, centre[1] + dy, centre[2] + zShift + dz, q) &&
              q.structure === want
            ) {
              hits++;
            }
          }
        }
      }
      return hits;
    };
    const pvHits = scanBox(pw.centre, peakSwingPose.pvZ, Structure.PulmonaryValve);
    assert.ok(pvHits >= 15, `Tamponade peak swing must keep PV cusps registered in trunk (got ${pvHits} hits)`);
    const avHits = scanBox(aw.centre, peakSwingPose.zAnn * 0.85, Structure.AorticValve);
    assert.ok(avHits >= 60, `Tamponade peak swing must keep AV cusps registered in root (got ${avHits} hits)`);

    // mitralImagingPoint must invert mitralWarp cleanly without double-adding swingX
    const mv = peakSwingPose.valves.mitral;
    const analyticMvSwung: [number, number, number] = [mv.cx + peakSwingPose.swingX, mv.cy, mv.cz];
    const imgPt = vh.mitralImagingPoint(peakSwingPose, analyticMvSwung);
    const mw = vh.mitralWarp(peakSwingPose);
    assert.ok(mw, 'mitralWarp must exist in tamponade');
    assert.ok(
      Math.abs(imgPt[0] - (mw.centre[0] + peakSwingPose.swingX)) < 0.35,
      `mitralImagingPoint x=${imgPt[0].toFixed(2)} drifted from swinging CT ring ${(mw.centre[0] + peakSwingPose.swingX).toFixed(2)}`,
    );

    // GLSL mirrors exact uniforms for tamponade swing and tricuspid warp
    assert.match(GLSL_VOLUME_HEART, /uniform float uVolSwingX;/);
    assert.match(GLSL_VOLUME_HEART, /uniform int uVolTvOn;/);
    assert.match(GLSL_VOLUME_HEART, /vec3 volTricuspidWarp\(vec3 r, vec3 h\)/);
  });
});
