import assert from 'node:assert/strict';
import { test } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { fastAtan2 } from '@/core/noise';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose, heartAnchors, type HeartPose } from '@/simulator/anatomy/heartModel';
import { LV_CUFF_CM, longitudinalLag, myocardialZ, tetherShare } from '@/simulator/anatomy/basalMotion';
import { mitralHingeZ } from '@/simulator/anatomy/mitralValve';
import { skirtOffset } from '@/simulator/anatomy/valveSkirt';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { annularKinematics, materialSpline } from '@/simulator/cardiac-cycle/materialMotion';
import {
  prepareClutterContext, sampleClutterAxialVelocity, sampleTissueVelocity,
} from '../flow-primitives/tissueClutterVelocity';
import './r125TdiGates.checks';
import './r125TdiSpectrum.checks';
import './r125TdiAcceleration.checks';
import './r125TdiShape.checks';

const toleranceCm = 0.002;

test('30A · low-curvature material motion keeps its Hermite tangent over the full bin', () => {
  // One second between centres. A linear middle section would miss the
  // curvature of x(u) = 0.99u + 0.01u² even though both knots agree.
  const x = Float64Array.of(0, 1), v = Float64Array.of(0.99, 1.01);
  for (let i = 0; i <= 32; i++) {
    const u = i / 32;
    const sample = materialSpline(x, v, 2, (u + 0.5) / 2, true);
    assert.ok(Math.abs(sample.position - u * (0.99 + 0.01 * u)) < 1e-12);
    assert.ok(Math.abs(sample.rate - (0.99 + 0.02 * u)) < 1e-12);
  }
});

for (const { id } of listCases()) test(`30A · ${id} · projected MAPSE/TAPSE, basal muscle and Color clutter`, t => {
  const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
  const pose = (p: number) => computeHeartPose(heart, cycleStateAt(tables, p));
  const a = heartAnchors(heart), length = heart.lv.lengthCm;
  // Reconstruct the moving hinge endpoints from B/M geometry alone. The
  // commissural axis is perpendicular to the D ring's curtain normal. Add
  // swing back before projecting onto the stationary transducer beam.
  function points(hp: HeartPose) {
    const { mitral: mv, tv } = hp.valves;
    const b = hp.basal!;
    const hinges = [-1, 1].map(sign => {
      const x = mv.cx + sign * mv.R * mv.uy, y = mv.cy - sign * mv.R * mv.ux;
      return { x: x + hp.swingX, y, z: mitralHingeZ(x, y, mv), kind: Structure.MitralAnnulus };
    });
    const tricuspid = {
      x: tv.cx - tv.R + hp.swingX, y: tv.cy, z: tv.cz + skirtOffset(tv, Math.PI),
      kind: Structure.TricuspidAnnulus,
    };
    // Also test the muscle seen by the spectral sampler. Follow the same
    // material label 2 mm from each insertion, including the scar and iso
    // components. A fixed spatial gate is tested separately in 30B.
    const muscle = [0, 1].map(lat => {
      const x = a.mvCenter.x + (2 * lat - 1) * a.mvR, y = a.mvCenter.y;
      const share = tetherShare(heart, fastAtan2(y, x), 0, lat, b.septal, b.lateral);
      const base = (b.lv + lat * b.delta) * share + longitudinalLag(b, fastAtan2(y, x), 0, lat);
      const z = base + 0.2;
      assert.ok(Math.abs(myocardialZ(z, 0, length, base, LV_CUFF_CM) - 0.2) < 1e-10);
      return { x: x + hp.swingX, y, z, kind: lat ? Structure.LvWallLateral : Structure.LvWallSeptal };
    });
    return [...hinges, tricuspid, ...muscle,
      { ...tricuspid, z: a.tvCenter.z + b.rv + 0.2, kind: Structure.RvWall }];
  }

  const ed = points(pose(0));
  const es = tables.timings.ejectionEndS / tables.rrS;
  const closed = points(pose(es));
  const beams = ed.map(({ x, y, z }, j) => {
    const dz = z - length - 2;
    const r = Math.hypot(x, y, dz), end = closed[j]!;
    const excursion = -(x * (end.x - x) + y * (end.y - y) + dz * (end.z - z)) / r;
    return { dx: x / r, dy: y / r, dz: dz / r, excursion, net: 0 };
  });
  // The mitral plane follows the valve, the two fibres trace their own
  // excursions. Reference those distances to the case, independently of TDI.
  const { mapseCm, ePrimeLateralCmps, ePrimeSeptalCmps } = heart.physiology;
  if (!heart.regionalMeanFrac) {
    assert.ok(Math.abs(closed[3]!.z - ed[3]!.z - mapseCm) < 1e-10);
    assert.ok(Math.abs(closed[4]!.z - ed[4]!.z - mapseCm * ePrimeLateralCmps / ePrimeSeptalCmps) < 1e-10);
  }
  const worst = { systole: 0, diastole: 0, beat: 0 };
  const net3d = beams.map(() => ({ x: 0, y: 0, z: 0 }));
  for (const [start, end, sign] of [[0, es, 1], [es, 1, -1]] as const) {
    const integral = new Float64Array(beams.length);
    const displacement = beams.map(() => ({ x: 0, y: 0, z: 0 }));
    const dp = (end - start) / 256;
    for (let i = 0; i < 256; i++) {
      const p = start + (i + 0.5) * dp, hp = pose(p);
      const ctx = prepareClutterContext(heart, tables, hp, p);
      points(hp).forEach(({ x, y, z, kind }, j) => {
        const { dx, dy, dz } = beams[j]!;
        const v = sampleTissueVelocity(heart, tables, p, x, y, z, kind, hp.swingX);
        const axial = -(v.vx * dx + v.vy * dy + v.vz * dz);
        // The fibrous rings are geometric fiducials. Only muscle emits
        // the myocardial Color clutter sampled by the deferred pass.
        const layer = j < 3 ? Tissue.Fibrous : Tissue.Myocardium;
        const clutter = sampleClutterAxialVelocity(ctx, heart, x, y, z, layer, kind, dx, dy, dz);
        assert.equal(clutter, j < 3 ? 0 : axial);
        const vec = displacement[j]!;
        vec.x += v.vx * 100 * dp * tables.rrS;
        vec.y += v.vy * 100 * dp * tables.rrS;
        vec.z += v.vz * 100 * dp * tables.rrS;
        integral[j] = integral[j]! + axial * 100 * dp * tables.rrS;
      });
    }
    displacement.forEach((v, j) => {
      const residual = (axis: 'x' | 'y' | 'z') => v[axis] - sign * (closed[j]![axis] - ed[j]![axis]);
      const error = Math.hypot(residual('x'), residual('y'), residual('z'));
      assert.ok(error < toleranceCm, JSON.stringify({ id, j, start, end, error }));
      const net = net3d[j]!;
      net.x += v.x;
      net.y += v.y;
      net.z += v.z;
    });
    beams.forEach((b, j) => {
      const error = integral[j]! - sign * b.excursion;
      const interval = sign > 0 ? 'systole' : 'diastole';
      worst[interval] = Math.max(worst[interval], Math.abs(error));
      assert.ok(Math.abs(error) < toleranceCm,
        JSON.stringify({ id, j, start, end, error, excursion: b.excursion }));
      b.net += integral[j]!;
    });
  }
  beams.forEach(({ net }, j) => {
    const { x, y, z } = net3d[j]!;
    assert.ok(Math.hypot(x, y, z) < toleranceCm, JSON.stringify({ id, j, x, y, z }));
    worst.beat = Math.max(worst.beat, Math.abs(net));
    assert.ok(Math.abs(net) < toleranceCm, JSON.stringify({ id, j, net }));
  });
  t.diagnostic(`Maximum projected error (cm) ${JSON.stringify(worst)}`);

  // Measure the normalized source before the wall filter or projection.
  // A concave-down velocity has strictly decreasing first differences.
  const { ejectionStartS: open, ejectionEndS: close } = tables.timings;
  const at = (u: number) => annularKinematics(tables, (open + u * (close - open)) / tables.rrS).lv;
  const steps = 1000;
  let previous = at(0), slope = Infinity, area = 0;
  assert.ok(Math.abs(previous.position) < 1e-12);
  for (let i = 1; i <= steps; i++) {
    const next = at(i / steps);
    const change = next.rate - previous.rate;
    assert.ok(next.position > previous.position && change < slope, `S′ shoulder at ${i / steps}`);
    area += (previous.rate + next.rate) * 0.5 * (close - open) / steps;
    slope = change;
    previous = next;
  }
  assert.ok(Math.abs(previous.position - 1) < 1e-12 && Math.abs(area - 1) < 1e-6);
  const peakMean = at(0.4).rate * (close - open);
  assert.ok(peakMean >= 1.55 && peakMean <= 1.75 + 1e-12);

  // Original volumes and annular positions must survive interpolation at
  // every knot. Check the derivative across the RR seam as well as the knots.
  for (let i = -1; i < tables.n; i++) {
    const p = i < 0 ? 0 : (i + 0.5) / tables.n;
    const k = annularKinematics(tables, p);
    if (i >= 0) {
      assert.equal(k.lv.position, tables.longitudinal[i]);
      assert.equal(k.mitral.position, tables.mitralPlane[i]);
      assert.equal(k.rv.position, tables.rvLongitudinal[i]);
      assert.equal(k.volume.position, tables.lvVolumeMl[i]);
    }
    const l = annularKinematics(tables, p - 1e-9), r = annularKinematics(tables, p + 1e-9);
    for (const key of ['lv', 'mitral', 'rv', 'volume'] as const) {
      const scale = key === 'volume' ? tables.strokeVolumeMl : 1;
      assert.ok(Math.abs(l[key].rate - r[key].rate) / scale < 1e-4, `${key} rate at ${p}`);
    }
  }
});

test('30A · tethered inferior muscle shortens throughout the basal and mid wall', () => {
  const { heart, tables } = buildCaseModels(loadCaseById('inferior-rwma'), REST_PATIENT);
  const { ejectionStartS, ejectionEndS } = tables.timings;
  for (let i = 0; i < tables.n; i++) {
    const p = (ejectionStartS + (ejectionEndS - ejectionStartS) * (i + 0.5) / tables.n) / tables.rrS;
    for (let mm = 14; mm <= 30; mm++) {
      const { vz } = sampleTissueVelocity(heart, tables, p, 0, -2.2, mm / 10, Structure.LvWallInferior);
      assert.ok(vz > 0, JSON.stringify({ p, mm, vz }));
    }
  }
});
