import assert from 'node:assert/strict';
import test from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { computeChamberPose, computeHeartPose, dynamicSeptalShiftCm, lvInflowCavitySdf } from './heartPose';
import {
  mitralFreeEdge,
  mitralDistance,
  mitralHit,
  mitralHingeZ,
  mitralLeafletPoint,
  rheumaticDomingFactor,
  SAM_CONTACT_SEVERITY,
  SAM_DRAG_RISE,
  SAM_MAX_BLEND,
  SAM_RELEASE,
  SAM_RELEASE_START,
  samDrag,
} from './mitralValve';
import { fitOpenRotation, openProfile, openWallGap } from './openLeafletFit';
import { skirtOffset, skirtTip, skirtWarpScale } from './valveSkirt';
import { classifyChambers, classifyHeart } from './classify';
import { makeSample, Structure, Tissue } from './tissue';

test('the dilated mitral hinge reaches the native wall across chamber blood and leaves the outflow patent', () => {
  const { heart, tables } = buildCaseModels(loadCaseById('hfref-severe-mr'), REST_PATIENT);
  const native = makeSample(), nativeRef = makeSample(), acquired = makeSample(), reference = makeSample();
  const registrationHeart = { ...heart, atrialVolumeReference: true };
  for (const phase of [0.08, 0.38, 0.63, 0.78, 0.92]) {
    const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
    const mv = pose.valves.mitral;
    // Right insertion in the central A2C plane, its mural side at −4°, and its outflow side at +4°.
    for (const degrees of [-49, -78, 0]) {
      const angle = degrees * Math.PI / 180;
      const v = Math.cos(angle), u = Math.sin(angle);
      const dx = mv.ux * v - mv.uy * u, dy = mv.uy * v + mv.ux * u;
      const radius = Math.min(mv.R, mv.D / v);
      const x = mv.cx + dx * radius, y = mv.cy + dy * radius;
      const hinge = mitralHingeZ(x, y, mv);
      let firstWall = false, newTissue = 0, farthestNewCm = 0;
      for (let i = 0; i <= 32; i++) {
        const radial = i * 0.04;
        const px = x + dx * radial + pose.swingX, py = y + dy * radial;
        const pz = hinge - radial * mv.saddle / mv.R;
        assert.ok(classifyChambers(heart, pose, px, py, pz, native));
        assert.ok(classifyChambers(registrationHeart, pose, px, py, pz, nativeRef));
        assert.ok(classifyHeart(heart, pose, px, py, pz, acquired));
        assert.ok(classifyHeart(registrationHeart, pose, px, py, pz, reference));
        assert.equal(reference.structure, nativeRef.structure, 'CT registration sampled a reconstructed structure');
        if (i === 0) assert.equal(acquired.tissue, Tissue.Valve);
        if (degrees === 0 && radial >= 0.2 && radial <= 0.6) assert.equal(acquired.structure, Structure.Lvot);
        if (native.tissue === Tissue.Myocardium || (native.tissue === Tissue.Fibrous && native.structure !== Structure.MitralAnnulus)) {
          if (!firstWall && newTissue) assert.ok(radial - farthestNewCm <= 0.081, `gap at native support, ${phase}, ${degrees}°`);
          firstWall = true;
        }
        if (native.structure === acquired.structure) continue;
        assert.equal(native.tissue, Tissue.Blood);
        assert.ok(!firstWall, `extended beyond native tissue, ${phase}, ${degrees}°`);
        assert.equal(acquired.structure, degrees === -49 ? Structure.AortomitralCurtain : Structure.LaWall);
        farthestNewCm = radial;
        newTissue++;
      }
      if (degrees === 0) assert.equal(newTissue, 0);
      else {
        assert.ok(firstWall && newTissue >= 3, `no attachment at ${phase}, ${degrees}°`);
        for (const [height, chamber] of [[0.22, Structure.LvCavity], [-0.30, Structure.LaCavity]] as const) {
          assert.ok(classifyHeart(heart, pose, x + 0.35 * dx + pose.swingX, y + 0.35 * dy, hinge + height, acquired));
          assert.equal(acquired.structure, chamber);
        }
      }
    }
  }
});

test('a moving mitral fibre samples the same material from closed through open', () => {
  const { heart, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  for (const leaflet of [0, 1] as const) {
    const positions: number[][] = [];
    const material: number[][] = [];
    for (const phase of [0.05, 0.22, 0.44, 0.6, 0.78, 0.94]) {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const p: number[] = [];
      mitralLeafletPoint(hp.valves.mitral, leaflet, 0.25, 0.42, p);
      const hit = makeSample();
      assert.ok(classifyHeart(heart, hp, p[0]! + hp.swingX, p[1]!, p[2]!, hit));
      assert.equal(hit.structure, leaflet === 0 ? Structure.MitralAnterior : Structure.MitralPosterior);
      positions.push(p);
      material.push([hit.mx, hit.my, hit.mz]);
    }
    const span = (points: number[][]) => Math.max(...points.map(p =>
      Math.hypot(...p.map((v, i) => v - points[0]![i]!))));
    assert.ok(span(positions) > 0.5);
    assert.ok(span(material) < 0.04, 'reference fibre drift in cm: ' + span(material));
  }
});

/**
 * The fastest leaflet motion of a normal heart is the early-diastolic opening of the anterior mitral leaflet, 0.40 ±
 * 0.06 m/s at its peak (instantaneous M-mode velocity in 20 normal subjects; Upton, Gibson & Brown, Br Heart J
 * 1976;38:51–58). Mean + 3 SD bounds every leaflet motion that is not the valve's own opening or closing.
 */
const LEAFLET_MAX_MPS = 0.6;
/**
 * The cycle's opening law (CycleState.mvOpen, tvOpen) carries a free edge between its closed and fully open positions at
 * its own pace, fastest at the instants of opening and closing, so a step may add that excursion times the change of
 * opening. No free edge travels farther between the two than 4 cm: 3.9 cm the elongated anterior leaflet of the HOCM
 * case, 3.6 cm the anterior tricuspid leaflet of the pulmonary hypertension case. The SAM is not an opening (mvOpen is 0
 * through systole): the anterior leaflet keeps to the speed bound alone while the outflow drags it.
 */
const OPENING_EXCURSION_CM = 4;
/** Phases per cycle: the pose cache's bins (simulatorCore), at their centres. */
const N = 256;
const MV_Q = Array.from({ length: 19 }, (_, i) => -0.9 + i * 0.1);
const TV_OFF = [-0.9, -0.6, -0.3, 0, 0.3, 0.6, 0.9];

interface Frame {
  mvOpen: number;
  tvOpen: number;
  sam: number;
  ejection: number;
  /** Free edges [x, y, z, …]: anterior and posterior mitral fibres at MV_Q, tricuspid zones at TV_OFF of their span. */
  tips: [number[], number[], number[]];
  /** Largest signed distance to the ventricular cavity of the drawn open mitral leaflets (cm, > 0 outside), and where. */
  wall: number;
  wallAt: string;
}
interface Sweep {
  id: string;
  stepS: number;
  mitralOpenPhase: number;
  frames: Frame[];
}

let sweeps: Sweep[] | null = null;
function allSweeps(): Sweep[] {
  if (sweeps) return sweeps;
  sweeps = CASE_INPUTS.map((input) => {
    const { heart, tables } = buildCaseModels(loadCaseById(input.id), REST_PATIENT);
    const tm = tables.timings;
    const p = [0, 0, 0];
    const frames: Frame[] = [];
    for (let i = 0; i < N; i++) {
      const state = cycleStateAt(tables, (i + 0.5) / N);
      const pose = computeChamberPose(heart, state);
      const mv = pose.valves.mitral;
      const tips: Frame['tips'] = [[], [], []];
      for (const leaflet of [0, 1] as const)
        for (const q of MV_Q) {
          mitralFreeEdge(mv, leaflet, q, p);
          tips[leaflet].push(p[0]!, p[1]!, p[2]!);
        }
      for (const zone of pose.valves.tv.zones)
        for (const off of TV_OFF) {
          skirtTip(pose.valves.tv, zone, off * zone.halfSpan, p);
          tips[2].push(p[0]!, p[1]!, p[2]!);
        }
      // the open leaflets in diastole, beyond their first tenth and apical of the annulus (basal to it is the atrium)
      let wall = -Infinity,
        wallAt = '';
      if (mv.open > 0 && mv.samBlend === 0)
        for (const leaflet of [0, 1] as const)
          for (const q of MV_Q)
            for (let s = 0.1; s <= 1.0001; s += 0.05) {
              mitralLeafletPoint(mv, leaflet, q, s, p);
              if (p[2]! < mitralHingeZ(p[0]!, p[1]!, mv)) continue;
              const d = lvInflowCavitySdf(heart, pose, mv, p[0]!, p[1]!, p[2]!);
              if (d > wall) {
                wall = d;
                wallAt = `phase ${((i + 0.5) / N).toFixed(3)} leaflet ${leaflet} q ${q.toFixed(1)} at ${s.toFixed(2)} of its length`;
              }
            }
      frames.push({
        mvOpen: state.mvOpen,
        tvOpen: state.tvOpen,
        sam: mv.samBlend,
        // from the beat's own valve events, not from the state
        ejection: (state.timeInBeatS - tm.ejectionStartS) / (tm.ejectionEndS - tm.ejectionStartS),
        tips,
        wall,
        wallAt,
      });
    }
    return {
      id: input.id,
      stepS: tables.rrS / N,
      mitralOpenPhase: tables.timings.mitralOpenS / tables.rrS,
      frames,
    };
  });
  return sweeps;
}

test('leaflet free edges move no faster than a leaflet can, beyond the opening law (12 cases, 256 phases)', () => {
  const groups = ['anterior mitral', 'posterior mitral', 'tricuspid'] as const;
  const failures: string[] = [];
  let worst = 0,
    worstAt = '';
  for (const sw of allSweeps())
    for (let i = 0; i < N; i++) {
      const a = sw.frames[i]!,
        b = sw.frames[(i + 1) % N]!;
      for (let g = 0; g < 3; g++) {
        const dOpen = g === 2 ? Math.abs(b.tvOpen - a.tvOpen) : Math.abs(b.mvOpen - a.mvOpen);
        // the end of the SAM is the mitral valve closing as the outflow lets the anterior leaflet go: like the opening
        // law, its release carries the free edge across its excursion at its own pace (its onset keeps to the bound)
        const dRelease =
          g === 0 && Math.max(a.ejection, b.ejection) > SAM_RELEASE_START ? Math.abs(b.sam - a.sam) : 0;
        const bound = LEAFLET_MAX_MPS * 100 * sw.stepS + OPENING_EXCURSION_CM * (dOpen + dRelease);
        const A = a.tips[g]!,
          B = b.tips[g]!;
        for (let j = 0; j < A.length; j += 3) {
          const step = Math.hypot(A[j]! - B[j]!, A[j + 1]! - B[j + 1]!, A[j + 2]! - B[j + 2]!);
          const where = `${sw.id} ${groups[g]} tip ${j / 3}, phase ${((i + 0.5) / N).toFixed(3)}: ${(step * 10).toFixed(1)} mm in ${(sw.stepS * 1000).toFixed(2)} ms (opening ${dOpen.toFixed(3)}), bound ${(bound * 10).toFixed(1)} mm`;
          if (step / bound > worst) {
            worst = step / bound;
            worstAt = where;
          }
          if (step > bound) failures.push(where);
        }
      }
    }
  assert.equal(
    failures.length,
    0,
    `${failures.length} jumps; worst ${worst.toFixed(2)}× the bound: ${worstAt}\n${failures.slice(0, 8).join('\n')}`,
  );
});

test('the open mitral leaflets stay inside the ventricle (12 cases, 256 phases)', () => {
  // the hinge sits on the annulus and the closed commissural fibres along the inflow outline, ≤ 0.4 mm outside it
  const TOLERANCE_CM = 0.05;
  for (const sw of allSweeps()) {
    let worst = -Infinity,
      worstAt = '';
    for (const f of sw.frames)
      if (f.wall > worst) {
        worst = f.wall;
        worstAt = f.wallAt;
      }
    assert.ok(
      worst <= TOLERANCE_CM,
      `${sw.id}: an open leaflet lies ${(worst * 10).toFixed(1)} mm into the wall (${worstAt})`,
    );
  }
});

test('SAM: the outflow drags the anterior leaflet progressively from the ejection onset and the valve is closed by aortic closure', () => {
  const sw = allSweeps().find((s) => s.id === 'hocm-sam')!;
  const c = loadCaseById('hocm-sam');
  const peak = Math.min(SAM_MAX_BLEND, c.anatomy.mitral.samSeverity / SAM_CONTACT_SEVERITY);
  for (let i = 0; i < N; i++) {
    const f = sw.frames[i]!,
      next = sw.frames[(i + 1) % N]!;
    const u = f.ejection;
    const at = `phase ${((i + 0.5) / N).toFixed(3)}, ${u.toFixed(2)} ejection times from aortic opening`;
    if (u <= 0) assert.equal(f.sam, 0, `SAM before the ejection (${at})`);
    // no step at the onset: a twentieth into the ejection the leaflet has gone a twentieth of its way, not a quarter
    if (u > 0 && u < 0.05) assert.ok(f.sam < 0.05 * peak, `SAM ${f.sam.toFixed(2)} at ${at}`);
    if (u >= SAM_DRAG_RISE && u <= SAM_RELEASE_START)
      assert.ok(Math.abs(f.sam - peak) < 1e-9, `the contact does not hold through ${at}`);
    if (u > 0 && u < SAM_DRAG_RISE && next.ejection < SAM_DRAG_RISE)
      assert.ok(next.sam >= f.sam, `the drag recedes while the ejection builds (${at})`);
    if ((i + 0.5) / N >= sw.mitralOpenPhase && (i + 0.5) / N < 0.99)
      assert.equal(f.sam, 0, `SAM still on as the mitral valve opens (${at})`);
    // the SAM's regurgitant orifice closes with the ejection: a leaflet still away from coaptation in isovolumic
    // relaxation would be an open valve with no regurgitation in colour or CW
    if (u >= 1 && (i + 0.5) / N < sw.mitralOpenPhase)
      assert.equal(f.sam, 0, `SAM still on after aortic closure (${at})`);
  }
});

test('samDrag is smooth: zero slope where it starts and ends, a plateau between', () => {
  // a smoothstep's finite difference over h is 3h/width²: h small against the narrowest ramp, the release
  const h = 1e-5;
  assert.equal(samDrag(0), 0);
  assert.equal(samDrag(-0.3), 0);
  assert.equal(samDrag(Number.NaN), 0);
  assert.ok(samDrag(h) / h < 1e-2, 'the drag starts with a slope');
  assert.equal(samDrag(SAM_DRAG_RISE), 1);
  assert.equal(samDrag((SAM_DRAG_RISE + SAM_RELEASE_START) / 2), 1);
  assert.ok((1 - samDrag(SAM_RELEASE_START + h)) / h < 1e-2, 'the release starts with a slope');
  assert.equal(samDrag(SAM_RELEASE_START + SAM_RELEASE), 0);
  // the steepest slope of a smoothstep is 1.5 over its width
  for (let u = 0; u < 1.5; u += 1e-3)
    assert.ok(Math.abs(samDrag(u + 1e-3) - samDrag(u)) / 1e-3 <= 1.5 / Math.min(SAM_DRAG_RISE, SAM_RELEASE) + 1e-6);
});

/** A wall slab: `outer` cm outward of the hinge (where the leaflet opens), `inner` cm inward (the opposite wall). */
const slab =
  (outer: number, inner: number) =>
  (a: number): number =>
    Math.max(-a - outer, a - inner);
const PROFILE = openProfile([-0.61, -0.7, -0.79], 0.8);
/** Worst wall penetration plus gap of PROFILE turned by `rot` against `wall` (≤ 0 when clear). */
function violation(rot: number, wall: (a: number, z: number) => number): number {
  let worst = -Infinity,
    pa = 0,
    pz = 0;
  for (let i = 0; i < 3; i++) {
    const na = PROFILE[i * 2]!,
      nz = PROFILE[i * 2 + 1]!;
    for (const [a0, z0] of [
      [(pa + na) / 2, (pz + nz) / 2],
      [na, nz],
    ] as const) {
      const need = openWallGap(Math.hypot(a0, z0));
      if (need <= 0) continue;
      const a = a0 * Math.cos(rot) + z0 * Math.sin(rot),
        z = z0 * Math.cos(rot) - a0 * Math.sin(rot);
      worst = Math.max(worst, wall(a, z) + need);
    }
    pa = na;
    pz = nz;
  }
  return worst;
}

test('fitOpenRotation: the least clear rotation, continuous as the wall moves', () => {
  assert.equal(fitOpenRotation(PROFILE, slab(5, 5)), 0, 'a profile clear of the wall turns not at all');
  let prev = Number.NaN;
  for (let outer = 2.2; outer >= 0.2; outer -= 0.01) {
    const wall = slab(outer, 5);
    const rot = fitOpenRotation(PROFILE, wall);
    assert.ok(violation(rot, wall) <= 1e-9, `not clear at outer ${outer.toFixed(2)}`);
    // the least: a little less is not clear
    if (rot > 0.01) assert.ok(violation(rot - 0.01, wall) > 0, `not the least at outer ${outer.toFixed(2)}`);
    if (!Number.isNaN(prev))
      assert.ok(Math.abs(rot - prev) < 0.03, `jumped ${prev.toFixed(3)} → ${rot.toFixed(3)} rad at outer ${outer.toFixed(2)}`);
    prev = rot;
  }
});

test('fitOpenRotation: the least violated rotation when none clears, continuous as the channel closes', () => {
  let prev = Number.NaN;
  let closed = false;
  for (let inner = 2.0; inner >= 0.05; inner -= 0.005) {
    const wall = slab(0.3, inner);
    const rot = fitOpenRotation(PROFILE, wall);
    const v = violation(rot, wall);
    if (v > 0) {
      closed = true;
      // the minimum of the violation: no better angle on a fine scan
      for (let r = 0; r <= 1.5; r += 0.005)
        assert.ok(violation(r, wall) >= v - 2e-3, `rotation ${rot.toFixed(3)} is not the least violated (inner ${inner.toFixed(3)})`);
    }
    if (!Number.isNaN(prev))
      assert.ok(Math.abs(rot - prev) < 0.03, `jumped ${prev.toFixed(3)} → ${rot.toFixed(3)} rad at inner ${inner.toFixed(3)}`);
    prev = rot;
  }
  assert.ok(closed, 'the channel never closed');
});

test('rheumatic severe MS domes the anterior leaflet ("hockey-stick") in diastole while normal leaflets stay straight', () => {
  assert.equal(rheumaticDomingFactor(70), 0);
  assert.ok(rheumaticDomingFactor(32) > 0.85);

  const ms = buildCaseModels(loadCaseById('mitral-stenosis-severe'), REST_PATIENT);
  const norm = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const msPose = computeChamberPose(ms.heart, cycleStateAt(ms.tables, 0.62));
  const normPose = computeChamberPose(norm.heart, cycleStateAt(norm.tables, 0.62));

  // Open anterior profile: negative `a` = bowing anteriorly/outward; in rheumatic MS the mid-leaflet
  // knee bows farther anteriorly than the tethered tip (a2 < a3), creating a classic hockey-stick dome.
  const msProf = msPose.valves.mitral.anterior.openProf;
  const normProf = normPose.valves.mitral.anterior.openProf;
  assert.ok(
    msProf[4]! > msProf[2]! + 0.15,
    `Expected MS anterior tip to hook inward relative to mid-belly knee (a2=${msProf[2]!.toFixed(3)}, a3=${msProf[4]!.toFixed(3)})`,
  );
  assert.ok(
    normProf[4]! < normProf[2]!,
    `Normal open anterior leaflet should swing monotonically outward (a2=${normProf[2]!.toFixed(3)}, a3=${normProf[4]!.toFixed(3)})`,
  );
});

test('pulmonary hypertension produces dynamic systolic D-sign septal flattening', () => {
  assert.equal(dynamicSeptalShiftCm(0, 0), 0);
  assert.equal(dynamicSeptalShiftCm(0, 1), 0);
  const ph = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT);
  const edPose = computeChamberPose(ph.heart, cycleStateAt(ph.tables, 0.0));
  const esPhase = ph.tables.endSystoleS / ph.tables.rrS;
  const esPose = computeChamberPose(ph.heart, cycleStateAt(ph.tables, esPhase));
  assert.ok(edPose.septalShiftCm > 0.4, `Expected mild residual diastolic flattening, got ${edPose.septalShiftCm}`);
  assert.ok(
    esPose.septalShiftCm > edPose.septalShiftCm * 1.4,
    `Expected systolic D-sign amplification (ES ${esPose.septalShiftCm.toFixed(2)} vs ED ${edPose.septalShiftCm.toFixed(2)})`,
  );
});

test('the acoustic anterior leaflet normal follows both tangents of the moving saddle', () => {
  for (const id of ['normal-excellent-window', 'hocm-sam', 'mvp-primary-mr']) {
    const {heart,tables}=buildCaseModels(loadCaseById(id),REST_PATIENT);
    for (const phase of [0.25,0.65]) {
      const mv=computeHeartPose(heart,cycleStateAt(tables,phase)).valves.mitral;
      for (const q of [-0.54,0.38]) {
        const at=(fan:number,along:number) => {
          const p=[0,0,0]; mitralLeafletPoint(mv,0,fan,along,p); return p;
        };
        const f=.42, p=at(q,f);
        mitralDistance(p[0]!,p[1]!,p[2]!,mv);
        assert.ok(mitralHit.d < 1e-6 && mitralHit.leaflet===0);
        const n=[mitralHit.nx,mitralHit.ny,mitralHit.nz];
        for (const [a,b] of [[at(q-.012,f),at(q+.012,f)],[at(q,f-.01),at(q,f+.01)]]) {
          const d=b!.map((v,i)=>v-a![i]!);
          const error=Math.abs(d.reduce((sum,v,i)=>sum+v*n[i]!,0))/(Math.hypot(...d)*Math.hypot(...n));
          assert.ok(error<.06, id+' '+phase+' '+error);
        }
      }
    }
  }
});

test('the two faces of the tricuspid hinge reflect in opposite through-plane directions', () => {
  const { heart, tables } = buildCaseModels(loadCaseById('pulmonary-hypertension-rv'), REST_PATIENT);
  const hit = makeSample();
  const exposedFaces = new Set<number>();
  for (const phase of [0, 0.34, 0.7]) {
    const pose = computeHeartPose(heart, cycleStateAt(tables, phase));
    const [cx, cy, cz, radius] = pose.valves.tvRing;
    let exposed = 0;
    for (let a = -Math.PI; a < Math.PI; a += 0.05) {
      const r = radius / skirtWarpScale(pose.valves.tv, Math.cos(a), Math.sin(a));
      const x = pose.swingX + cx + r * Math.cos(a);
      const y = cy + r * Math.sin(a);
      const mid = cz + skirtOffset(pose.valves.tv, a);
      for (const dz of [-0.055, 0.055]) {
        if (!classifyHeart(heart, pose, x, y, mid + dz, hit) || hit.structure !== Structure.TricuspidAnnulus) continue;
        assert.ok(hit.nz * Math.sign(dz) > 0.5);
        exposedFaces.add(Math.sign(dz));
        exposed++;
      }
    }
    assert.ok(exposed > 0, 'hinge exposed at phase ' + phase);
  }
  assert.equal(exposedFaces.size, 2);
});
