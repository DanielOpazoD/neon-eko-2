import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { fastAtan2 } from '@/core/noise';
import { add, dot, scale, sub, type Vec3 } from '@/core/vec3';
import { REST_PATIENT, buildCaseModels } from '@/simulator/anatomy/caseModels';
import { CHORD_STRIDE } from '@/simulator/anatomy/chordae';
import { classifyChambers } from '@/simulator/anatomy/classify';
import { rootBend } from '@/simulator/anatomy/classify/root';
import { ROOT_EXCURSION, torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { anchorsCached, classifyHeart, computeHeartPose, heartToTorso } from '@/simulator/anatomy/heartModel';
import { lvCavitySdf, lvProfileDG, lvProfileG } from '@/simulator/anatomy/lvShape';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { superiorMediastinumDistance } from '@/simulator/anatomy/thoraxModel';
import { Structure as S, Tissue, makeSample } from '@/simulator/anatomy/tissue';
import { skirtOffsetAt, tvInflowSdf } from '@/simulator/anatomy/valveSkirt';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, nudgedControl, poseFromControl, steerSectorInPlane } from '@/simulator/probe/pose';
import { pleuralRecessPressure, pleuralSupport } from '@/simulator/renderer/acoustic/acoustics';
import { noiseLatticeTexels } from '@/simulator/renderer/gpu/glHelpers';
import { GLSL_COMMON } from '@/simulator/renderer/gpu/glslCommon';
import { GLSL_HEART } from '@/simulator/renderer/gpu/glslHeart';
import { GLSL_PASS_B_MAIN } from '@/simulator/renderer/gpu/glslPasses';
import { PARAM_TEXELS, packScene } from '@/simulator/renderer/gpu/paramLayout';
import { glslMirrors, type GlslBindings } from '@/simulator/renderer/gpu/shaderMirrors';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { DEFAULT_ACQUISITION, allocPolarFrame, polarSpecFor } from '@/simulator/renderer/types';
import { focusAnalyticRightVentricle } from '@/simulator/windows/rightAtrialFocus';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

test('41 · the inferomedial RA wall spans the apical sections and leaves a patent caval junction', t => {
  const c = loadCaseById('normal-excellent-window');
  for (const view of ['a4c', 'rv-focused', 'subcostal-ivc']) {
    const ivc = view === 'subcostal-ivc';
    const { heart, thorax, tables } = buildCaseModels(c, ivc
      ? { ...REST_PATIENT, position: 'subcostal-supine' } : REST_PATIENT);
    const a = anchorsCached(heart), q = makeSample();
    const base = canonicalControl(getViewTarget(view), heart, thorax);
    const control = view === 'rv-focused' ? focusAnalyticRightVentricle(base, heart, thorax, tables) : base;
    const { origin, lateral, forward } = beamFrameFromPose(poseFromControl(thorax, control), 1);
    for (const phase of [0, 0.25]) {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const sample = (x: number, y: number) => {
        const p = torsoToHeart(heart.frame, add(origin, add(scale(lateral, x), scale(forward, y))));
        return classifyHeart(heart, hp, p.x, p.y, p.z, q) ? q.structure : -1;
      };
      if (ivc) {
        // In-plane 10 mm strip crossing the mouth. The Eustachian valve
        // sits at the proximal lip and should not seal the vessel.
        for (let j = -5; j <= 5; j++) {
          let atrium = 0, cava = 0;
          for (let i = -4; i <= 50; i++) {
            const axis = add(a.ivcA, scale(sub(a.ivcB, a.ivcA), i / 100));
            const v = sub(heartToTorso(heart.frame, axis), origin);
            const s = sample(dot(v, lateral), dot(v, forward) + j * 0.1);
            assert.ok(q.tissue === Tissue.Blood && (s === S.RaCavity || s === S.Ivc));
            if (s === S.RaCavity) atrium++;
            else cava++;
          }
          assert.ok(atrium > 8 && cava > 24);
        }
        continue;
      }
      // First boundary from the RA lumen over the 15 mm toward the IAS.
      // Count every line, including any without a measurable wall.
      const v = sub(heartToTorso(heart.frame, a.raCenter), origin);
      let gaps = 0;
      for (let i = 0; i <= 30; i++) {
        let entered = false, wall = 0;
        for (let j = 0; j <= 155; j++) {
          const s = sample(dot(v, lateral) + i * 0.05, dot(v, forward) + j * 0.02);
          if (s === S.RaCavity) entered = true;
          else if (entered && (s === S.RaWall || s === S.InteratrialSeptum)) wall++;
          else if (entered) break;
        }
        if (wall < 2) gaps++;
      }
      t.diagnostic(`${view} @ ${phase} · ${gaps}/31 missing or sub-0.4 mm floor samples`);
      assert.equal(gaps, 0);
    }
  }
});

test('41 · compact RV free wall thickens in PH and coarse apical bundles remain rooted', t => {
  for (const id of ['normal-excellent-window', 'pulmonary-hypertension-rv']) {
    const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const a = anchorsCached(heart), q = makeSample(), normal = id === 'normal-excellent-window';
    for (const phase of [0, 0.3]) {
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      // Trace contiguous myocardium from the lateral epicardium to
      // the lumen at 100 µm intervals. Exclude band and papillary tissue.
      const thickness = (z: number) => {
        let n = 0;
        for (let r = 900; r >= 200; r--) {
          const hit = classifyHeart(heart, hp, hp.swingX - r * 0.01, 0, z, q);
          if (hit && (q.structure === S.RvCavity || q.structure === S.ModeratorBand || q.structure === S.RvPapillary)) {
            return n / 10;
          }
          n = hit && q.structure === S.RvWall ? n + 1 : 0;
        }
        return 0;
      };
      const compact = [0.8, 1.2, 1.6, 2].map(d => thickness(a.tvCenter.z + hp.tvZ + d));
      t.diagnostic(`${id} @ ${phase} · RV ${compact.join('/')} mm`);
      for (const d of compact) assert.ok(normal ? d >= 3.5 && d <= 5.2 : d > 6.5 && d <= 9);
      if (!normal || phase !== 0) continue;
      // Require repeated crests separated by at least 2 mm of relief.
      const apex = Array.from({ length: 32 }, (_, i) => thickness((0.56 + i * 0.01) * heart.lv.lengthCm));
      assert.ok(apex.every(d => d > 3), apex.join('/'));
      let peaks = 0, trough = Infinity, crest = 0;
      for (const d of apex) {
        trough = Math.min(d, trough);
        if (d - trough >= 2) crest = Math.max(d, crest);
        if (crest - d >= 2) {
          peaks++;
          trough = d;
          crest = 0;
        }
      }
      assert.ok(peaks >= 2, `RV apical profile (mm) ${apex.join('/')}`);
    }
  }
});

test('41 · the acquired LV endocardial contour departs from the smooth calibrated profile', t => {
  const { heart, thorax, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const hp = computeHeartPose(heart, cycleStateAt(tables, 0)), q = makeSample();
  for (const view of ['a4c', 'a2c', 'a3c']) {
    const control = canonicalControl(getViewTarget(view), heart, thorax);
    const { origin, forward, lateral } = beamFrameFromPose(poseFromControl(thorax, control));
    const o = torsoToHeart(heart.frame, origin);
    const f = sub(torsoToHeart(heart.frame, add(origin, forward)), o);
    const l = sub(torsoToHeart(heart.frame, add(origin, lateral)), o);
    // Trace both walls in the actual plane at fixed longitudinal levels.
    // At the last blood sample, subtract the smooth wall distance. This
    // removes foreshortening, slice eccentricity and the bullet profile.
    const residual: number[] = [];
    for (let i = 50; i <= 91; i++) {
      const z = hp.zAnn + i * 0.01 * hp.lengthNow;
      const axis = add(o, scale(f, (z - o.z) / f.z));
      const dir = sub(l, scale(f, l.z / f.z));
      const centre = -dot(axis, dir) / dot(dir, dir);
      for (const side of [-1, 1]) {
        for (let j = 140; j > 0; j--) {
          const { x, y } = add(axis, scale(dir, centre + side * j * 0.025));
          if (!classifyChambers(heart, hp, x, y, z, q) || q.structure !== S.LvCavity) continue;
          const smooth = lvCavitySdf(hp.prof, heart.lv.shape.ratio, x - hp.swingX, y, z);
          residual.push(10 * (q.sdf - smooth));
          break;
        }
      }
    }
    const span = Math.max(...residual) - Math.min(...residual);
    const rms = Math.sqrt(residual.reduce((sum, d) => sum + d * d, 0) / residual.length);
    // 1cca7c8 maxima across the three views were 3.15 and 0.76 mm.
    assert.ok(residual.length >= 80 && span >= 3.5 && rms >= 0.95, view);
    t.diagnostic(`${view} n=${residual.length} relief span=${span.toFixed(2)} mm, RMS=${rms.toFixed(2)} mm`);
  }
});

test('41 · A5C retains the LA beside a patent LVOT and distinct open cusps', t => {
  const { heart, thorax, tables } = buildCaseModels(loadCaseById('normal-excellent-window'), REST_PATIENT);
  const a = anchorsCached(heart), hit = makeSample();
  const base = canonicalControl(getViewTarget('a5c'), heart, thorax);
  for (const tilt of [0, -3]) {
    const { origin, forward, lateral } = beamFrameFromPose(poseFromControl(thorax, nudgedControl(base, tilt, 0)));
    const hp = computeHeartPose(heart, cycleStateAt(tables, 0.2));
    const at = sceneClassifier({ heart, thorax, heartPose: hp });
    const read = (p: Vec3) => {
      at(p.x, p.y, p.z, hit);
      return hit.structure;
    };
    let la = 0, root = 0, cusp = 0;
    for (let i = 120; i < 320; i++) {
      for (let j = -90; j <= 130; j++) {
        const p = add(origin, add(scale(forward, i * 0.05), scale(lateral, j * 0.05)));
        if (i * i + j * j > 320 ** 2 || Math.abs(j) > i * Math.tan(40 * Math.PI / 180)) continue;
        const id = read(p);
        if (id === S.LaCavity) la++;
        if (id === S.AorticRoot) root++;
        if (id === S.AorticValve) cusp++;
      }
    }
    const project = (z: number) => {
      const center = add(a.avCenter, { x: hp.swingX, y: 0, z: hp.zAnn * ROOT_EXCURSION });
      const p = add(center, add(scale(a.avAxis, z), scale(a.avBend, rootBend(z))));
      const d = sub(heartToTorso(heart.frame, p), origin);
      return add(origin, add(scale(forward, dot(d, forward)), scale(lateral, dot(d, lateral))));
    };
    const axis = sub(project(1), project(0));
    const cross = sub(scale(lateral, dot(axis, forward)), scale(forward, dot(axis, lateral)));
    let minimum = Infinity;
    for (let i = -24; i <= 35; i++) {
      // The tilted slice grazes an open cusp. Measure the contiguous
      // flow channel in the slice, allowing its centre to move off-axis.
      const center = project(i * 0.05);
      let run = 0, width = 0;
      for (let j = -55; j <= 55; j++) {
        const p = add(center, scale(cross, j * 0.02 / Math.sqrt(dot(cross, cross))));
        const blood = [S.LvCavity, S.Lvot, S.AorticRoot].includes(read(p)) && hit.tissue === Tissue.Blood;
        run = blood ? run + 1 : 0;
        width = Math.max(width, run);
      }
      minimum = Math.min(minimum, width * 0.02);
    }
    assert.ok(la / 400 >= (tilt ? 4.4 : 2) && cusp / 400 >= 0.2 && root / 400 >= 5);
    assert.ok(minimum >= (tilt ? 0.85 : 1.5), `interrupted systolic outflow at ${tilt}°`);
    t.diagnostic(`A5C ${tilt}° LA=${la / 400} root=${root / 400} cusps=${cusp / 400} cm², clear width=${minimum} cm`);
  }
});

test('41 · the two mitral margins are tethered to visible papillary heads in each long axis', t => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const phase = 0.62, hp = computeHeartPose(heart, cycleStateAt(tables, phase));
  const ch = hp.valves.chordae;
  const point = (i: number, end = 0) => {
    const j = i * CHORD_STRIDE + end;
    return { x: hp.swingX + ch[j]!, y: ch[j + 1]!, z: ch[j + 2]! };
  };
  // Follow a complete material path from muscle through fork to tip. A
  // spot in the middle or an echo from the valve alone cannot pass.
  for (const [view, anterior, posterior] of [
    ['plax', [19, 20], [19, 21]], ['a4c', [22, 23], [28, 29]], ['a2c', [25, 26], [31]],
  ] as const) {
    const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget(view), heart, thorax)), 1);
    const acq = { ...DEFAULT_ACQUISITION, depthCm: view === 'plax' ? 16 : 18, sectorDeg: 80, persistence: 0 };
    const spec = polarSpecFor(acq, 'high');
    const render = (chordae: Float64Array) => {
      const heartPose = { ...hp, valves: { ...hp.valves, chordae } };
      const frame = allocPolarFrame(spec), gray = new Uint8ClampedArray(frame.structure.length);
      new ProceduralSliceRenderer().render({ heart, thorax, heartPose, physics: scenePhysicsFor(c, acq) },
        beam, spec, phase, frame);
      applyConsole(frame, acq, createConsoleState(c.seed), gray);
      return { gray, labels: frame.structure };
    };
    const { gray, labels } = render(ch), off = render(new Float64Array(0)).gray;
    for (const [path, leaf] of [[anterior, S.MitralAnterior], [posterior, S.MitralPosterior]] as const) {
      const start = point(path[0]), tip = point(path.at(-1)!, 3), sample = makeSample();
      const native = (p: typeof start) => {
        assert.ok(classifyHeart(heart, hp, p.x, p.y, p.z, sample));
        return sample.structure;
      };
      assert.equal(native(tip), leaf);
      // The chord owns its exact origin. Remove it only to inspect the
      // underlying muscle, retaining precisely the same pose.
      const bare = { ...hp, valves: { ...hp.valves, chordae: new Float64Array(0) } };
      assert.ok(classifyHeart(heart, bare, start.x, start.y, start.z, sample));
      assert.equal(sample.structure, S.PapillaryMuscle);
      let visible = 0, n = 0, longestGap = 0, gap = 0;
      const cells = new Set<number>();
      let pap = false, margin = false;
      for (const [index, seg] of path.entries()) {
        const a = point(seg), b = point(seg, 3);
        if (index) assert.deepEqual(a, point(path[index - 1]!, 3));
        for (let j = 0; j <= 12; j++) {
          const u = j / 12;
          const p = { x: a.x + u * (b.x - a.x), y: a.y + u * (b.y - a.y), z: a.z + u * (b.z - a.z) };
          const tissue = native(p);
          assert.ok(tissue === S.Chordae || tissue === leaf);
          const d = sub(heartToTorso(heart.frame, p), beam.origin);
          const x = dot(d, beam.lateral), y = dot(d, beam.forward);
          const line = Math.floor((0.5 + Math.atan2(x, y) / spec.sectorRad) * spec.lines);
          const depth = Math.floor(Math.hypot(x, y) * spec.samples / spec.depthCm);
          let seen = false;
          for (let l = line - 1; l <= line + 1; l++) for (let k = depth - 2; k <= depth + 2; k++) {
            const i = l * spec.samples + k;
            if (gray[i]! < 25) continue;
            if (j === 0 && !index && labels[i] === S.PapillaryMuscle) pap = true;
            if (j === 12 && index === path.length - 1 && labels[i] === leaf) margin = true;
            if (gray[i]! - off[i]! >= 16) { seen = true; cells.add(i); }
          }
          if (j === 0 || j === 12) continue;
          n++;
          if (seen) { visible++; gap = 0; } else longestGap = Math.max(longestGap, ++gap);
        }
      }
      t.diagnostic(`${view} leaflet ${leaf} · ${visible}/${n}, gap ${longestGap}, ${cells.size} cells, head ${pap}, margin ${margin}`);
      assert.ok(pap && margin && visible >= 0.8 * n && longestGap <= 3 && cells.size >= 12);
    }
  }
});

test('41 · PSAX-MV aperture stays centered, elliptical and tethered to the mural root', t => {
  for (const [id, minAspect, low, high] of [
    ['normal-excellent-window', 1.32, 3.8, 4.8],
    ['mitral-stenosis-severe', 1.65, 0.95, 1.42],
  ] as const) {
    const c = loadCaseById(id);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('psax-mv'), heart, thorax)), 1);
    const heartPose = computeHeartPose(heart, cycleStateAt(tables, 0.62));
    const mv = heartPose.valves.mitral;
    const classify = sceneClassifier({ heart, thorax, heartPose });
    const s = makeSample(), step = 0.025;
    const project = (x: number, y: number) =>
      sub(heartToTorso(heart.frame, { x: x + heartPose.swingX, y, z: mv.cz + 1.4 }), beam.origin);
    const axis = project(0, 0), seed = project(mv.cx, mv.cy);
    const at = (x: number, y: number) => {
      const u = dot(seed, beam.lateral) + x * step, v = dot(seed, beam.forward) + y * step;
      classify(beam.origin.x + beam.lateral.x * u + beam.forward.x * v,
        beam.origin.y + beam.lateral.y * u + beam.forward.y * v,
        beam.origin.z + beam.lateral.z * u + beam.forward.z * v, s);
      return s.structure;
    };
    // Flood from the projected annulus. Only true leaflet tissue can
    // enclose this lumen. Measure offset from the ventricular axis.
    const h = 90, w = h * 2 + 1, seen = new Uint8Array(w * w);
    const queue = [h * (w + 1)];
    seen[queue[0]!] = 1;
    let sx = 0, sy = 0, xx = 0, yy = 0, xy = 0, n = 0;
    for (const i of queue) {
      const x = i % w - h, y = Math.floor(i / w) - h, label = at(x, y);
      if (label === S.MitralAnterior || label === S.MitralPosterior) continue;
      assert.ok(Math.abs(x) < h && Math.abs(y) < h, 'open commissure');
      n++; sx += x; sy += y; xx += x * x; yy += y * y; xy += x * y;
      for (const j of [i - 1, i + 1, i - w, i + w]) {
        if (!seen[j]) { seen[j] = 1; queue.push(j); }
      }
    }
    xx -= sx * sx / n; yy -= sy * sy / n; xy -= sx * sy / n;
    const trace = xx + yy, delta = Math.hypot(xx - yy, 2 * xy);
    const aspect = Math.sqrt((trace + delta) / (trace - delta)), area = n * step * step;
    const shift = sub(seed, axis);
    const offset = Math.hypot(dot(shift, beam.lateral) + step * sx / n, dot(shift, beam.forward) + step * sy / n);
    // Across the posterior leaflet, count distinct radial tracks where
    // tissue runs from the orifice to lateral or inferior myocardium.
    let attached = 0;
    for (let a = 0; a < 360; a += 2) {
      const angle = a * Math.PI / 180;
      let edge = 0;
      for (let i = 0; i <= 120; i++) {
        const label = at(sx / n + i * Math.cos(angle), sy / n + i * Math.sin(angle));
        if (label === S.MitralPosterior) edge = i;
        if (label === S.LvWallLateral || label === S.LvWallInferior) {
          if (edge && i - edge <= 8) attached++;
          break;
        }
      }
    }
    t.diagnostic(`${id} · ${area.toFixed(3)} cm², ratio ${aspect.toFixed(3)}, offset ${offset.toFixed(3)} cm, attached ${attached}`);
    assert.ok(area >= low && area <= high && aspect >= minAspect && xx > yy);
    assert.ok(offset < 0.68 && attached >= 20);
  }
});

test('41 · THI blood stays dark against both apical flanks and the superior mediastinum', t => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
  const acquire = (view: string, phase: number) => {
    const base = canonicalControl(getViewTarget(view), heart, thorax);
    const apical = view === 'a4c';
    const beam = beamFrameFromPose(poseFromControl(thorax, apical ? steerSectorInPlane(base, -6) : base), 1);
    const acq = { ...DEFAULT_ACQUISITION, persistence: 0, depthCm: apical ? 18 : 16, sectorDeg: apical ? 100 : 80 };
    const frame = allocPolarFrame(polarSpecFor(acq, 'high'));
    const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
    new ProceduralSliceRenderer().render({ heart, heartPose, thorax, physics: scenePhysicsFor(c, acq) },
      beam, frame.spec, phase, frame);
    const gray = new Uint8ClampedArray(frame.amplitude.length);
    applyConsole(frame, acq, createConsoleState(c.seed), gray);
    return { ...frame, gray };
  };
  const check = (name: string, v: number[], n: number, lo: number, hi: number, spread: number) => {
    const mean = v.reduce((sum, x) => sum + x, 0) / v.length;
    const sd = Math.sqrt(v.reduce((sum, x) => sum + (x - mean) ** 2, 0) / v.length);
    t.diagnostic(`${name} n=${v.length}, ${mean.toFixed(2)} ± ${sd.toFixed(2)}/255`);
    assert.ok(v.length >= n && mean >= lo && mean <= hi && sd >= spread, name);
  };
  const a = acquire('a4c', 0.62);
  const { lines, samples, depthCm, sectorRad } = a.spec;
  const dr = depthCm / samples;
  const lv: number[] = [], rv: number[] = [], left: number[] = [], right: number[] = [], wall: number[] = [];
  for (let li = 0; li < lines; li++) {
    let entry = Infinity;
    for (let si = 0; si < samples; si++) {
      const i = li * samples + si, r = (si + 0.5) * dr, id = a.structure[i], gray = a.gray[i]!;
      if (a.tissue[i] === Tissue.Lung) entry = Math.min(entry, r);
      // Sample beyond the primary pleural line. On the RV side the
      // grazing ray traverses chest wall and fat before it reaches air.
      if (r > entry + 0.8 && r < 16) {
        if (li < 0.3 * lines) left.push(gray);
        if (li > 0.7 * lines && r > 7) right.push(gray);
      }
      if (li < 0.25 * lines && r > 7 && r < 11 && (id === S.ChestWall || id === S.PericardialFat)) wall.push(gray);
      if ((id !== S.LvCavity && id !== S.RvCavity) || r < 4.5 || r > 12.5) continue;
      // Erode the blood pools by 5 mm in both dimensions, checking the
      // whole footprint so fine chordae cannot be mistaken for blood.
      const lateral = Math.ceil(0.5 * lines / (r * sectorRad)), axial = Math.ceil(0.5 / dr);
      let clear = true;
      for (let dl = -lateral; dl <= lateral && clear; dl++) {
        for (let ds = -axial; ds <= axial; ds++) {
          if (a.structure[i + dl * samples + ds] !== id) { clear = false; break; }
        }
      }
      if (clear) (id === S.LvCavity ? lv : rv).push(gray);
    }
  }
  check('LV', lv, 1500, 2, 5.5, 1);
  check('RV', rv, 250, 2, 5.5, 1);
  check('left lung', left, 1000, 16, 48, 7);
  check('right lung', right, 3000, 16, 48, 7);
  check('grazing wall', wall, 700, 14, 45, 7);

  const arch = acquire('suprasternal-arch', 0.2);
  const sleeve: number[] = [], rpa: number[] = [];
  const s = arch.spec;
  for (let i = 0; i < arch.gray.length; i++) {
    const r = (i % s.samples + 0.5) * s.depthCm / s.samples;
    if (r > 11 && r < 14 && i > 0.75 * s.samples * s.lines && arch.structure[i] === S.SuperiorMediastinum)
      sleeve.push(arch.gray[i]!);
    if (arch.structure[i] === S.PulmonaryArtery && arch.tissue[i] === Tissue.Blood) rpa.push(arch.gray[i]!);
  }
  check('deep arch sleeve', sleeve, 500, 20, 60, 9);
  check('RPA', rpa, 350, 2, 18, 1);
});

test('41 · pleural pressure, tissue support and periaortic sleeve match GLSL', () => {
  const mirrors = glslMirrors([GLSL_COMMON + GLSL_PASS_B_MAIN]);
  const match = (name: string, cpu: (...args: number[]) => number, ...args: number[]) => {
    const shader = mirrors.find(m => m.tsName === name)?.glsl;
    assert.ok(shader, name);
    assert.equal(shader(...args), cpu(...args), name);
  };
  for (const u of [0, 0.2, 0.5, 0.8, 1]) {
    match('superiorMediastinumDistance', superiorMediastinumDistance, 2.8, 4 + 6 * u, -12);
    match('pleuralRecessPressure', pleuralRecessPressure, 6 + 10 * u, 0.01 * u, 0.4 + u, 3, u, 1.2 * u);
    for (const id of [S.RvCavity, S.LvCavity, S.SuperiorMediastinum, S.PericardialFat, S.Diaphragm, S.ChestWall])
      match('pleuralSupport', pleuralSupport, id, u);
  }
  assert.equal(pleuralRecessPressure(12, 0, 1, 3, 1, 0), 0);
  assert.equal(pleuralSupport(S.LvCavity, 1) + pleuralSupport(S.RvCavity, 1), 0);
  assert.match(GLSL_PASS_B_MAIN, /pleuralRecessPressure\(r, path\.y \/ drop/);
  assert.match(GLSL_PASS_B_MAIN, /pleuralRecessPressure\(r, transmission \/ drop/);
});

// Run the GLSL statements themselves, in classifier order. Bind the same
// unrounded parameter values and lattice as cpuGpuParity, so this checks
// branch decisions independently of the Metal image comparison.
test('41 · CPU and the packed GLSL classifier agree at the new boundaries and every chord bifurcation', t => {
  const mirrors = glslMirrors([GLSL_COMMON, GLSL_HEART]);
  const sample = makeSample(), counts = new Map<number, number>();
  let tested = 0;
  for (const [id, phase] of [
    ['normal-excellent-window', 0.2], ['normal-excellent-window', 0.62], ['mitral-stenosis-severe', 0.62],
    ['pulmonary-hypertension-rv', 0], ['hfref-severe-mr', 0], ['hocm-sam', 0.2],
  ] as const) {
    const c = loadCaseById(id);
    const { heart, tables, thorax } = buildCaseModels(c, REST_PATIENT);
    const acq = DEFAULT_ACQUISITION, physics = scenePhysicsFor(c, acq);
    const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('a4c'), heart, thorax)));
    const texels = noiseLatticeTexels(physics.seed), data = new Float64Array(PARAM_TEXELS * 4);
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
    packScene({ heart, thorax, heartPose: hp, physics }, beam, polarSpecFor(acq, 'low'),
      { data: data as unknown as Float32Array });
    const bindings: GlslBindings = {
      P: i => data[i as number]!,
      uNoise: coord => {
        const [x, y, z] = coord as number[];
        const j = ((z! * 128 + y!) * 128 + x!) * 4;
        return [0, 1, 2, 3].map(k => texels[j + k]! / 255);
      },
      lvProfileG: z => lvProfileG(heart.lv.shape, z as number),
      lvProfileDG: z => lvProfileDG(heart.lv.shape, z as number),
      tvOffsetAt: q => skirtOffsetAt(hp.valves.tv, (q as number[])[0]!, (q as number[])[1]!, true),
      tvInflowSdf: p => tvInflowSdf((p as number[])[0]!, (p as number[])[1]!, (p as number[])[2]!, hp.valves.tv, hp.tvZ),
    };
    const blocks = ['classifyChambers', 'rootCoordinates', 'classifyValves', 'classifyLeftVentricle',
      'classifyAorticRoot', 'classifyAtria', 'classifyRightVentricle'].map(name => {
      const m = mirrors.find(v => v.kind === 'block' && v.tsName === name);
      assert.ok(m?.bindBlock, m?.reason ?? name);
      const run = m.bindBlock(name === 'rootCoordinates'
        ? { ...bindings, atan: (y, x) => fastAtan2(y as number, x as number) } : bindings);
      return { name, run };
    });
    const check = (x: number, y: number, z: number) => {
      const hit = classifyChambers(heart, hp, x, y, z, sample);
      const sac = [S.Pericardium, S.PericardialEffusion, S.EpicardialFat].includes(sample.structure);
      const expected = hit && !sac ? [sample.structure, sample.tissue] : [];
      const input: Record<string, unknown> = { p0: [x, y, z], vascularDistance: 99 };
      let got: number[] = [];
      for (const { name, run } of blocks) {
        if (name === 'classifyLeftVentricle') input.az = fastAtan2(input.y as number, input.x as number);
        input.s = { membraneCm: 0, mineralFraction: 0, myo: {} };
        const out = run(input);
        if (out.returned !== undefined) {
          const s = out.values.s as { structure: number; tissue: number };
          if (out.returned) got = [s.structure, s.tissue];
          break;
        }
        Object.assign(input, out.values);
      }
      assert.deepEqual(got, expected, JSON.stringify({ phase, x, y, z, got, expected }));
      if (got.length) counts.set(got[0]!, 1 + (counts.get(got[0]!) ?? 0));
      tested++;
    };
    const ch = hp.valves.chordae;
    for (let i = 0; i < ch.length; i += CHORD_STRIDE) for (const u of [0, 0.5, 1]) {
      const mix = (k: number) => (1 - u) * ch[i + k]! + u * ch[i + 3 + k]!;
      check(hp.swingX + mix(0), mix(1), mix(2));
    }
    for (const view of ['a4c', 'a2c', 'a5c']) {
      const b = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget(view), heart, thorax)));
      for (let i = 0; i <= 32; i++) for (let j = -12; j <= 12; j++) {
        const p = add(b.origin, add(scale(b.forward, 2.9 + 0.4 * i), scale(b.lateral, j * 0.38)));
        const h = torsoToHeart(heart.frame, p);
        check(h.x, h.y, h.z);
      }
    }
  }
  t.diagnostic(`${tested} paired labels, 0 mismatches across ${counts.size} structures`);
  for (const id of [S.LvWallLateral, S.PapillaryMuscle, S.Chordae, S.RvWall, S.RaWall, S.LaWall, S.AorticValve])
    assert.ok(counts.has(id), `no classified samples of ${id}`);
});
