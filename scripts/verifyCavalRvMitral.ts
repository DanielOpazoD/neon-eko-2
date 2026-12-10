// Project 3D landmarks into the acquired sector and repeat the RV section with its local collapse disabled.
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { gzipSync, gunzipSync } from 'node:zlib';
import { listCases, loadCaseById } from '../src/cases';
import { add, dot, normalize, scale, sub, v3, type Vec3 } from '../src/core/vec3';
import { buildCaseModels, REST_PATIENT } from '../src/simulator/anatomy/caseModels';
import {
  anchorsCached,
  classifyHeart,
  computeHeartPose,
  heartToTorso,
  torsoToHeart,
} from '../src/simulator/anatomy/heartModel';
import { mitralFreeEdge } from '../src/simulator/anatomy/mitralValve';
import { makeSample, Structure } from '../src/simulator/anatomy/tissue';
import { loadRoderoVolume } from '../src/simulator/anatomy/roderoAsset';
import { volumeHeart } from '../src/simulator/anatomy/volumeHeart';
import { cycleStateAt, sampleTable } from '../src/simulator/cardiac-cycle/cycleModel';
import { buildFlowParams } from '../src/simulator/doppler/flow-primitives/flowField';
import {
  mitralRegurgitantOrigin,
  mrJetInitialDirection,
} from '../src/simulator/doppler/flow-primitives/regurgitantJets';

const [root, groups = 'cava,vd,mitral', subset] = process.argv.slice(2);
assert(root);
const asset = await loadRoderoVolume(
  async (path) => Uint8Array.from(await readFile('public/' + path)).buffer,
);
const vec = (a: number[]) => v3(a[0]!, a[1]!, a[2]!);
for (const { id } of listCases().filter((c) => !subset || subset.split(',').includes(c.id))) {
  const c = loadCaseById(id);
  for (const group of groups.split(',')) {
    const patient = {
      ...REST_PATIENT,
      position: group === 'cava' ? ('subcostal-supine' as const) : ('left-lateral' as const),
    };
    const { heart, tables, thorax } = buildCaseModels(c, patient),
      ed = computeHeartPose(heart, cycleStateAt(tables, 0)),
      ct = group !== 'vd' || heart.anatomy.pericardium.effusionCm > 0
        ? volumeHeart(asset, heart, ed)
        : undefined;
    const inspHeart =
      group === 'cava'
        ? buildCaseModels(c, { ...patient, respiration: 'inspiration' }).heart
        : heart;
    for (const anatomy of ['analytic', 'rodero']) {
      const native = anatomy === 'rodero' ? ct : undefined;
      const flow = buildFlowParams(c, heart, tables, thorax, native);
      for (const view of group === 'cava'
        ? ['subcostal-ivc']
        : group === 'vd'
          ? ['rv-focused', 'subcostal-4c', 'psax-pm']
          : ['plax', 'a4c', 'a3c']) {
        const dir = join(root, id, anatomy, group, view);
        const d = JSON.parse(await readFile(join(dir, 'cine.json'), 'utf8')),
          p = d.spec,
          s = d.sector;
        const raw =
          group === 'vd' && view !== 'psax-pm' && heart.anatomy.pericardium.effusionCm > 0
            ? gunzipSync(await readFile(join(dir, 'etiquetas.gz')))
            : null;
        const masks: Uint8Array[] = [],
          rows = [];
        for (const [i, f] of d.frames.entries()) {
          const b = f.beam,
            o = vec(b.origin),
            lat = vec(b.lateral),
            forward = vec(b.forward),
            n = vec(b.normal);
          const frame = f.resp === 'inspiration' ? inspHeart.frame : heart.frame;
          const pixel = (h: Vec3) => {
            const r = sub(heartToTorso(frame, h), o);
            return {
              x: s.apexX + dot(r, lat) * s.pxPerCm * (s.invertLR ? -1 : 1),
              y: s.apexY + dot(r, forward) * s.pxPerCm,
              offCm: dot(r, n),
            };
          };
          const state = cycleStateAt(tables, f.phase),
            hp = computeHeartPose(heart, state);
          if (group === 'mitral') {
            const centre = mitralRegurgitantOrigin(flow, hp),
              axis = mrJetInitialDirection(flow.mrJetDirRad);
            const origin = add(centre, v3(hp.swingX, 0, 0));
            const tips = ([0, 1] as const).map((k) => {
              const a: [number, number, number] = [0, 0, 0];
              mitralFreeEdge(hp.valves.mitral, k, 0, a);
              a[0] += hp.swingX;
              return pixel(vec(native?.mitralImagingPoint(hp, a) ?? a));
            });
            rows.push({
              origin: pixel(origin),
              neck: pixel(add(origin, scale(axis, 0.2))),
              distal: pixel(add(origin, scale(axis, 1.5))),
              tips,
              areaCm2: state.mrEffectiveAreaCm2 ?? 0,
              flowMlps: sampleTable(tables.mrFlowMlps, f.phase),
              directionDeg: (flow.mrJetDirRad * 180) / Math.PI,
            });
          } else if (group === 'cava') {
            const a = anchorsCached(heart),
              off = native?.ivcOffset ? vec(native.ivcOffset) : v3(0, 0, 0);
            let midpoint = null;
            const axis = normalize(sub(a.ivcB, a.ivcA)),
              mouth = add(a.ivcA, off);
            if (f.caliper) {
              const fromPixel = (pt: { x: number; y: number }) =>
                torsoToHeart(
                  frame,
                  add(
                    o,
                    add(
                      scale(lat, ((pt.x - s.apexX) * (s.invertLR ? -1 : 1)) / s.pxPerCm),
                      scale(forward, (pt.y - s.apexY) / s.pxPerCm),
                    ),
                  ),
                );
              const pa = fromPixel(f.caliper.a),
                pb = fromPixel(f.caliper.b);
              midpoint = {
                distanceFromOstiumCm: dot(sub(scale(add(pa, pb), 0.5), mouth), axis),
                perpendicularErrorDeg:
                  (Math.asin(Math.min(1, Math.abs(dot(normalize(sub(pa, pb)), axis)))) * 180) /
                  Math.PI,
              };
            }
            rows.push({
              mouth: pixel(mouth),
              target: pixel(add(mouth, scale(axis, 1.7))),
              midpoint,
            });
          } else {
            const row = {
              collapse: hp.rvCollapse,
              septalShiftCm: hp.septalShiftCm,
              septalDirection: pixel(v3(-1, 0, 0)),
              origin: pixel(v3(0, 0, 0)),
              angleToShortAxisDeg:
                (Math.acos(Math.min(1, Math.abs(dot(n, heart.frame.ez)))) * 180) / Math.PI,
            };
            rows.push(row);
            if (!raw) continue;
            const muted = { ...hp, rvCollapse: 0 };
            const classify = native
              ? native.classifier({ apparatus: muted, motion: { pose: muted, endDiastole: ed } })
              : (x: number, y: number, z: number, q: ReturnType<typeof makeSample>) =>
                  classifyHeart(heart, muted, x, y, z, q);
            const actual = native
              ? native.classifier({ apparatus: hp, motion: { pose: hp, endDiastole: ed } })
              : (x: number, y: number, z: number, q: ReturnType<typeof makeSample>) =>
                  classifyHeart(heart, hp, x, y, z, q);
            const local = (v: Vec3) =>
              v3(dot(v, heart.frame.ex), dot(v, heart.frame.ey), dot(v, heart.frame.ez));
            const hx = local(lat),
              hy = local(forward),
              ho = torsoToHeart(heart.frame, o),
              q = makeSample();
            const size = p.lines * p.samples,
              mask = new Uint8Array(size);
            for (let l = 0; l < p.lines; l++) {
              const th = ((l + 0.5) / p.lines - 0.5) * p.sectorRad,
                ray = add(scale(hx, Math.sin(th)), scale(hy, Math.cos(th)));
              for (let j = 0; j < p.samples; j++) {
                const k = l * p.samples + j,
                  label = raw[i * size + k];
                if (label === Structure.Lung) continue;
                const r = ((j + 0.5) * p.depthCm) / p.samples;
                const x = ho.x + ray.x * r,
                  y = ho.y + ray.y * r,
                  z = ho.z + ray.z * r;
                if (actual(x, y, z, q) && q.structure === Structure.RvCavity) mask[k] = 1;
                if (classify(x, y, z, q) && q.structure === Structure.RvCavity)
                  mask[k] = mask[k]! | 2;
              }
            }
            masks.push(mask);
          }
        }
        if (masks.length) await writeFile(join(dir, 'pared-vd.gz'), gzipSync(Buffer.concat(masks)));
        await writeFile(join(dir, 'geometria.json'), JSON.stringify(rows) + '\n');
      }
    }
    console.log(id, group);
  }
}
