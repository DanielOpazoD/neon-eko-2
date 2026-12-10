import { colorBoxForView } from '/src/simulator/doppler/color/colorDoppler.ts';
import { measureJetVisibility } from './colorJetVisibility.mjs';
import { makeFramingStudy, framingPixels } from './colorFramingStudy.mjs';
import { loadCaseById } from '/src/cases/index.ts';
import { SimulatorCore } from '/src/simulator/core/simulatorCore.ts';
import { baseInput } from '/src/simulator/core/baseInput.ts';
import { createWebgl2Renderer } from '/src/simulator/renderer/gpu/webgl2Renderer.ts';
import { colorFrameTimeS } from '/src/simulator/renderer/frameRate.ts';
import * as timingModel from '/src/simulator/renderer/frameRate.ts';
import { colorLinePhaseOffset } from '/src/simulator/doppler/color/colorSweep.ts';
import { computeDopplerBoxBounds } from '/src/simulator/renderer/gpu/deferredDoppler.ts';
import { sampleTable, cycleStateAt } from '/src/simulator/cardiac-cycle/cycleModel.ts';
import { classifyHeart, computeHeartPose, ROOT_EXCURSION } from '/src/simulator/anatomy/heartModel.ts';
import { aorticCuspTip } from '/src/simulator/anatomy/aorticValve.ts';
import { mitralFreeEdge } from '/src/simulator/anatomy/mitralValve.ts';
import { makeSample, Tissue, Structure } from '/src/simulator/anatomy/tissue.ts';
import { sampleFlow } from '/src/simulator/doppler/flow-primitives/flowField.ts';
import { mrJetInitialDirection } from '/src/simulator/doppler/flow-primitives/regurgitantJets.ts';
import { heartToTorso, heartDirToTorso } from '/src/simulator/anatomy/heartFrame.ts';
import { dot, scale, sub } from '/src/core/vec3.ts';
import {
  beamFrameFromPose,
  controlAimingAt,
  nudgedControl,
  poseFromControl,
} from '/src/simulator/probe/pose.ts';

const xyz = (p) => ({ x: p[0], y: p[1], z: p[2] });
const plus = (p, d, a) => ({ x: p.x + a * d.x, y: p.y + a * d.y, z: p.z + a * d.z });
const axisUnit = (p, q) => {
  const d = sub(q, p),
    n = Math.hypot(d.x, d.y, d.z);
  return { x: d.x / n, y: d.y / n, z: d.z / n };
};

// Invert the renderer's published CT-to-cusp map at an actual material point. Independent of the Doppler field.
function nativePoint(model, pose, ed, target) {
  const F = model.gpu().frame,
    w = model.aorticWarp(pose),
    back = model.toReference(pose, ed);
  const p = [...w.centre],
    out = {},
    basis = [F.ex, F.ey, F.ez];
  const point = target.map((t, i) => t - w.o[i]);
  const sc2 = w.m.slice(0, 3).reduce((a, x) => a + x * x, 0);
  const desired = [0, 1, 2].map((j) => point.reduce((s, v, i) => s + v * w.m[3 * i + j], 0) / sc2);
  for (let k = 0; k < 45; k++) {
    const d = p.map((x, i) => x - F.origin[i]);
    const local = basis.map((e) => e.reduce((s, v, i) => s + v * d[i], 0));
    back(...local, out);
    const error = desired.map(
      (v, i) => v - F.origin[i] - out.x * F.ex[i] - out.y * F.ey[i] - out.z * F.ez[i],
    );
    if (Math.hypot(...error) < 0.001) return xyz(p);
    for (let i = 0; i < 3; i++) p[i] += 0.65 * error[i];
  }
  throw Error('No converge el punto material de la cúspide');
}

function landmark(flow, pose, ed, valve) {
  if (valve === 'mr') {
    const tips = [0, 1].map((l) => {
      const p = [0, 0, 0];
      mitralFreeEdge(pose.valves.mitral, l, 0, p);
      p[0] += pose.swingX;
      return flow.anatomy?.mitralImagingPoint(pose, p) ?? p;
    });
    return {
      p: xyz(tips[0].map((a, i) => (a + tips[1][i]) / 2)),
      d: mrJetInitialDirection(flow.mrJetDirRad),
    };
  }
  const t = aorticCuspTip(pose.valves.aortic, pose.valves.root, 0).t;
  const origin = {
    ...flow.avCenter,
    x: flow.avCenter.x + pose.swingX,
    z: flow.avCenter.z + pose.zAnn * ROOT_EXCURSION,
  };
  const map = (s) => {
    const p = plus(origin, flow.avAxis, s);
    return flow.anatomy ? nativePoint(flow.anatomy, pose, ed, [p.x, p.y, p.z]) : p;
  };
  const p = map(t);
  return { p, d: axisUnit(p, map(t - 0.35)) };
}

function projection(frame, sector, { p, d }) {
  const hf = frame.scene.heart.frame,
    b = frame.beam,
    offset = sub(heartToTorso(hf, p), b.origin);
  const direction = heartDirToTorso(hf, d),
    flip = sector.invertLR ? -1 : 1,
    along = dot(offset, b.forward),
    lat = dot(offset, b.lateral);
  const ux = flip * dot(direction, b.lateral),
    uy = dot(direction, b.forward);
  return {
    x: sector.apexX + flip * lat * sector.pxPerCm,
    y: sector.apexY + along * sector.pxPerCm,
    off: dot(offset, b.normal),
    theta: Math.atan2(lat, along),
    ux,
    uy,
    un: dot(direction, b.normal),
    px: sector.pxPerCm,
  };
}

// A contiguous chromatic patch on the receiving side that changes when only this jet is disabled.
// Both signs and aliased colours count. Reject isolated interpolation pixels and upstream convergence.
function measure(a, b, w, h, g, exclusive = false) {
  const r = Math.ceil(1.65 * g.px),
    x0 = Math.max(0, Math.floor(g.x) - r),
    y0 = Math.max(0, Math.floor(g.y) - r);
  const nw = Math.min(w - x0, 2 * r + 1),
    nh = Math.min(h - y0, 2 * r + 1);
  if (nw <= 0 || nh <= 0) return { count: 0, gap: null };
  const mask = new Uint8Array(nw * nh),
    dist = new Float32Array(mask.length);
  for (let y = 0; y < nh; y++)
    for (let x = 0; x < nw; x++) {
      const dx = (x0 + x - g.x) / g.px,
        dy = (y0 + y - g.y) / g.px;
      const len2 = dx * dx + dy * dy + g.off * g.off,
        s = dx * g.ux + dy * g.uy - g.off * g.un;
      if (s < -0.03 || s > 1.6 || len2 - s * s > 0.7 ** 2) continue;
      const i = 4 * ((y + y0) * w + x + x0),
        j = y * nw + x;
      if (exclusive && Math.max(b[i], b[i + 1], b[i + 2]) - Math.min(b[i], b[i + 1], b[i + 2]) > 12)
        continue;
      if (Math.max(a[i], a[i + 1], a[i + 2]) - Math.min(a[i], a[i + 1], a[i + 2]) < 28) continue;
      if (
        Math.max(Math.abs(a[i] - b[i]), Math.abs(a[i + 1] - b[i + 1]), Math.abs(a[i + 2] - b[i + 2])) <
        22
      )
        continue;
      mask[j] = 1;
      dist[j] = Math.sqrt(len2);
    }
  let count = 0,
    gap = Infinity,
    nearest = null;
  for (let j = 0; j < mask.length; j++) {
    if (!mask[j]) continue;
    const pending = [j];
    mask[j] = 0;
    for (let k = 0; k < pending.length; k++) {
      const q = pending[k],
        x = q % nw,
        y = Math.floor(q / nw);
      for (let yy = Math.max(0, y - 1); yy <= Math.min(nh - 1, y + 1); yy++)
        for (let xx = Math.max(0, x - 1); xx <= Math.min(nw - 1, x + 1); xx++) {
          const idx = yy * nw + xx;
          if (mask[idx]) {
            mask[idx] = 0;
            pending.push(idx);
          }
        }
    }
    if (pending.length < Math.max(4, Math.ceil(0.012 * g.px * g.px))) continue;
    count += pending.length;
    for (const i of pending)
      if (dist[i] < gap) {
        gap = dist[i];
        nearest = [x0 + (i % nw), y0 + Math.floor(i / nw)];
      }
  }
  return { count, gap: Number.isFinite(gap) ? gap : null, nearest };
}

function transitions(table, rr) {
  const result = {};
  for (let i = 0; i < table.length; i++) {
    const a = table[i],
      b = table[(i + 1) % table.length];
    if (a > 1 === b > 1) continue;
    const t = ((i + 0.5 + (1 - a) / (b - a)) / table.length) % 1;
    result[a < b ? 'start' : 'stop'] = t * rr;
  }
  return result;
}

export async function capture({
  id, anatomy, valve, persistence, pictures, preset,
  view = valve === 'mr' ? 'a4c' : 'plax',
  analysis = 'neck', framing = '', texture = false,
}) {
  const normal = loadCaseById(id),
    control = structuredClone(normal),
    source = valve + '-jet';
  control.flowPrimitives.push({
    id: 'ablation',
    site: source,
    turbulence: normal.flowPrimitives.find((p) => p.site === source)?.turbulence ?? 0,
    enabled: false,
  });
  const width = 500,
    height = 400;
  const base = baseInput({
    display: { width, height },
    modality: 'color',
    anatomy,
    needStructure: true,
    quality: preset === 'rapid' ? 'medium' : 'high',
    rendererBackend: 'webgl2',
    imageFormation: 'lattice',
  });
  const canonical = analysis === 'signal-canonical';
  if (!canonical) base.settings = { ...base.settings, depthCm: 18, sectorDeg: 84 };
  base.color = {
    ...base.color,
    scaleMps: 0.68,
    persistence,
    boxThetaMinRad: preset === 'rapid' ? -0.15 : -0.29,
    boxThetaMaxRad: preset === 'rapid' ? 0.15 : 0.29,
    boxRMinCm: 3,
    boxRMaxCm: 15.8,
    ...(canonical ? colorBoxForView(view, base.settings.depthCm, base.settings.sectorDeg * Math.PI / 180) : {}),
  };
  const originalColor = base.color;
  const study = framing ? await makeFramingStudy(framing) : null;
  if (framing === 'wide') {
    const half = base.settings.sectorDeg * Math.PI / 360;
    base.color = { ...base.color, boxThetaMinRad: -half, boxThetaMaxRad: half };
  }
  const make = (model) => {
    const surface = new OffscreenCanvas(4, 4),
      gpu = createWebgl2Renderer(surface),
      gl = surface.getContext('webgl2');
    const device = gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL);
    if (!gpu.renderer || !/Metal/.test(device) || /software|swiftshader/i.test(device))
      throw Error(device);
    const core = new SimulatorCore(model, base, {
      createGpu: () => gpu,
      fetchAsset: async (p) => (await fetch('/' + p)).arrayBuffer(),
    });
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    return { core, gl, device, canvas, ctx: canvas.getContext('2d', { willReadFrequently: true }) };
  };
  const pair = [make(normal), make(control)],
    [active, off] = pair,
    core = active.core;
  try {
    await Promise.all(pair.map((x) => x.core.roderoReady()));
    const canon = core.request({
      kind: 'canonicalControl',
      viewId: view,
      ...(valve === 'mr' ? { focus: 'mr' } : {}),
    }).control;
    const ed = computeHeartPose(core.heart, cycleStateAt(core.tables, 0)),
      pose = computeHeartPose(core.heart, cycleStateAt(core.tables, valve === 'mr' ? 0.26 : 0.64));
    const ref = landmark(core.flow, pose, ed, valve),
      b = beamFrameFromPose(poseFromControl(core.thorax, canon));
    const jetDirection = heartDirToTorso(core.heart.frame, ref.d);
    const right = analysis === 'signal-axis'
      ? scale(jetDirection, dot(jetDirection, b.lateral) < 0 ? -1 : 1)
      : b.lateral;
    const center = canonical ? canon : controlAimingAt(
      core.thorax,
      canon.u,
      canon.v,
      heartToTorso(core.heart.frame, ref.p),
      right,
      canon.pressure,
    );
    const frames = [],
      probes = [],
      rr0 = 60 / normal.rhythm.heartRateBpm,
      dt = rr0 / 50;
    let sweep = colorFrameTimeS(core.input.settings, core.input.color);
    for (const [station, angle] of [0, 4, -4, 0].entries()) {
      const probe = angle ? nudgedControl(center, angle, 0) : center;
      probes.push(probe);
      for (const c of pair) c.core.setInput({ ...base, probe });
      let last = -1;
      for (let i = 0; i < (study ? 350 : station === 0 ? 140 : 100); i++) {
        const warm = study && i < 250;
        const show = pair.map((c) => c.core.step(dt, !warm || !!study.observe));
        try {
          if (warm) {
            const a = show[0];
            if (study.observe && a?.bitmap && a.frameId !== last) {
              last = a.frameId;
              active.ctx.drawImage(a.bitmap, 0, 0);
              const fit = study.observe(active.canvas, a, station);
              if (fit) {
                base.color = { ...base.color, ...fit };
                for (const c of pair) c.core.setInput({ ...base, probe });
                sweep = colorFrameTimeS(base.settings, base.color);
              }
            }
            continue;
          }
          if (!show[0] || !show[1]) {
            if (show[0] !== show[1]) throw Error('Relojes diferentes');
            continue;
          }
          const [a, b] = show,
            f = core.cine.newest;
          if (
            a.frameId !== b.frameId ||
            a.timeS !== b.timeS ||
            a.phase !== b.phase ||
            f.frameId !== a.frameId
          )
            throw Error('Adquisiciones no emparejadas');
          if (last === a.frameId) continue;
          last = a.frameId;
          if (station === 0 && i < 40) continue;
          if (
            show.some(
              (e) =>
                !e.bitmap ||
                e.stats.backend !== 'webgl2-procedural' ||
                e.stats.present !== 'gpu' ||
                (anatomy === 'rodero' && !e.stats.anatomy.includes('GPU')),
            )
          )
            throw Error('WebGL2: ' + JSON.stringify(a.stats));
          const im = pair.map((c, j) => {
            c.ctx.drawImage(show[j].bitmap, 0, 0);
            return c.ctx.getImageData(0, 0, width, height).data;
          });
          const mark = landmark(f.flow, f.scene.heartPose, ed, valve),
            g = projection(f, a.sector, mark);
          const box = computeDopplerBoxBounds(f.spec, base.color),
            line = Math.floor((0.5 + g.theta / f.spec.sectorRad) * f.spec.lines);
          const receivers = base.color.parallelReceive ? timingModel.colorReceiveLines(base.color) : 0;
          const phaseOffset = colorLinePhaseOffset(line, box.liMin, box.liMax, sweep, f.tables.rrS, receivers);
          const localPhase = a.phase + phaseOffset,
            table = valve === 'mr' ? f.tables.mrFlowMlps : f.tables.arFlowMlps;
          const q = sampleTable(table, localPhase),
            timing = transitions(table, f.rrS);
          if (
            a.acquisition.color.scaleMps !== base.color.scaleMps ||
            a.acquisition.color.persistence !== persistence ||
            a.acquisition.colorTimeS !== a.timeS
          )
            throw Error(
              JSON.stringify([
                a.acquisition.color.scaleMps,
                base.color.scaleMps,
                a.acquisition.color.persistence,
                persistence,
                a.acquisition.colorTimeS,
                a.timeS,
              ]),
            );
          const local = plus(mark.p, mark.d, 0.18),
            tissue = makeSample(),
            pose = f.scene.heartPose;
          if (f.scene.heartClassifier) f.scene.heartClassifier(local.x, local.y, local.z, tissue);
          else classifyHeart(f.scene.heart, pose, local.x, local.y, local.z, tissue);
          let localSpeed = 0;
          if (tissue.tissue === Tissue.Blood) {
            const flowPair = pair.map((c) => {
              const field = c.core.cine.newest,
                v = { vx: 0, vy: 0, vz: 0, present: 0, dispersion: 0 };
              sampleFlow(
                field.flow,
                field.tables,
                field.scene.heartPose,
                localPhase,
                local.x,
                local.y,
                local.z,
                v,
                tissue.structure,
              );
              return v;
            });
            localSpeed = Math.hypot(...['vx', 'vy', 'vz'].map((k) => flowPair[0][k] - flowPair[1][k]));
          }
          let leafletGap = Infinity;
          for (let l = Math.max(0, line - 35); l <= Math.min(f.spec.lines - 1, line + 35); l++) {
            const th = ((l + 0.5) / f.spec.lines - 0.5) * f.spec.sectorRad;
            for (let n = 0; n < f.spec.samples; n++) {
              const label = a.structure[l * f.spec.samples + n];
              if (
                valve === 'mr'
                  ? label !== Structure.MitralAnterior && label !== Structure.MitralPosterior
                  : label !== Structure.AorticValve
              )
                continue;
              const r = ((n + 0.5) * f.spec.depthCm) / f.spec.samples;
              const dx =
                a.sector.apexX +
                (a.sector.invertLR ? -1 : 1) * a.sector.pxPerCm * r * Math.sin(th) -
                g.x;
              const dy = a.sector.apexY + a.sector.pxPerCm * r * Math.cos(th) - g.y;
              leafletGap = Math.min(leafletGap, Math.hypot(dx / g.px, dy / g.px, g.off));
            }
          }
          const row = {
            localSpeed,
            leafletGap: Number.isFinite(leafletGap) ? leafletGap : null,
            localTissue: tissue.structure,
            station,
            angle,
            beat: a.beatIndex,
            time: a.timeS,
            frame: a.frameId,
            phase: a.phase,
            rr: f.rrS,
            lineOffset: phaseOffset * f.rrS,
            q,
            timing,
            geometry: g,
            valveOpen: valve === 'mr' ? f.scene.heartPose.state.mvOpen : f.scene.heartPose.state.avOpen,
            ...measure(...im, width, height, g),
          };
          if (analysis !== 'neck') {
            row.visibility = measureJetVisibility([f, off.core.cine.newest], a, im, width, height, g, box, sweep);
          }
          if (study) row.framing = framingPixels(im, a, g);
          if (preset === 'rapid') {
            const exclusive = measure(...im, width, height, g, true);
            row.exclusiveCount = exclusive.count;
            row.exclusiveGap = exclusive.gap;
          }
          if (texture) {
            row.rasterHashes = await Promise.all(im.map(async bytes => {
              const digest = await crypto.subtle.digest('SHA-256', bytes);
              return Array.from(new Uint8Array(digest), n => n.toString(16).padStart(2, '0')).join('');
            }));
          }
          if (texture && id === 'aortic-regurgitation-severe') {
            row.image = active.canvas.toDataURL('image/png').split(',')[1];
            row.controlImage = off.canvas.toDataURL('image/png').split(',')[1];
          } else if (pictures) row.image = active.canvas.toDataURL('image/jpeg', 0.92).split(',')[1];
          frames.push(row);
        } finally {
          show.forEach((f, j) => {
            f?.bitmap?.close();
            if (f?.rgba?.byteLength) pair[j].core.recycle(f.rgba);
          });
        }
      }
    }
    return {
      id,
      anatomy,
      valve,
      view,
      preset,
      analysis,
      width,
      height,
      device: active.device,
      center,
      probes,
      settings: base.settings,
      color: base.color,
      ...(study ? { framing, originalColor, changes: study.changes } : {}),
      sweep,
      dt,
      frames,
    };
  } finally {
    for (const c of pair) {
      c.core.dispose();
      c.gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  }
}
