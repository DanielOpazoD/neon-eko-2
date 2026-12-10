import { HeartFrameBeam } from '/src/simulator/core/colorFieldDriver.ts';
import { Tissue } from '/src/simulator/anatomy/tissue.ts';
import { sampleFlow } from '/src/simulator/doppler/flow-primitives/flowField.ts';
import { colorLinePhaseOffset, wrapPhase } from '/src/simulator/doppler/color/colorSweep.ts';
import * as timingModel from '/src/simulator/renderer/frameRate.ts';

// The region is selected from blood, the independently registered valve and the pre-estimator
// axial velocity difference between the two consoles. No displayed colour selects its denominator.
export function measureJetVisibility(frames, presented, images, width, height, g, box, sweep) {
  const [f] = frames;
  const { spec } = f;
  const color = presented.acquisition.color;
  const receivers = color.parallelReceive ? timingModel.colorReceiveLines(color) : 0;
  const hb = new HeartFrameBeam(f.scene.heart, f.beam, spec, color);
  const velocities = frames.map(() => ({ vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 }));
  const result = { samples: 0, vivid: 0, chromaSum: 0, axialSum: 0, slowSamples: 0, slowVivid: 0 };
  for (let li = box.liMin; li <= box.liMax; li++) {
    hb.line(li);
    const theta = ((li + 0.5) / spec.lines - 0.5) * spec.sectorRad;
    const phase = wrapPhase(f.phase + colorLinePhaseOffset(li, box.liMin, box.liMax, sweep, f.rrS, receivers));
    for (let si = box.siMin; si <= box.siMax; si++) {
      const i = li * spec.samples + si;
      if (f.colorTissue[i] !== Tissue.Blood) continue;
      const r = ((si + 0.5) * spec.depthCm) / spec.samples;
      const x =
        presented.sector.apexX + (presented.sector.invertLR ? -1 : 1) * g.px * r * Math.sin(theta);
      const y = presented.sector.apexY + g.px * r * Math.cos(theta);
      const dx = (x - g.x) / g.px,
        dy = (y - g.y) / g.px;
      const s = dx * g.ux + dy * g.uy - g.off * g.un;
      if (s < 0.05 || s > 2.5 || dx * dx + dy * dy + g.off * g.off - s * s > 1.1 ** 2) continue;
      const ix = Math.round(x),
        iy = Math.round(y);
      if (ix < 0 || ix >= width || iy < 0 || iy >= height) continue;
      const v = frames.map((cf, j) => {
        const v = velocities[j];
        sampleFlow(
          cf.flow,
          cf.tables,
          cf.scene.heartPose,
          phase,
          hb.ox + r * hb.dx,
          hb.oy + r * hb.dy,
          hb.oz + r * hb.dz,
          v,
          presented.structure[i],
        );
        return -((hb.ax ?? hb.dx) * v.vx + (hb.ay ?? hb.dy) * v.vy + (hb.az ?? hb.dz) * v.vz);
      });
      const axial = Math.abs(v[0] - v[1]);
      const k = 4 * (iy * width + ix);
      const [on, off] = images;
      const chroma = Math.max(on[k], on[k + 1], on[k + 2]) - Math.min(on[k], on[k + 1], on[k + 2]);
      if (Math.max(Math.abs(v[0]), Math.abs(v[1])) < 0.04) {
        result.slowSamples++;
        if (chroma >= 80) result.slowVivid++;
      }
      if (axial < 0.5) continue;
      result.samples++;
      result.axialSum += Math.abs(v[0]);
      result.chromaSum += chroma;
      const delta = Math.max(...[0, 1, 2].map((c) => Math.abs(on[k + c] - off[k + c])));
      if (chroma >= 80 && delta >= 22) result.vivid++;
    }
  }
  return result;
}
