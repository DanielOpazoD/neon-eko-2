import { dot, sub, v3, type Vec3 } from '@/core/vec3';
import { computeHeartPose, heartToTorso, type HeartModel } from '@/simulator/anatomy/heartModel';
import { mitralLeafletPoint } from '@/simulator/anatomy/mitralValve';
import type { ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import type { VolumeHeart } from '@/simulator/anatomy/volumeHeart';
import { cycleStateAt, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, gripAt, nudgedControl, poseFromControl, type ProbeControl } from '@/simulator/probe/pose';

type Fibre = Vec3[];
type Leaflets = [Fibre[], Fibre[]];
export type MitralImagingGeometry = Pick<VolumeHeart, 'mitralImagingPoint'>;

// A fibre can pass through the plane between two profile vertices. Test its full
// signed interval, with a soft margin of one leaflet thickness (about 1 mm).
function coverage(fibres: Fibre[], normal: Vec3, first = 0): number {
  let total = 0;
  for (const fibre of fibres) {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = first; i < fibre.length; i++) {
      const d = dot(fibre[i]!, normal);
      lo = Math.min(lo, d);
      hi = Math.max(hi, d);
    }
    const miss = Math.max(0, lo, -hi);
    total += Math.max(0, 1 - miss / 0.1);
  }
  return total / fibres.length;
}

/** Choose one physical short-axis cut for the whole cine from the moving mitral leaflets.
 * Manual probe motion remains free to cross the annulus or pass apically beyond the tips.
 */
export function mitralShortAxisControl(
  base: ProbeControl,
  heart: HeartModel,
  thorax: ThoraxModel,
  beat: BeatTables,
  volume?: MitralImagingGeometry,
): ProbeControl {
  const { origin } = beamFrameFromPose(poseFromControl(thorax, base));
  const t = beat.timings;
  const peak = t.mitralOpenS + t.eAccelS;
  const times = [
    peak, peak + t.eDecelS * 0.35, peak + t.eDecelS * 0.75,
    (peak + beat.rrS) / 2, (t.ejectionStartS + t.ejectionEndS) / 2, t.ejectionEndS,
  ];
  const surfaces = times.map((time): Leaflets => {
    const phase = Math.min(time / beat.rrS, 0.99);
    const pose = computeHeartPose(heart, cycleStateAt(beat, phase));
    const pair: Leaflets = [[], []];
    for (const side of [0, 1] as const) {
      for (const span of [-0.8, -0.55, -0.3, 0, 0.3, 0.55, 0.8]) {
        const fibre = [0, 1 / 3, 2 / 3, 1].map((along) => {
          const p: [number, number, number] = [0, 0, 0];
          mitralLeafletPoint(pose.valves.mitral, side, span, along, p);
          p[0] += pose.swingX;
          const q = volume?.mitralImagingPoint(pose, p) ?? p;
          return sub(heartToTorso(heart.frame, v3(...q)), origin);
        });
        pair[side].push(fibre);
      }
    }
    return pair;
  });
  let best = base;
  let bestScore = -Infinity;
  for (const turn of [0, -3, 3, -6, 6, -9, 9]) {
    for (let tilt = -10; tilt <= 10; tilt += 0.5) {
      const candidate = nudgedControl(base, tilt, turn);
      const { normal } = beamFrameFromPose(poseFromControl(thorax, candidate));
      const widths = surfaces.map(([a, p]) => Math.min(coverage(a, normal), coverage(p, normal)));
      const [anterior, posterior] = surfaces[0]!;
      const tips = Math.min(coverage(anterior, normal, 2), coverage(posterior, normal, 2));
      // Prefer seeing both leaflets across phases. At peak E require about half the fan
      // (three of seven fibres) and favour its distal third. Small corrections win ties.
      const duration = widths.reduce((sum, w) => sum + Math.min(1, 2 * w), 0) / widths.length;
      const score = duration - 2 * Math.max(0, 0.46 - widths[0]!) + 0.1 * tips
        - 0.00025 * turn * turn - 0.00008 * tilt * tilt;
      if (score > bestScore) {
        best = candidate;
        bestScore = score;
      }
    }
  }
  return { ...best, grip: gripAt(best) };
}
