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
    t.mitralOpenS + t.eAccelS * 0.45,
    peak,
    peak + t.eDecelS * 0.22,
    peak + t.eDecelS * 0.42,
    peak + t.eDecelS * 0.65,
    peak + t.eDecelS * 0.85,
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

  // Guard the posterior/inferior basal LV wall rim at end-systole (maximal annular descent / MAPSE):
  // sample the P1–P2–P3 posterior hinge arc displaced slightly outward into the posterior basal wall
  // (scaling modestly with LA dilation in the analytic heart, where an enlarged LA sits directly behind
  // the posterior basal myocardium), while favouring lower anteroposterior obliquity |n · ey| so the plane
  // simultaneously keeps the inferior LV wall intact in systole and both leaflets in-plane through early filling.
  const esPhase = Math.min(t.ejectionEndS / beat.rrS, 0.99);
  const esPose = computeHeartPose(heart, cycleStateAt(beat, esPhase));
  const esMv = esPose.valves.mitral;
  const ezTorso = sub(heartToTorso(heart.frame, v3(0, 0, 1)), heartToTorso(heart.frame, v3(0, 0, 0)));
  const eyTorso = sub(heartToTorso(heart.frame, v3(0, 1, 0)), heartToTorso(heart.frame, v3(0, 0, 0)));
  const laExtraCm = Math.min(0.75, 0.60 * Math.max(0, heart.anatomy.la.apDiameterCm - 3.6));
  const radialOutCm = volume ? 0 : 0.25 + laExtraCm;
  const systolicPosteriorGuards: Vec3[] = [];
  for (const span of [-0.5, 0, 0.35]) {
    const p: [number, number, number] = [0, 0, 0];
    mitralLeafletPoint(esMv, 1, span, 0, p);
    const dx = p[0] - esMv.cx;
    const dy = p[1] - esMv.cy;
    const r = Math.hypot(dx, dy) || 1;
    const guard: [number, number, number] = [
      p[0] + esPose.swingX + (dx / r) * radialOutCm,
      p[1] + (dy / r) * radialOutCm,
      esPose.zAnn,
    ];
    const q = volume?.mitralImagingPoint(esPose, guard) ?? guard;
    systolicPosteriorGuards.push(sub(heartToTorso(heart.frame, v3(...q)), origin));
  }

  let best = base;
  let bestScore = -Infinity;
  for (const turn of [0, -3, 3, -6, 6]) {
    for (let tilt = -12; tilt <= 8; tilt += 0.5) {
      const candidate = nudgedControl(base, tilt, turn);
      const { normal } = beamFrameFromPose(poseFromControl(thorax, candidate));
      const apicalSign = dot(normal, ezTorso) >= 0 ? 1 : -1;
      let minSystolicClearanceCm = Infinity;
      for (const gp of systolicPosteriorGuards) {
        const cl = -dot(gp, normal) * apicalSign;
        if (cl < minSystolicClearanceCm) minSystolicClearanceCm = cl;
      }
      const apObliquity = Math.abs(dot(normal, eyTorso));
      const widths = surfaces.map(([a, p]) => Math.min(coverage(a, normal), coverage(p, normal)));
      const [anterior, posterior] = surfaces[1]!;
      const tips = Math.min(coverage(anterior, normal, 2), coverage(posterior, normal, 2));
      const duration = widths.reduce((sum, w) => sum + Math.min(1, 2 * w), 0) / widths.length;
      const earlyFilling = widths.reduce((sum, w) => sum + w, 0) / widths.length;
      const laIntrusionCm = Math.max(0, -minSystolicClearanceCm);
      const score =
        0.7 * duration +
        0.6 * earlyFilling -
        2 * Math.max(0, 0.46 - widths[1]!) +
        0.14 * tips -
        6.0 * laIntrusionCm -
        0.9 * apObliquity -
        0.0005 * turn * turn -
        0.00008 * tilt * tilt;
      if (score > bestScore) {
        best = candidate;
        bestScore = score;
      }
    }
  }
  return { ...best, grip: gripAt(best) };
}
