import { dot, sub, v3, type Vec3 } from '@/core/vec3';
import { anchorsCached } from '@/simulator/anatomy/anchors';
import { classifyHeart, computeHeartPose, heartToTorso, type HeartModel } from '@/simulator/anatomy/heartModel';
import { LA_FLOOR_Y_CM } from '@/simulator/anatomy/laGeometry';
import { mitralLeafletPoint, rheumaticDomingFactor } from '@/simulator/anatomy/mitralValve';
import type { ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, gripAt, nudgedControl, poseFromControl, type ProbeControl } from '@/simulator/probe/pose';

type Fibre = Vec3[];
type Leaflets = [Fibre[], Fibre[]];

// A fibre can pass through the plane between two profile vertices. Test its full
// signed interval, with a soft margin matching the actual leaflet thickness (≥ 1 mm;
// thicker in calcific mitral stenosis so the optimizer sees the real posterior leaflet).
function coverage(fibres: Fibre[], normal: Vec3, first = 0, marginCm = 0.1): number {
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
    total += Math.max(0, 1 - miss / marginCm);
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
): ProbeControl {
  const { origin } = beamFrameFromPose(poseFromControl(thorax, base));
  const t = beat.timings;
  const peak = t.mitralOpenS + t.eAccelS;
  // Cap the post-peak sampling span inside diastole before mitral closure: in severe MS the
  // prolonged deceleration time exceeds the beat duration and otherwise clamps 4/6 samples to 0.99.
  const eSpan = Math.max(0.04, Math.min(t.eDecelS, beat.rrS * 0.92 - peak));
  const times = [
    t.mitralOpenS + t.eAccelS * 0.45,
    peak,
    peak + eSpan * 0.22,
    peak + eSpan * 0.42,
    peak + eSpan * 0.65,
    peak + eSpan * 0.85,
  ];
  let leafletMarginCm = 0.1;
  const surfaces = times.map((time): Leaflets => {
    const phase = Math.min(time / beat.rrS, 0.99);
    const pose = computeHeartPose(heart, cycleStateAt(beat, phase));
    leafletMarginCm = Math.max(leafletMarginCm, pose.valves.mitral.thickness);
    const pair: Leaflets = [[], []];
    for (const side of [0, 1] as const) {
      for (const span of [-0.8, -0.55, -0.3, 0, 0.3, 0.55, 0.8]) {
        const fibre = [0, 1 / 3, 2 / 3, 1].map((along) => {
          const p: [number, number, number] = [0, 0, 0];
          mitralLeafletPoint(pose.valves.mitral, side, span, along, p);
          p[0] += pose.swingX;
          return sub(heartToTorso(heart.frame, v3(...p)), origin);
        });
        pair[side].push(fibre);
      }
    }
    return pair;
  });

  // Guard the exact apical frontier of LaCavity behind the posterior/inferior mitral rim across
  // the entire systolic-to-IVRT window (mid-ejection through mitral opening, capturing post-AV-closure
  // shortening in MR). Probe classifyHeart directly on the posterior-inferior band behind the
  // annulus so every pathology (dilated LA, concentric LVH, MS, HFrEF, HOCM) gets its exact true
  // 3D LA cavity frontier with zero overshoot.
  const ezTorso = sub(heartToTorso(heart.frame, v3(0, 0, 1)), heartToTorso(heart.frame, v3(0, 0, 0)));
  const eyTorso = sub(heartToTorso(heart.frame, v3(0, 1, 0)), heartToTorso(heart.frame, v3(0, 0, 0)));
  const ejDur = Math.max(0.02, t.ejectionEndS - t.ejectionStartS);
  const ivrtDur = Math.max(0, t.mitralOpenS - t.ejectionEndS);
  const systolicTimes = [
    t.ejectionStartS + ejDur * 0.55,
    t.ejectionStartS + ejDur * 0.80,
    t.ejectionEndS,
    t.ejectionEndS + ivrtDur * 0.45,
    Math.max(t.ejectionEndS, t.mitralOpenS - 0.004),
  ];
  const systolicPosteriorGuards: Vec3[] = [];
  const systolicRaGuards: Vec3[] = [];
  const sample = makeSample();
  const A = anchorsCached(heart);
  for (const sTime of systolicTimes) {
    const sPhase = Math.min(sTime / beat.rrS, 0.99);
    const sPose = computeHeartPose(heart, cycleStateAt(beat, sPhase));
    const sMv = sPose.valves.mitral;
    const xLo = Math.min(sMv.cx - 1.6, A.laCenter.x - A.laR.x * 1.15);
    const xHi = Math.max(sMv.cx + 2.2, A.laCenter.x + A.laR.x * 1.25);
    const yLo = LA_FLOOR_Y_CM;
    const yHi = Math.max(yLo + 0.4, sMv.cy + 0.25);
    for (let ix = 0; ix < 10; ix++) {
      const hx = xLo + (ix / 9) * (xHi - xLo);
      // Resolve the posterior shoulder between the LA floor and the
      // annulus. A coarse guard can miss it and favour a more basal cut
      // when the curved leaflet tips improve diastolic coverage.
      const posteriorIntervals = 7;
      for (let iy = 0; iy <= posteriorIntervals; iy++) {
        const hy = yLo + (iy / posteriorIntervals) * (yHi - yLo);
        // Find the most-apical z (largest hz) inside LaCavity at (hx, hy)
        let zIn = -99;
        for (let iz = 0; iz < 10; iz++) {
          const hz = sPose.zAnn - 1.6 + (iz / 9) * 2.1;
          if (classifyHeart(heart, sPose, hx, hy, hz, sample) && sample.structure === Structure.LaCavity) {
            zIn = hz;
          }
        }
        if (zIn > -50) {
          let lo = zIn;
          let hi = zIn + 0.30;
          for (let it = 0; it < 5; it++) {
            const mid = 0.5 * (lo + hi);
            if (classifyHeart(heart, sPose, hx, hy, mid, sample) && sample.structure === Structure.LaCavity) {
              lo = mid;
            } else {
              hi = mid;
            }
          }
          systolicPosteriorGuards.push(sub(heartToTorso(heart.frame, v3(hx, hy, lo)), origin));
        }
      }
    }
    // Guard the apical frontier of RaCavity & TricuspidValve on the right-inferior side across
    // both systole and early filling (including the descended/open tricuspid annulus up to
    // zAnn + 2.6 cm) so oblique PSAX-MV cuts never clip backward into an "AD/VT cyst" beside the
    // inferior septum on any case (normal, PH, inferior-RWMA, MS, etc.).
    if (sTime === systolicTimes[0] || sTime === systolicTimes[2] || sTime === systolicTimes[4]) {
      const radius = sPose.valves.tvRing[3];
      const wideRing = radius >= 1.8;
      const intersectsInlet = (x: number, y: number, z: number) =>
        classifyHeart(heart, sPose, x, y, z, sample) &&
          (sample.structure === Structure.RaCavity || (wideRing && sample.structure === Structure.TricuspidValve));
      const rxLo = Math.min(A.tvCenter.x - 1.0, A.raCenter.x - A.raR.x * 1.15);
      const rxHi = Math.min(sMv.cx - 1.0, A.raCenter.x + A.raR.x * 0.95);
      const ryLo = A.raCenter.y - A.raR.y * 1.05;
      const ryHi = Math.max(A.tvCenter.y + 0.65, A.raCenter.y + A.raR.y * 0.65);
      const nx = wideRing ? 14 : 6, ny = wideRing ? 12 : 5;
      for (let ix = 0; ix <= nx; ix++) {
        const hx = rxLo + (ix / nx) * (rxHi - rxLo);
        for (let iy = 0; iy <= ny; iy++) {
          const hy = ryLo + (iy / ny) * (ryHi - ryLo);
          let zIn = -99;
          for (let iz = 0; iz < 8; iz++) {
            const hz = sPose.zAnn + 0.2 + (iz / 7) * 2.5;
            if (intersectsInlet(hx, hy, hz)) {
              zIn = hz;
            }
          }
          if (zIn > -50) {
            let lo = zIn;
            let hi = zIn + 0.35;
            for (let it = 0; it < 3; it++) {
              const mid = 0.5 * (lo + hi);
              if (intersectsInlet(hx, hy, mid)) {
                lo = mid;
              } else {
                hi = mid;
              }
            }
            systolicRaGuards.push(sub(heartToTorso(heart.frame, v3(hx, hy, lo)), origin));
          }
        }
      }
    }
  }
  // Guard peak-E RaCavity (not open diastolic TV leaflets, which extend to ES mitral coaptation depth).
  {
    const ePhase = Math.min(times[1]! / beat.rrS, 0.99);
    const ePose = computeHeartPose(heart, cycleStateAt(beat, ePhase));
    const eMv = ePose.valves.mitral;
    const rxLo = Math.min(A.tvCenter.x - 1.0, A.raCenter.x - A.raR.x * 1.15);
    const rxHi = Math.min(eMv.cx - 1.0, A.raCenter.x + A.raR.x * 0.95);
    const ryLo = A.raCenter.y - A.raR.y * 1.05;
    const ryHi = Math.max(A.tvCenter.y + 0.65, A.raCenter.y + A.raR.y * 0.65);
    for (let ix = 0; ix <= 6; ix++) {
      const hx = rxLo + (ix / 6) * (rxHi - rxLo);
      for (let iy = 0; iy <= 5; iy++) {
        const hy = ryLo + (iy / 5) * (ryHi - ryLo);
        let zIn = -99;
        for (let iz = 0; iz < 8; iz++) {
          const hz = ePose.zAnn + 0.2 + (iz / 7) * 2.5;
          if (classifyHeart(heart, ePose, hx, hy, hz, sample) && sample.structure === Structure.RaCavity) {
            zIn = hz;
          }
        }
        if (zIn > -50) {
          systolicRaGuards.push(sub(heartToTorso(heart.frame, v3(hx, hy, zIn)), origin));
        }
      }
    }
  }

  // Restricted/domed stenotic leaflets (rheumaticDomingFactor > 0, i.e. maxOpeningDeg < 52°)
  // extend less far apically into the LV: align the stenotic threshold with rheumaticDomingFactor
  // (keeping dilated HFrEF at 55° at full mobility 1.0) and add a mid-diastolic mid-to-tip coverage
  // term (`first = 1`) so severe MS keeps both leaflets in-plane for MVA planimetry (Baumgartner
  // EAE/ASE 2009; ACC/AHA 2020 severe MS <= 1.5 cm²).
  const stenotic = rheumaticDomingFactor(heart.anatomy.mitral.maxOpeningDeg);
  const openMobility = 1 - stenotic;
  const [anteriorPeak, posteriorPeak] = surfaces[1]!;
  const midSurface = stenotic > 0 && surfaces.length > 4 ? surfaces[4]! : null;
  // Closed end-systolic mitral coaptation surface: rewards planes that retain the systolic
  // closure line in PSAX-MV FIN SIST without admitting posterior LA cavity intrusion.
  const esPose = computeHeartPose(heart, cycleStateAt(beat, Math.min(t.ejectionEndS / beat.rrS, 0.99)));
  const esCoaptShift =
    stenotic <= 0 && heart.anatomy.mitral.prolapse === 0 && heart.anatomy.mitral.samSeverity === 0 ? 0.12 : 0;
  const esSurface: Leaflets = [[], []];
  for (const side of [0, 1] as const) {
    for (const span of [-0.6, -0.3, 0, 0.3, 0.6]) {
      const fibre = [1 / 3, 2 / 3, 1].map((along) => {
        const p: [number, number, number] = [0, 0, 0];
        mitralLeafletPoint(esPose.valves.mitral, side, span, along, p);
        p[0] += esPose.swingX;
        p[2] -= esCoaptShift * along;
        return sub(heartToTorso(heart.frame, v3(...p)), origin);
      });
      esSurface[side].push(fibre);
    }
  }

  let best = base;
  let bestScore = -Infinity;
  const dilatedLv = heart.anatomy.lv.eddCm >= 5.5;
  const turns = stenotic <= 0 && dilatedLv ? [0, -3, 3, -6] : [0, -3, 3, -6, 6];
  if (esPose.valves.tvRing[3] >= 1.8) turns.push(-7, -8, -9);
  for (const turn of turns) {
    for (let tilt = -12; tilt <= 8; tilt += 0.25) {
      const candidate = nudgedControl(base, tilt, turn);
      const { normal } = beamFrameFromPose(poseFromControl(thorax, candidate));
      const apicalSign = dot(normal, ezTorso) >= 0 ? 1 : -1;
      const laMarginCm = 0.05;
      let maxLaIntrusionCm = 0;
      let sumLaIntrusionCm = 0;
      for (const gp of systolicPosteriorGuards) {
        const cl = -dot(gp, normal) * apicalSign;
        const intr = Math.max(0, laMarginCm - cl);
        if (intr > maxLaIntrusionCm) maxLaIntrusionCm = intr;
        sumLaIntrusionCm += intr;
      }
      const meanLaIntrusionCm =
        systolicPosteriorGuards.length > 0 ? sumLaIntrusionCm / systolicPosteriorGuards.length : 0;
      let maxRaIntrusionCm = 0;
      let sumRaIntrusionCm = 0;
      for (const gp of systolicRaGuards) {
        const cl = -dot(gp, normal) * apicalSign;
        const intr = Math.max(0, 0.04 - cl);
        if (intr > maxRaIntrusionCm) maxRaIntrusionCm = intr;
        sumRaIntrusionCm += intr;
      }
      const meanRaIntrusionCm =
        systolicRaGuards.length > 0 ? sumRaIntrusionCm / systolicRaGuards.length : 0;
      const apObliquity = Math.abs(dot(normal, eyTorso));
      const widths = surfaces.map(([a, p]) =>
        Math.min(coverage(a, normal, 0, leafletMarginCm), coverage(p, normal, 0, leafletMarginCm)),
      );
      const tips = Math.min(
        coverage(anteriorPeak, normal, 2, leafletMarginCm),
        coverage(posteriorPeak, normal, 2, leafletMarginCm),
      );
      const duration = widths.reduce((sum, w) => sum + Math.min(1, 2 * w), 0) / widths.length;
      const earlyFilling = widths.reduce((sum, w) => sum + w, 0) / widths.length;
      const midTips = midSurface
        ? Math.min(
            coverage(midSurface[0], normal, 1, leafletMarginCm),
            coverage(midSurface[1], normal, 1, leafletMarginCm),
          )
        : 0;
      const esCoapt = Math.min(
        coverage(esSurface[0], normal, 0, Math.max(0.14, leafletMarginCm)),
        coverage(esSurface[1], normal, 0, Math.max(0.14, leafletMarginCm)),
      );
      const score =
        // Prefer sustained two-leaflet coverage to a single favourable
        // frame. A small change in atrial timing can otherwise move the
        // cut off the tips during the E deceleration.
        1.6 * duration +
        0.6 * earlyFilling -
        2 * Math.max(0, 0.46 - widths[1]!) +
        0.14 * tips +
        (stenotic <= 0 && maxLaIntrusionCm <= 0.04 ? 1.05 * esCoapt : 0) +
        0.48 * stenotic * midTips -
        (0.32 + 5.68 * openMobility * openMobility) * maxLaIntrusionCm -
        ((3.0 + 4.0 * openMobility) * meanLaIntrusionCm + (1160.0 - 160.0 * openMobility) * meanLaIntrusionCm * meanLaIntrusionCm) -
        (stenotic <= 0 ? 2.8 * maxRaIntrusionCm + 8.0 * meanRaIntrusionCm + 450.0 * meanRaIntrusionCm * meanRaIntrusionCm : 0) -
        (0.9 + 0.08 * stenotic) * apObliquity -
        // Keep fused commissures in short axis. An oblique turn can
        // expose a leaflet belly while missing the stenotic orifice.
        (stenotic > 0 ? 0.0005 + 0.0015 * stenotic : dilatedLv ? 0.002 : 0.0003) * turn * turn -
        0.00008 * tilt * tilt;
      if (score > bestScore) {
        best = candidate;
        bestScore = score;
      }
    }
  }
  // At a fused orifice favour the basal half of the winning angular
  // cell. The moving tips otherwise leave the plane during deceleration.
  if (stenotic > 0) best = nudgedControl(best, 0.16 * stenotic, 0);
  return { ...best, grip: gripAt(best) };
}
