import { aliasVelocity } from '@/clinical/formulas';
import { Tissue } from '@/simulator/anatomy/tissue';
import {
  COLOR_THRESHOLD,
  colorBloomSamples,
  colorSignalPowerAt,
  DOPPLER_SHADOW_TRANSMISSION,
  type ColorSettings,
} from '@/simulator/doppler/color/colorDoppler';
import {
  CLUTTER_BLOOD_RATIO_POW,
  CLUTTER_SIGMA_V_MPS,
  colorScratch,
  kasaiEstimate,
  colorPacketStrength,
  VALVE_CLUTTER_RATIO_POW,
  type ColorEstimate,
} from '@/simulator/doppler/color/kasaiEstimator';
import {
  DEFAULT_COLOR_SMOOTHING,
  encodeColorBreakthroughPower,
} from '@/simulator/doppler/color/spatiotemporalFilter';
import type { MmodeLine } from '../mmodeStrip';

/**
 * A traced line as the colour M-mode column reads it: the M-mode line with, in colour M-mode, the headroom of each frame
 * sample's echo power over its calibrated power (`colorPowerHeadroom` of the line's own transmission, depth and
 * frequency; cmmVelocitySampler.ts), which the console's power eats first. Absent: no headroom, the power scales every
 * sample.
 */
export interface CmmLine extends MmodeLine {
  powerHeadroom?: Float32Array | null;
}

interface CmmPrevBloodState {
  col: number;
  serial: number;
  /** Un-encoded base blood power (0..1) of the previous column (0 for clutter/empty) so gainDb > 4 dB keeps smoothing. */
  bloodPow: Float32Array;
}

const prevBloodPowByStrip = new WeakMap<Float32Array, CmmPrevBloodState>();

/**
 * Writes column `col` of the colour M-mode strip ([sample × cols + col]) from the traced line using the
 * full 8-pulse Kasai estimator (`kasaiEstimate`), identical in physics to 2D Color Doppler: acoustic shadow
 * gating, gain-driven blood blooming, blood vs myocardial/valve tissue clutter classes, 3-basis orthonormal
 * Legendre regression wall filtering (periodic in PRF), axial [1 2 1] resolution-cell autocorrelation averaging,
 * noise coherence gating, Nyquist aliasing, and tissue-write-priority breakthrough encoding.
 * `signalPower` is the factor the console's transmit power puts on the line's colour echoes (`colorSignalPowerGain`, 1 at
 * full power), applied here, through each sample's headroom (colorSignalPowerAt), and not to the cached traced line, whose
 * transmission the shadow test reads: as in the 2D colour, a lower power thins the colour from the far end.
 */
export function writeCmmColumn(
  line: CmmLine,
  samples: number,
  color: ColorSettings,
  columnSerial: number,
  estimate: ColorEstimate,
  col: number,
  cols: number,
  cmm: Float32Array,
  cmmVar: Float32Array | null,
  cmmPow: Float32Array | null,
  signalPower = 1,
): void {
  const v = line.velocity;
  const sig = line.sigmaV;
  const tr = line.relTrans;
  const vw = line.wallVelocity;
  const ti = line.tissue;
  const headroom = line.powerHeadroom;
  const gainLin = Math.pow(10, color.gainDb / 20);
  const bloomSamples = colorBloomSamples(color.gainDb);

  const cellV = colorScratch('cmmCellV', samples).fill(NaN);
  const cellSigmaV = colorScratch('cmmCellSigmaV', samples).fill(0);
  const cellRel = colorScratch('cmmCellRel', samples).fill(0);
  const cellClass = colorScratch('cmmCellClass', samples).fill(0);

  const minRel = line.shadowGated ? 0 : DOPPLER_SHADOW_TRANSMISSION;
  for (let si = 0; si < samples; si++) {
    const rel = tr ? tr[si]! : 1;
    if (!(rel > 0) || rel < minRel) continue;

    let isBlood: boolean;
    let isClutterTissue: boolean;
    if (ti) {
      const tId = ti[si]!;
      isBlood = tId === Tissue.Blood;
      if (!isBlood && bloomSamples > 0) {
        for (let d = 1; d <= bloomSamples && !isBlood; d++) {
          if (si - d >= 0 && ti[si - d] === Tissue.Blood) isBlood = true;
          if (!isBlood && si + d < samples && ti[si + d] === Tissue.Blood) isBlood = true;
        }
      }
      isClutterTissue = tId === Tissue.Myocardium || tId === Tissue.Valve;
    } else {
      const vRaw = v ? v[si]! : NaN;
      isBlood = vRaw === vRaw;
      isClutterTissue = !isBlood && vw != null && Math.abs(vw[si]!) > 1e-4;
    }

    const vRaw = v ? v[si]! : NaN;
    // the console's power on the echo, not on the noise, as far as the sample's headroom (decision 361); exactly ×1 at
    // full power. The shadow test above stays on the transmission
    const powerAt = signalPower >= 1 ? 1 : colorSignalPowerAt(signalPower, headroom ? headroom[si]! : 1);
    if (isBlood && vRaw === vRaw) {
      cellV[si] = color.invert ? -vRaw : vRaw;
      cellSigmaV[si] = sig ? sig[si]! : 0;
      cellRel[si] = Math.min(1, rel) * powerAt;
      cellClass[si] = 1;
    } else if (isClutterTissue && vw && Math.abs(vw[si]!) > 1e-4) {
      const wv = vw[si]!;
      const clutterPow = ti && ti[si] === Tissue.Valve ? VALVE_CLUTTER_RATIO_POW : CLUTTER_BLOOD_RATIO_POW;
      cellV[si] = color.invert ? -wv : wv;
      cellSigmaV[si] = CLUTTER_SIGMA_V_MPS;
      cellRel[si] = Math.min(1, rel) * clutterPow * powerAt;
      cellClass[si] = 0.5;
    }
  }

  const kasai = kasaiEstimate(
    cellV,
    cellSigmaV,
    cellRel,
    columnSerial,
    0,
    1,
    samples,
    color.scaleMps,
    color.wallFilterMps,
    estimate,
    cellClass,
  );

  const sm = Math.max(0, Math.min(1, color.smoothing ?? DEFAULT_COLOR_SMOOTHING));
  const usePrevCol = columnSerial > 0 && color.persistence > 0 && sm > 0 && cols > 1;
  const prevCol = usePrevCol ? (col - 1 + cols) % cols : -1;
  const pCmm = usePrevCol ? Math.min(0.45, color.persistence * 0.55 * (0.4 + 0.6 * sm)) : 0;
  const scale = Math.max(1e-3, color.scaleMps);
  const kPhi = Math.PI / scale;
  const invKPhi = scale / Math.PI;

  let prevState = prevBloodPowByStrip.get(cmm);
  if (!prevState || prevState.bloodPow.length !== samples) {
    prevState = { col: -1, serial: -1, bloodPow: new Float32Array(samples) };
    prevBloodPowByStrip.set(cmm, prevState);
  }
  const hasPrevBloodPow =
    usePrevCol && prevState.col === prevCol && prevState.serial === columnSerial - 1;
  const bloodPowBuf = prevState.bloodPow;

  for (let si = 0; si < samples; si++) {
    const prevBloodPow = hasPrevBloodPow ? bloodPowBuf[si]! : -1;
    const idx = si * cols + col;
    const cls = cellClass[si]!;
    const kv = kasai.velocity[si]!;
    if (cls >= 0.25 && kv === kv) {
      let pow = colorPacketStrength(kasai.power[si]!, kasai.coherence[si]!, gainLin, kasai.passband[si]!, COLOR_THRESHOLD);
      if (pow >= COLOR_THRESHOLD) {
        let vOut = aliasVelocity(kv, scale, color.baselineShiftMps);
        let varOut = kasai.variance[si]!;
        // Gentle aliasing-safe circular inter-column smoothing on continuous blood pools for crisp CMM Vp slopes.
        // Uses un-encoded previous blood power so gainDb > 4 dB breakthrough (> 1.0) never disables smoothing
        // while still excluding wall/valve clutter (stored as 0 in bloodPowBuf).
        if (usePrevCol && cls >= 0.75) {
          const prevIdx = si * cols + prevCol;
          const prevV = cmm[prevIdx]!;
          const prevPow =
            prevBloodPow >= 0
              ? prevBloodPow
              : cmmPow
                ? cmmPow[prevIdx]! <= 1.0
                  ? cmmPow[prevIdx]!
                  : 0
                : 1;
          if (prevV === prevV && prevPow > 0) {
            const a1 = (vOut - color.baselineShiftMps) * kPhi;
            const a0 = (prevV - color.baselineShiftMps) * kPhi;
            const re = (1 - pCmm) * pow * Math.cos(a1) + pCmm * prevPow * Math.cos(a0);
            const im = (1 - pCmm) * pow * Math.sin(a1) + pCmm * prevPow * Math.sin(a0);
            if (Math.abs(re) + Math.abs(im) > 1e-12) {
              vOut = aliasVelocity(
                color.baselineShiftMps + Math.atan2(im, re) * invKPhi,
                scale,
                color.baselineShiftMps,
              );
            }
            if (cmmVar) varOut = varOut * (1 - pCmm) + cmmVar[prevIdx]! * pCmm;
            pow = pow * (1 - pCmm) + prevPow * pCmm;
          }
        }
        bloodPowBuf[si] = cls >= 0.75 ? pow : 0;
        cmm[idx] = vOut;
        if (cmmVar) cmmVar[idx] = varOut;
        if (cmmPow) cmmPow[idx] = encodeColorBreakthroughPower(pow, cls < 0.75, color.gainDb);
        continue;
      }
    }
    bloodPowBuf[si] = 0;
    cmm[idx] = NaN;
    if (cmmVar) cmmVar[idx] = 0;
    if (cmmPow) cmmPow[idx] = 0;
  }
  prevState.col = col;
  prevState.serial = columnSerial;
}
