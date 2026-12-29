import { bmodeTimeShare, lineTimeS, pulsedAcquisition } from './pulseTiming';
import { clampColorBox } from './beamGeometry';
export { lineTimeS } from './pulseTiming';
import {
  polarSpecFor,
  type AcquisitionSettings,
  type ImagingModality,
  type LineDensity,
  type PolarFrameSpec,
} from './types';

/**
 * Two frame rates (decision 178). The acquisition frame rate is the scanner's: what the HUD shows and what teaches the
 * depth / sector / line density / colour box trade-off; it depends on the console alone, so it is the same in the three
 * quality tiers. The cadence is how often the simulator forms a frame: never above the acquisition rate, and bounded by
 * the work of the tier, whose polar frame has its own number of lines (the tier is a computing choice, not a scanner
 * setting). Until decision 178 both were one number, computed from the tier's lines: 48.8, 36.9 and 27.3 Hz at 16 cm
 * and 80° in the low, medium and high tiers, and 7.9 Hz with the default colour box in the medium tier.
 */

/**
 * Receive lines per degree of sector of each line density: an assumption of the model, not a published value. The
 * medium density puts 128 receive lines over the default 80° sector, and the low and high densities bracket it.
 */
export const RX_LINES_PER_DEG: Readonly<Record<LineDensity, number>> = {
  low: 1.0,
  medium: 1.6,
  high: 2.4,
};

/**
 * Receive lines formed in parallel from one transmit event in B-mode (multi-line acquisition). Clinical phased-array
 * scanners form two to four; two is the conservative end.
 */
export const BMODE_MLA = 2;

/**
 * Colour receive lines per degree of the colour box, with the pulses each fires (the packet). Focused colour Doppler
 * over a 12 cm apical long axis uses 20–60 lines, depending on the width of the sector, with a packet around 8, and
 * runs at 10–30 frames/s (Puig et al., «Boosting cardiac color Doppler frame rates with deep learning», IEEE TUFFC
 * 2024, arXiv:2404.00067). The colour lines stop at the bottom of the box.
 */
export const COLOR_LINES_PER_DEG = 1.0;
export const COLOR_PACKET = 8;

/**
 * Share of the transmit time left to the 2D image while a spectral Doppler strip runs (decision 212). Pulsed and tissue
 * Doppler fire at the pulse repetition frequency and continuous wave never stops transmitting, so a live 2D image has to be
 * interleaved with them: duplex and triplex transmit patterns leave gaps in the Doppler samples to fit B-mode lines (Liu &
 * Liu, «Gapped sampled spectrum Doppler estimation», IEEE TUFFC 2013;60:1312-1323). How the time is split is each scanner's
 * choice and no published value was found, so a quarter is an assumption of the model; many cardiac scanners freeze the 2D
 * instead while the spectrum runs (update mode). Before decision 212 the 2D kept its full rate beside a gapless spectrum.
 */
export { DUPLEX_BMODE_SHARE } from './pulseTiming';

/** The colour box as the frame rate reads it: its width and its deepest edge. */
export interface ColorBoxExtent {
  boxThetaMinRad: number;
  boxThetaMaxRad: number;
  boxRMaxCm: number;
  scaleMps?: number;
  parallelReceive?: boolean;
}

/** B-mode transmit events of one frame: the receive lines of the sector over the parallel lines of each event. */
export function bmodeTransmitLines(settings: AcquisitionSettings): number {
  return Math.ceil((RX_LINES_PER_DEG[settings.lineDensity] * settings.sectorDeg) / BMODE_MLA);
}

/** Receive lines covering the box, independently of how many share an eight-pulse transmit. */
export function colorReceiveLines(box: ColorBoxExtent): number {
  const widthDeg = ((box.boxThetaMaxRad - box.boxThetaMinRad) * 180) / Math.PI;
  return Math.max(1, Math.round(COLOR_LINES_PER_DEG * widthDeg));
}

export function colorTransmitLines(box: ColorBoxExtent): number {
  return Math.ceil(colorReceiveLines(box) / (box.parallelReceive ? 2 : 1));
}

/**
 * Time (s) the colour lines of one frame take: the box's transmit lines, each firing its whole packet at the pulse
 * repetition frequency of the box's scale to its deepest edge (or the line time to that edge when no scale is given). Successive packets sweep the box. Two receive bearings can share a packet when parallel reception is enabled.
 */
export function colorFrameTimeS(
  settings: Pick<AcquisitionSettings, 'depthCm' | 'sectorDeg' | 'frequencyMHz'>,
  color: ColorBoxExtent,
): number {
  const box = clampColorBox(color, settings.sectorDeg * Math.PI / 180, settings.depthCm);
  const depth = box.boxRMaxCm;
  return (
    colorTransmitLines(box) *
    COLOR_PACKET *
    (color.scaleMps === undefined
      ? lineTimeS(depth)
      : 1 / pulsedAcquisition(depth, settings.frequencyMHz, color.scaleMps).prfHz)
  );
}

/**
 * The acquisition frame rate (Hz): the B-mode transmit events to the image depth, plus the colour packets to the bottom
 * of the box when colour is on. Conventional 2D echocardiography runs at about 40–80 frames/s (Fujikura et al., J Clin Med
 * 2021;10:2095); the default console gives 68.6 Hz at 16 cm and 80°, and 11.4 Hz with focused single-line colour at ±0.62 m/s (decision 274). Beside a
 * strip the 2D keeps its share of the transmit time in `modality` (`bmodeTimeShare`, the schedule the acoustic output
 * reads too): 53.0 Hz beside the M-mode line and 17.1 Hz beside colour M-mode or a spectral Doppler strip with the
 * default console. M-mode and colour M-mode used to keep the full rate here while the output indices gave the 2D a
 * quarter of the time.
 */
export function acquisitionFrameRate(
  settings: AcquisitionSettings,
  color?: ColorBoxExtent,
  modality: ImagingModality = color ? 'color' : '2d',
): number {
  const bmode = bmodeTransmitLines(settings) * lineTimeS(settings.depthCm);
  const colour = color ? colorFrameTimeS(settings, color) : 0;
  return bmodeTimeShare(modality, settings.depthCm) / (bmode + colour);
}

/**
 * The cadence (Hz) at which the simulator forms frames: at most the acquisition rate, and at most what the tier's polar
 * frame affords. The CPU budget includes the receive-grid colour lines processed in series. A resident GPU
 * colour pass supplies zero serial colour lines; the acquisition rate still charges every transmitted packet.
 * It paces the worker and sizes the frame budget and the M-mode trace. Persistence weighs the history per acquired
 * frame, so a formed frame keeps persistence^(acquisition / cadence) of the previous one, whatever the tier.
 */
export function cadenceHz(
  spec: PolarFrameSpec,
  acquisitionHz: number,
  colorLines = 0,
  packetSize = COLOR_PACKET,
): number {
  const lineS = lineTimeS(spec.depthCm);
  const work = 1 / (spec.lines * lineS + colorLines * packetSize * lineS);
  return Math.min(90, work, acquisitionHz);
}

/**
 * The polar frame `cadenceHz` charges. The HD zoom adds up to 1.4 times the lines and samples to the formed frame
 * (`polarSpecFor`) so that it stays sharp when magnified; on a scanner a write zoom keeps or raises the frame rate. The
 * formed lines are not transmit events (the acquisition rate ignores the zoom): the work term charges them at the line
 * time as a stand-in for the cost of forming them. On the GPU the zoom's extra lines are cheap, so the cadence ignores
 * the zoom there: at 2× on the high tier the formed frames came at 19.4 Hz instead of 27.3, the moment a valve is
 * watched. The CPU tracer keeps the zoomed bound, its real work. The formed frame, scan conversion and cine keep the
 * zoomed lines either way. A GPU whose zoomed frame costs over 0.75 × the interval falls back to the atlas cache while
 * the probe rests (`atlasRenderer.ts`).
 */
export function formingCadenceSpec(
  settings: AcquisitionSettings,
  tier: 'low' | 'medium' | 'high',
  onGpu: boolean,
): PolarFrameSpec {
  return polarSpecFor(onGpu ? { ...settings, zoom: 1 } : settings, tier);
}
