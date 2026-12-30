import type { RhythmConfig } from '@/cases/schema';
import type { FrameAcquisition, StripInfo } from '../core/protocol';
import type { LvotSurvey } from './lvotSurveyFormat';
import type { SectorMapping } from '../renderer/scanConvert';

/** How a measurement was taken, graded by education/technique.ts: one finding per check, levels multiply. */
export type FindingLevel = 'ok' | 'warn' | 'invalid';
export interface TechniqueFinding {
  code: string;
  level: FindingLevel;
  message: string;
}
export interface TechniqueResult {
  score: number; // 0..1
  findings: TechniqueFinding[];
}

export type MeasurementKind = 'linear' | 'velocity' | 'vti' | 'time' | 'area' | 'volume';

export type TrWindow = 'apical' | 'parasternal';
export interface TrWindowSeries {
  window: TrWindow;
  beats: { beatIndex: number; speedMps: number }[];
}
export interface TrComparison extends TrWindowSeries {
  windows: Record<TrWindow, number | null>;
}

/**
 * Measurement record (spec 16.6): every measurement keeps its provenance so scoring can judge
 * technique (view, frame, quality, alignment) and not only the number.
 */
export interface Measurement {
  id: string;
  kind: MeasurementKind;
  /** Semantic id from the measurement protocol (e.g. 'lvot-diameter'); null for free measurements. */
  measurementId?: string | null;
  /** Technique evaluation captured at commit time (see education/technique.ts). */
  technique?: TechniqueResult | null;
  label: string;
  value: number;
  units: string;
  modality: string;
  sourceViewId: string | null;
  viewScore: number | null;
  frameId: number;
  phase: number;
  timeS: number;
  geometry: { x: number; y: number }[]; // display pixels at capture
  /** Controls in acquisition order, in the same strip coordinates as geometry. */
  editKnots?: { x: number; y: number }[];
  /** Immutable receiver samples, independent of both the handles and the edited curve. */
  originalEnvelope?: {
    readonly velocitiesMps: readonly number[];
    readonly secondsPerColumn: number;
    readonly startTimeS: number | null;
  };
  /** Only an automatically paired peak follows this trace. A direct peak edit detaches it. */
  autoVtiId?: string;
  captureSector?: SectorMapping;
  /** Historical provenance; absent only on measurements saved by earlier versions. */
  captureStrip?: StripInfo;
  /** Original raster and calibration in this study. Caliper edits keep their own coordinate system. */
  evidence?: {
    png: string;
    sector: SectorMapping;
    strip?: StripInfo;
    flowAngleDeg?: number | null;
    /** TDI receiver depth on this image, distinct from the acquisition's ED anchor. */
    trackedDepthCm?: number;
  };
  acquisition?: FrameAcquisition;
  beatIndex?: number;
  rrS?: number;
  /**
   * Explicit link between the end-diastolic and end-systolic traces committed by one automatic chamber
   * capture. Absent on manual traces and on measurements saved by earlier versions.
   */
  jointCaptureId?: string;
  /** Rhythm of this recorded CW filling interval. */
  mitralCwRhythm?: RhythmConfig['type'];
  /** Frozen Color beat reference, for scoring only. */
  pisaFlowMlps?: number;
  derived?: Record<string, number>;
  /** Independent peaks in the selected window. The stored caliper and value belong to the displayed beat. */
  trComparison?: TrComparison;
  /** Evidence for this automatic PLAX diameter. Older studies and manual calipers may omit it. */
  lvotDiameterPlane?: 'single' | 'partial' | 'compared';
  lvotSurvey?: LvotSurvey;
  imageQualityScore: number | null;
  userAssisted: boolean;
  userEdited?: boolean;
  referenceGuidelineIds: string[];
  createdAt: string;
}

/** Neutral names for signal-derived results while the exam is running. */
export function blindDopplerLabel(m: Measurement): string | null {
  if (!m.userAssisted) return null;
  if (m.kind === 'vti') return 'VTI';
  if (m.measurementId === 'av-vmax' || m.measurementId === 'mr-vmax') return 'Vmáx';
  // The CW filling action can also record E and a slope on this same strip.
  if (m.modality === 'cw' && m.measurementId === 'mitral-e') return 'Velocidad';
  if (m.modality === 'cw' && m.measurementId === 'mitral-pht') return 'Tiempo';
  return null;
}

/** Earlier automatic traces could be saved even when the acquisition cut the chamber. */
export function isTruncatedAutoVolume(m: Measurement): boolean {
  return m.kind === 'volume' && m.userAssisted &&
    !!m.technique?.findings.some(f => f.code === 'depth' && f.level === 'invalid');
}
