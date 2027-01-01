import { focusLvotPw, gateFromEjectionCine, pwViewInEjection } from '@/simulator/measurements/lvotPwAcquisition';
import {
  aorticCwCursorFromCine,
  diastolicArCwCursorFromCine,
  focusA4cMitralCw,
  focusA4cTdiCursor,
  focusArCw,
  focusAvCw,
  focusRvotPw,
  focusRvTdiCursor,
} from '@/simulator/measurements/aorticCwAcquisition';
import { rvotLocator } from '@/simulator/measurements/rvotPwAcquisition';
import { aimLvotSurvey } from '@/simulator/measurements/lvotSurvey';
import { probeAngleDifferences } from '@/simulator/probe/poseComparison';
import type { ProbeControl } from '@/simulator/probe/pose';
import { dot } from '@/core/vec3';
import { focusMitralRegurgitation } from '@/simulator/windows/mitralRegurgitationFocus';
import type { FlowFieldParams } from '@/simulator/doppler/flow-primitives/flowField';
import { focusAnalyticRightVentricle, focusRightAtrium, rvTapsePresetCursor } from '@/simulator/windows/rightAtrialFocus';
import { focusLeftAtrium } from '@/simulator/windows/leftAtrialFocus';
import { beamFrameFromPose, contactQuality, poseFromControl, type BeamFrame } from '@/simulator/probe/pose';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { classifyHeart, computeHeartPose, type HeartModel } from '@/simulator/anatomy/heartModel';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure, Tissue, type TissueSample } from '@/simulator/anatomy/tissue';
import type { ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import type { BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { computeAutoChamberVolume } from '@/simulator/measurements/autoVolume';
import { computeAutoIvc } from '@/simulator/measurements/autoIvc';
import { wallMotionBeat } from '@/simulator/measurements/wallMotionBeat';
import { chamberCineRun, sameAcquisitionPose, sameCineProbePosition } from '@/simulator/measurements/acquisitionPose';
import { computeAutoLaVolume, computeAutoRaArea } from '@/simulator/measurements/autoLaVolume';
import { inPhaseWindow } from '@/simulator/measurements/phaseWindow';
import { computeAutoPlaxMeasurements } from '@/simulator/measurements/autoPlax';
import { findLvotGateFromPolar } from '@/simulator/measurements/autoLvotGate';
import { tdiCursorInPlane } from '@/simulator/measurements/tdiAcquisition';
import { tapseCine } from '@/simulator/measurements/tapseCine';
import { mitralGateCore, mitralGateInterference } from '@/simulator/measurements/mitralGateFlow';
import { mitralCwCursor } from '@/simulator/measurements/mitralCwCursor';
import { aimTrWindow, focusTrCw, trCursorInPlane } from '@/simulator/measurements/tricuspidWindow';
import { findDopplerTargetFromPolar, lvotDopplerTarget } from '@/simulator/measurements/autoDopplerTarget';
import { computeAutoOpt, computeAutoOptOverBeat } from '@/simulator/renderer/postprocess/autoOpt';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { allocPolarFrame, polarSpecFor, type PolarFrame, type PolarFrameSpec, type Scene } from '@/simulator/renderer/types';
import { analyzeView, shadowMask } from '@/simulator/view-recognition/viewQuality';
import { applyConsole, createConsoleState } from '@/simulator/renderer/postprocess/consolePipeline';
import { canonicalControl, getViewTarget, plaxOwnSpaceControl } from '@/simulator/windows/viewTargets';
import type { CineBuffer, CineFrame } from './cineBuffer';
import type { ExperimentalLoaders } from './experimentalLoaders';
import { explainPointAt } from './explainPoint';
import { probePointAt, probeTorsoPointAt } from './probePoint';
import { type PhaseMarks, type SimInput, type SimRequest, type SimResponse } from './protocol';
import type { StripEngine } from './stripEngine';
import { buildScanLut, scanConvertLut } from '@/simulator/renderer/scanConvert';
import { overlayColorField } from '@/simulator/doppler/color/colorDoppler';
import { resolveFrozenColorSettings } from './acquisitionKeys';
import { stripCineFrame } from './stripCineBound';

function medianOf(values: readonly number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m]! : 0.5 * (s[m - 1]! + s[m]!);
}

function madFilter<T>(items: T[], get: (x: T) => number, floor: number, minKeep = 1): T[] {
  const med = medianOf(items.map(get));
  const mad = medianOf(items.map((x) => Math.abs(get(x) - med)));
  const lim = Math.max(2.5 * 1.4826 * mad, floor);
  const kept = items.filter((x) => Math.abs(get(x) - med) <= lim);
  return kept.length >= minKeep ? kept : items;
}

export interface TapsePolarCandidate {
  thetaRad: number;
  rCm: number;
}

/**
 * Select the consensus TAPSE polar cursor from 3–5 near-ED candidates.
 * Protects any >=3-frame ED consensus (<=0.75°) from being overruled by a systolic tie-breaker;
 * only breaks genuinely split ED candidates using systolic alignment when minSysDist <= 3°
 * and at least 2 ED candidates agree with the systolic cluster, followed by MAD filtering.
 */
export function selectMedianTapseCandidate(
  cands: readonly TapsePolarCandidate[],
  sysThetas: readonly number[] = [],
): TapsePolarCandidate {
  let kept = [...cands];
  const degRad = Math.PI / 180;
  const sortedTheta = kept.map((c) => c.thetaRad).sort((a, b) => a - b);
  let hasEdMajority = false;
  for (let i = 0; i + 2 < sortedTheta.length; i++) {
    if (sortedTheta[i + 2]! - sortedTheta[i]! <= 0.75 * degRad) {
      hasEdMajority = true;
      break;
    }
  }
  const spread = sortedTheta[sortedTheta.length - 1]! - sortedTheta[0]!;
  if (!hasEdMajority && spread > degRad && sysThetas.length > 0) {
    const sysTheta = medianOf(sysThetas);
    const minSysDist = Math.min(...kept.map((c) => Math.abs(c.thetaRad - sysTheta)));
    if (minSysDist <= 3 * degRad) {
      const aligned = kept.filter((c) => Math.abs(c.thetaRad - sysTheta) <= minSysDist + degRad);
      if (aligned.length >= 2) kept = aligned;
    }
  }
  kept = madFilter(kept, (c) => c.thetaRad, 0.75 * degRad, 2);
  const rKept = madFilter(kept, (c) => c.rCm, 0.35);
  return {
    thetaRad: medianOf(kept.map((c) => c.thetaRad)),
    rCm: medianOf(rKept.map((c) => c.rCm)),
  };
}

/** Restrict TAPSE cine pooling to an uninterrupted stationary acquisition run around `refFrame`. */
function stationaryTapseRun(cine: CineBuffer, refFrame: CineFrame): (f: CineFrame) => boolean {
  if (refFrame.acquisition.modality === '2d' || refFrame.acquisition.modality === 'color') {
    return chamberCineRun(cine, refFrame, true);
  }
  const anchor = cine.findFrameOffset(refFrame.frameId);
  if (!anchor) return () => false;
  const matches = (f: CineFrame) =>
    f.acquisition.modelVersion === refFrame.acquisition.modelVersion &&
    f.acquisition.sessionEpoch === refFrame.acquisition.sessionEpoch &&
    f.formation.anatomy === refFrame.formation.anatomy &&
    f.acquisition.settings.zoom === refFrame.acquisition.settings.zoom &&
    Math.abs(f.acquisition.settings.depthCm - refFrame.acquisition.settings.depthCm) <= 0.25 &&
    Math.abs(f.acquisition.settings.sectorDeg - refFrame.acquisition.settings.sectorDeg) <= 1 &&
    sameCineProbePosition(f.acquisition.probe, refFrame.acquisition.probe, true);
  let first = anchor.offset;
  let last = anchor.offset;
  while (first > 1 - cine.length && matches(cine.select(first - 1)!)) first--;
  while (last < 0 && matches(cine.select(last + 1)!)) last++;
  const firstId = cine.select(first)!.frameId;
  const lastId = cine.select(last)!.frameId;
  return (f) => f.frameId >= firstId && f.frameId <= lastId;
}

/**
 * Place the cursor between the observed diastolic and systolic insertions.
 * A partial cycle may provide only one ED frame, so insist on corroborating
 * systolic frames in the same uninterrupted run around `refFrame`.
 */
function medianTapseCursorFromCine(
  cine: CineBuffer,
  refFrame: CineFrame,
  inRun: (f: CineFrame) => boolean,
  pm: PhaseMarks,
) {
  const refOffset = cine.findFrameOffset(refFrame.frameId)?.offset ?? 0;
  const edFrames: { frame: CineFrame; score: number }[] = [];
  const sysFrames: { frame: CineFrame; dist: number }[] = [];
  for (let offset = 0; offset > -cine.length; offset--) {
    const f = cine.select(offset);
    if (!f || !inRun(f)) continue;
    const fPm = f.acquisition.phaseMarks ?? pm;
    const dRaw = Math.abs(f.phase - Math.min(0.045, 0.45 * fPm.ejectionStart));
    const dist = Math.min(dRaw, 1 - dRaw);
    if (f.phase <= Math.min(0.16, fPm.ejectionStart) && dist <= 0.12) {
      const offsetDist = Math.abs(offset - refOffset);
      edFrames.push({ frame: f, score: dist + (offsetDist / Math.max(1, cine.length)) * 0.012 });
    }
    if (f.phase >= fPm.ejectionStart + 0.15 && f.phase <= fPm.ejectionEnd + 0.05) {
      sysFrames.push({ frame: f, dist: Math.abs(f.phase - fPm.ejectionEnd) });
    }
  }
  if (!edFrames.length || sysFrames.length < 2) return null;
  edFrames.sort((a, b) => a.score - b.score);
  const cands = edFrames
    .slice(0, 5)
    .map((e) => findDopplerTargetFromPolar(e.frame.structure, e.frame.spec, 'tapse', { tapseHinge: true }))
    .filter((r): r is Extract<typeof r, { ok: true }> => r.ok);
  if (!cands.length) return null;

  sysFrames.sort((a, b) => a.dist - b.dist);
  const systole = sysFrames
    .slice(0, 3)
    .map((s) => findDopplerTargetFromPolar(s.frame.structure, s.frame.spec, 'tapse', { tapseHinge: true }))
    .filter((r): r is Extract<typeof r, { ok: true }> => r.ok);

  const sysThetas = systole.map((r) => r.thetaRad);
  const ed = selectMedianTapseCandidate(cands, sysThetas);
  if (systole.length < 2) return null;
  const es = medianOf(sysThetas);
  const esDepth = medianOf(systole.map((r) => r.rCm));
  // Bisect the physical hinge excursion in the sector plane. This
  // balances lateral misses in cm at the two different imaging depths.
  if (Math.abs(es - ed.thetaRad) > 4 * Math.PI / 180 || esDepth >= ed.rCm) return null;
  const thetaRad = Math.atan2(
    ed.rCm * Math.sin(ed.thetaRad) + esDepth * Math.sin(es),
    ed.rCm * Math.cos(ed.thetaRad) + esDepth * Math.cos(es),
  );
  const rCm = ed.rCm * Math.cos(ed.thetaRad - thetaRad);
  return {
    ...cands[0]!,
    thetaRad,
    rCm,
    summary: `Cursor Modo M alineado con anillo tricuspídeo lateral (${rCm.toFixed(1)} cm) para TAPSE.`,
  };
}

function withinDopplerWindow(a: ProbeControl, b: ProbeControl): boolean {
  const d = probeAngleDifferences(a, b);
  return Math.abs(a.u - b.u) < 0.2 && Math.abs(a.v - b.v) < 0.2 && d.twist < 3 && d.fan < 3 && d.rock < 3;
}

/** Classify a structure-only polar map along `beam` (matching ProceduralSliceRenderer lung shadowing). */
export function classifyStructurePolar(
  scene: Parameters<typeof sceneClassifier>[0],
  beam: BeamFrame,
  spec: PolarFrameSpec,
): Uint8Array {
  const { lines, samples, sectorRad, depthCm } = spec;
  const dr = depthCm / samples;
  const out = new Uint8Array(lines * samples);
  const classifyAt = sceneClassifier(scene);
  const q = makeSample();
  const ox = beam.origin.x,
    oy = beam.origin.y,
    oz = beam.origin.z;
  for (let li = 0; li < lines; li++) {
    const theta = -sectorRad / 2 + (sectorRad * (li + 0.5)) / lines;
    const ct = Math.cos(theta),
      sn = Math.sin(theta);
    const dx = beam.forward.x * ct + beam.lateral.x * sn;
    const dy = beam.forward.y * ct + beam.lateral.y * sn;
    const dz = beam.forward.z * ct + beam.lateral.z * sn;
    const base = li * samples;
    for (let si = 0; si < samples; si++) {
      const r = (si + 0.5) * dr;
      const kind = classifyAt(ox + dx * r, oy + dy * r, oz + dz * r, q);
      if (kind === 0) continue;
      out[base + si] = q.structure;
      if (q.tissue === Tissue.Lung) {
        out.fill(Structure.Lung, base + si + 1, base + samples);
        break;
      }
    }
  }
  return out;
}

export interface RequestRouterCtx {
  flow: FlowFieldParams;
  input: SimInput;
  displayedFrame: CineFrame | undefined;
  display: Uint8ClampedArray | null;
  frame: PolarFrame | null;
  heart: HeartModel;
  thorax: ThoraxModel;
  tables: BeatTables;
  experimental: ExperimentalLoaders;
  mirrorLevel: number;
  cine: CineBuffer;
  strips: StripEngine;
  prepareFrozenColor(frame: CineFrame): void;
  phaseMarks(): PhaseMarks;
  /** The scene of the live frames at a phase of the beat. */
  sceneAt(phase: number): Scene;
  getExplainTracer(): ProceduralSliceRenderer;
}

/**
 * The score the view analysis would give `viewId` in a frame acquired at a control at one phase, with the current
 * settings: 0 when another view reads better. The display is formed too: without it the gain counts as right, and the
 * A2C read 4–5 points above the live analysis of the same plane (pulmonary hypertension at +8°: 67 for 63).
 */
function viewScoreAt(ctx: RequestRouterCtx, viewId: string, phase: number) {
  const settings = ctx.input.settings;
  const spec = polarSpecFor(settings, 'low');
  let scene: Scene | undefined;
  let frame: PolarFrame | undefined;
  const display = new Uint8ClampedArray(spec.lines * spec.samples);
  return (control: ProbeControl) => {
    scene ??= ctx.sceneAt(phase);
    frame ??= allocPolarFrame(spec);
    const beam = beamFrameFromPose(poseFromControl(ctx.thorax, control), contactQuality(control.pressure));
    ctx.getExplainTracer().render(scene, beam, spec, phase, frame);
    applyConsole(frame, settings, createConsoleState(0), display);
    const view = analyzeView({
      heart: ctx.heart, thorax: ctx.thorax, control, beam, frame, display,
      settings, heartPose: scene.heartPose, windowAttenuation: scene.physics.windowAttenuation,
    });
    return view.bestViewId === viewId ? view.score : 0;
  };
}

/** Both the preset and a guided slide use the pulmonary ejection clock. */
function alignedRvot(ctx: RequestRouterCtx, frame: CineFrame, canonical: ProbeControl) {
  const { pulmonaryOpenS, pulmonaryCloseS } = ctx.tables.timings;
  const phase = (pulmonaryOpenS + 0.4 * (pulmonaryCloseS - pulmonaryOpenS)) / ctx.tables.rrS;
  return focusRvotPw(frame, canonical, viewScoreAt(ctx, 'psax-av', phase), ctx.sceneAt(phase));
}

/** Same apical footprint and long-axis family, even if view recognition was disabled during recording. */
function isApicalRaWindow(ctx: RequestRouterCtx, frame: CineFrame): boolean {
  const probe = frame.acquisition.probe;
  const normal = (p: ProbeControl) => beamFrameFromPose(poseFromControl(ctx.thorax, p)).normal;
  const n = normal(probe);
  return ['a4c', 'rv-focused'].some(id => {
    const base = canonicalControl(getViewTarget(id), ctx.heart, ctx.thorax);
    return Math.hypot(probe.u - base.u, probe.v - base.v) < 2.8 &&
      Math.abs(dot(n, normal(base))) > Math.cos(30 * Math.PI / 180);
  });
}

/** Dispatch an on-demand SimRequest (probePoint, explainPoint, canonicalControl, autoOpt, cinePhaseJump, autoTrace). */
export function routeSimRequest(req: SimRequest, ctx: RequestRouterCtx): SimResponse | null {
  if (req.kind === 'measurementSector') {
    const found = ctx.cine.findFrameOffset(req.frameId);
    const frame = found && ctx.cine.select(found.offset);
    if (!frame || frame.timeS !== req.timeS || frame.acquisition.caseId !== req.caseId ||
        frame.acquisition.sessionEpoch !== req.sessionEpoch ||
        !['2d', 'color'].includes(frame.acquisition.modality)) return null;
    // Use the acquired B-mode samples, including persistence and speckle, for the specific ED or ES contour.
    const rgba = new Uint8ClampedArray(req.sector.width * req.sector.height * 4);
    const lut = buildScanLut(frame.spec, req.sector);
    scanConvertLut(frame.display, lut, rgba, ctx.input.settings.tintMap);
    if (frame.acquisition.modality === 'color') {
      ctx.prepareFrozenColor(frame);
      if (frame.colorVel && frame.colorVar) overlayColorField(rgba, lut, frame.colorVel, frame.colorVar,
        resolveFrozenColorSettings(frame.acquisition.color, ctx.input.color), frame.colorPower ?? undefined,
        ctx.input.settings.tintMap, frame.display, frame.colorTissue);
    }
    return { kind: req.kind, rgba };
  }
  if (req.kind === 'lvotSurvey') {
    const frame = ctx.displayedFrame ?? ctx.cine.newest;
    return frame ? { kind: 'lvotSurvey', aim: aimLvotSurvey(frame, req.view) } : null;
  }
  if (req.kind === 'trWindow') {
    const frame = ctx.displayedFrame ?? ctx.cine.newest;
    return frame ? { kind: 'trWindow', aim: aimTrWindow(frame, req.window) } : null;
  }
  if (req.kind === 'wallMotionBeat') {
    const ref = ctx.displayedFrame;
    if (!ctx.input.frozen && ref && !sameAcquisitionPose(ref.acquisition, ctx.input)) {
      return { kind: req.kind, beat: null };
    }
    return { kind: req.kind, beat: wallMotionBeat(ctx.cine, ref, ctx.input.frozen) };
  }
  if (req.kind === 'probePoint') {
    const frame = ctx.displayedFrame;
    if (!frame) return null;
    const { scene, beam, phase } = frame;
    return {
      kind: 'probePoint',
      point: req.torso
        ? probeTorsoPointAt(scene.heart, scene.thorax, scene.heartPose, beam, req.torso, phase)
        : probePointAt(
            scene.heart,
            scene.thorax,
            scene.heartPose,
            beam,
            req.rCm ?? 0,
            req.thetaRad ?? 0,
            phase,
          ),
    };
  }
  if (req.kind === 'explainPoint') {
    const frame = ctx.displayedFrame;
    if (!frame) return null;
    return {
      kind: 'explainPoint',
      explain: explainPointAt(
        ctx.getExplainTracer(),
        frame.scene,
        frame.beam,
        frame.spec,
        req.rCm,
        req.thetaRad,
        ctx.mirrorLevel,
      ),
    };
  }
  if (req.kind === 'canonicalControl') {
    const view = getViewTarget(req.viewId);
    let control = req.focus === 'plax-own-space' && view.id === 'plax'
      ? plaxOwnSpaceControl(ctx.heart, ctx.thorax)
      : canonicalControl(view, ctx.heart, ctx.thorax);
    if ((req.focus === 'lvot-pw' || req.focus === 'lvot-pw-intercostal') && (view.id === 'a5c' || view.id === 'a3c')) {
      const frame = ctx.displayedFrame ?? ctx.cine.newest;
      if (!frame) return null;
      return { kind: 'canonicalControl', ...focusLvotPw(frame, control, req.focus === 'lvot-pw-intercostal') };
    }
    if (req.focus === 'ar-cw' && (view.id === 'a5c' || view.id === 'a3c')) {
      const frame = ctx.displayedFrame ?? ctx.cine.newest;
      if (!frame) return null;
      return { kind: 'canonicalControl', ...focusArCw(frame, control) };
    }
    if (req.focus === 'av-cw' && (view.id === 'a5c' || view.id === 'a3c')) {
      const frame = ctx.displayedFrame ?? ctx.cine.newest;
      if (!frame) return null;
      return { kind: 'canonicalControl', ...focusAvCw(frame, control) };
    }
    if (req.focus === 'rvot-pw' && view.id === 'psax-av') {
      const frame = ctx.displayedFrame ?? ctx.cine.newest;
      if (!frame) return null;
      return { kind: 'canonicalControl', ...alignedRvot(ctx, frame, control) };
    }
    if (view.id === 'rv-focused' && req.focus !== 'ra') {
      control = focusAnalyticRightVentricle(control, ctx.heart, ctx.thorax, ctx.tables);
    }
    if (view.id === 'subcostal-4c' && !req.focus) {
      const esPhase = ctx.tables.timings.ejectionEndS / ctx.tables.rrS;
      const esPose = computeHeartPose(ctx.heart, cycleStateAt(ctx.tables, esPhase));
      const edPose = computeHeartPose(ctx.heart, cycleStateAt(ctx.tables, 0));
      const esFn = (x: number, y: number, z: number, q: TissueSample) => classifyHeart(ctx.heart, esPose, x, y, z, q);
      const edFn = (x: number, y: number, z: number, q: TissueSample) => classifyHeart(ctx.heart, edPose, x, y, z, q);
      control = focusRightAtrium(
        control,
        ctx.heart,
        ctx.thorax,
        ctx.heart,
        () => esFn,
        'subcostal',
        ctx.thorax.diaphragmMap,
        () => [edFn, esFn],
      );
    }
    if (req.focus === 'tr-cw' && (view.id === 'a4c' || view.id === 'rv-focused')) {
      const frame = ctx.displayedFrame ?? ctx.cine.newest;
      if (!frame) return null;
      return { kind: 'canonicalControl', ...focusTrCw(frame, control) };
    }
    if (!req.focus && (view.id === 'a4c' || view.id === 'rv-focused')) {
      const frame = ctx.displayedFrame ?? ctx.cine.newest;
      const tapse = rvTapsePresetCursor(control, ctx.heart, ctx.thorax, ctx.tables);
      if (frame) {
        const focused = focusTrCw(frame, control);
        const rvTdi =
          view.id === 'rv-focused' ? focusRvTdiCursor(frame.scene, ctx.tables, control) : undefined;
        const a4cTdiSeptal =
          view.id === 'a4c' ? focusA4cTdiCursor(frame.scene, ctx.tables, control, 'septal') : undefined;
        const a4cTdiLateral =
          view.id === 'a4c' ? focusA4cTdiCursor(frame.scene, ctx.tables, control, 'lateral') : undefined;
        const a4cTdi =
          a4cTdiSeptal || a4cTdiLateral
            ? { ...(a4cTdiSeptal ? { septal: a4cTdiSeptal } : {}), ...(a4cTdiLateral ? { lateral: a4cTdiLateral } : {}) }
            : undefined;
        const mitralCw = view.id === 'a4c' ? focusA4cMitralCw(frame, control) : undefined;
        return {
          kind: 'canonicalControl',
          control,
          ...tapse,
          trCw: {
            control: focused.control,
            cursorThetaRad: focused.cursorThetaRad,
            gateDepthCm: focused.gateDepthCm,
          },
          ...(mitralCw ? { mitralCw } : {}),
          ...(rvTdi ? { rvTdi } : {}),
          ...(a4cTdi ? { a4cTdi } : {}),
        };
      }
      if (tapse) return { kind: 'canonicalControl', control, ...tapse };
    }
    if (view.id === 'rv-focused' && req.focus === 'ra') {
      control = focusRightAtrium(
        control,
        ctx.heart,
        ctx.thorax,
        ctx.heart,
        () => {
          const phase = (ctx.tables.timings.tricuspidOpenS - 0.004) / ctx.tables.rrS;
          const pose = computeHeartPose(ctx.heart, cycleStateAt(ctx.tables, phase));
          return (x, y, z, q) => classifyHeart(ctx.heart, pose, x, y, z, q);
        },
        'apical',
      );
    }
    if (req.focus === 'la' && (view.id === 'a4c' || view.id === 'a2c')) {
      // the LA at its largest, just before the mitral valve opens, as the one-click LA trace measures it
      const phase = (ctx.tables.timings.mitralOpenS - 0.004) / ctx.tables.rrS;
      const pose = computeHeartPose(ctx.heart, cycleStateAt(ctx.tables, phase));
      control = focusLeftAtrium(
        control,
        ctx.heart,
        ctx.thorax,
        ctx.heart,
        view.id,
        () => (x, y, z, q) => classifyHeart(ctx.heart, pose, x, y, z, q),
        viewScoreAt(ctx, view.id, phase),
        JSON.stringify(ctx.input.settings),
      );
    }
    if (req.focus === 'mr' && ['plax', 'a4c', 'a3c', 'a5c'].includes(view.id)) {
      control = focusMitralRegurgitation(control, ctx.heart, ctx.thorax, ctx.tables, ctx.flow);
    }
    return { kind: 'canonicalControl', control };
  }
  if (req.kind === 'autoOpt') {
    if (!ctx.display || !ctx.frame) return null;
    // the samples in shadow, from the live frame's transmission (the cine keeps none), when it is the newest frame's
    const newest = ctx.cine.select(0);
    const { spec } = ctx.frame;
    const echo = newest?.acquisition.settings ?? ctx.input.settings;
    const skip =
      !newest ||
      (newest.spec.lines === spec.lines && newest.spec.samples === spec.samples && newest.spec.depthCm === spec.depthCm)
        ? shadowMask(ctx.frame, echo.frequencyMHz, echo.harmonics, newest?.scene.physics.windowAttenuation, ctx.thorax.chestWall)
        : undefined;
    const opt =
      computeAutoOptOverBeat(ctx.cine, ctx.input.settings, skip) ??
      computeAutoOpt(ctx.display, ctx.frame.tissue, spec, ctx.input.settings, skip);
    return { kind: 'autoOpt', gainDb: opt.gainDb, tgcDb: opt.tgcDb };
  }
  if (req.kind === 'cinePhaseJump') {
    const byId = req.frameId !== undefined ? ctx.cine.findFrameOffset(req.frameId) : null;
    if (req.exact && !byId) return null;
    const targetPhase = req.target === 'es' ? ctx.phaseMarks().endSystole : 0;
    // over a frozen strip, the nearest phase among the frames the strip shows (`stripCineFrame`): searched over the
    // whole cine, an M-mode TD or TS landed before the 2 s sweep 5 times in 24 and a PW one 9 in 24
    const onStrip = byId ? null : stripCineFrame(ctx.cine, ctx.strips.coverage);
    const valid = (frame: CineFrame) =>
      req.target !== 'ed' || inPhaseWindow('ed', frame.phase, frame.acquisition.phaseMarks ?? ctx.phaseMarks()) === true;
    const found = byId ??
      ctx.cine.findNearestPhaseOffsetMatching(targetPhase, frame => (!onStrip || onStrip(frame)) && valid(frame));
    if (!found) return null;
    return { kind: 'cinePhaseJump', offset: found.offset, phase: found.phase };
  }
  if (req.kind === 'autoChamberVolume') {
    const refFrame = ctx.displayedFrame ?? ctx.cine.newest;
    const result = computeAutoChamberVolume(
      ctx.cine,
      refFrame,
      ctx.phaseMarks(),
      ctx.input.display,
      ctx.input.settings,
      req.chamber,
      req.expectedView,
    );
    return { kind: 'autoChamberVolume', result };
  }
  if (req.kind === 'autoRaArea') {
    const frame = ctx.displayedFrame ?? ctx.cine.newest;
    if (frame && frame.acquisition.modality !== '2d')
      return { kind: req.kind, result: { ok: false, reason: 'wrong-modality', message: 'Adquiere la AD en 2D sin Doppler color.' } };
    if (frame && !isApicalRaWindow(ctx, frame))
      return { kind: req.kind, result: { ok: false, reason: 'chamber-not-visible', message: 'Adquiere una apical de cuatro cámaras enfocada en la AD con el anillo tricuspídeo visible.' } };
    return { kind: req.kind, result: computeAutoRaArea(ctx.cine, frame, ctx.phaseMarks(), ctx.input.display, ctx.input.settings) };
  }
  if (req.kind === 'autoLaVolume') {
    const refFrame = ctx.displayedFrame ?? ctx.cine.newest;
    const result = computeAutoLaVolume(
      ctx.cine,
      refFrame,
      ctx.phaseMarks(),
      ctx.input.display,
      ctx.input.settings,
    );
    return { kind: 'autoLaVolume', result };
  }
  if (req.kind === 'autoPlax') {
    const refFrame = ctx.displayedFrame ?? ctx.cine.newest;
    const result = computeAutoPlaxMeasurements(
      ctx.cine,
      refFrame,
      ctx.phaseMarks(),
      ctx.input.display,
      ctx.input.settings,
      ctx.input.frozen,
    );
    return { kind: 'autoPlax', result };
  }
  if (req.kind === 'autoIvc') {
    const refFrame = ctx.displayedFrame ?? ctx.cine.newest;
    const result = computeAutoIvc(ctx.cine, refFrame, ctx.input.display, ctx.input.settings, req.respiratoryCine);
    return { kind: 'autoIvc', result };
  }
  if (req.kind === 'autoLvotGate') {
    const refFrame = ctx.displayedFrame ?? ctx.cine.newest;
    if (!refFrame) {
      return {
        kind: 'autoLvotGate',
        result: {
          ok: false,
          reason: 'no-frame',
          message: 'No hay un cuadro 2D disponible para localizar el TSVI.',
        },
      };
    }
    if (req.ejectionCine) return { kind: 'autoLvotGate', result: gateFromEjectionCine(ctx.cine, refFrame, req.upstream, req.excludeGate) };
    // Prefer a mid-systolic frame (~50% of ejection) at the same probe pose so the fixed PW gate
    // sits at the ASE 0.5 cm LVOT station during peak systolic ejection (when VTI velocity is recorded).
    const pm = ctx.phaseMarks();
    const midSysPhase = pm.ejectionStart + 0.5 * (pm.ejectionEnd - pm.ejectionStart);
    const samePose = (f: CineFrame) => withinDopplerWindow(f.acquisition.probe, refFrame.acquisition.probe);
    const foundSys = ctx.cine.findNearestPhaseOffsetMatching(midSysPhase, samePose);
    const sysFrame = foundSys ? ctx.cine.select(foundSys.offset) : undefined;
    const distSys = sysFrame
      ? Math.min(
          Math.abs(sysFrame.phase - midSysPhase),
          1 - Math.abs(sysFrame.phase - midSysPhase),
        )
      : 1;
    const chosen = sysFrame && distSys <= 0.12 ? sysFrame : refFrame;
    const isSystolic =
      chosen.phase >= pm.ejectionStart && chosen.phase <= pm.ejectionEnd + 0.05;
    const result = findLvotGateFromPolar(chosen.structure, chosen.spec, {
      systolicFrame: isSystolic,
      gateLengthCm: ctx.input.spectral.gateLengthCm,
    });
    return { kind: 'autoLvotGate', result };
  }
  if (req.kind === 'autoDopplerTarget') {
    const refFrame = ctx.displayedFrame ?? ctx.cine.newest;
    if (!refFrame) {
      return {
        kind: 'autoDopplerTarget',
        result: {
          ok: false,
          target: req.target,
          reason: 'no-frame',
          message: 'No hay un cuadro 2D disponible para posicionar el cursor.',
        },
      };
    }
    if (req.target === 'av-cw' && (req.ejectionCine || req.forAr))
      return {
        kind: 'autoDopplerTarget',
        result: req.forAr
          ? diastolicArCwCursorFromCine(ctx.cine, refFrame)
          : aorticCwCursorFromCine(ctx.cine, refFrame),
      };
    if (req.target === 'tdi-septal' || req.target === 'tdi-lateral' || req.target === 'rv-s-prime') {
      return { kind: 'autoDopplerTarget', result: tdiCursorInPlane(refFrame, req.target) };
    }
    if (req.target === 'mitral-cw') return {kind: 'autoDopplerTarget', result: mitralCwCursor(refFrame)};
    if (req.target === 'tr-cw') {
      // The colour locator evaluates systolic flow in the currently displayed plane.
      return { kind: 'autoDopplerTarget', result: trCursorInPlane(refFrame) };
    }
    if (req.target === 'lvot') {
      // The guided LVOT VTI gate, kept in the tract on early, mid and late ejection. A gate placed
      // 0.5 cm below the valve on one frame follows annular descent into the root (AS) or SAM neck.
      const gate = gateFromEjectionCine(ctx.cine, refFrame);
      if (gate.ok) return { kind: 'autoDopplerTarget', result: lvotDopplerTarget(gate) };
      if (refFrame.flow.lvotObstruction?.dynamic)
        return {
          kind: 'autoDopplerTarget',
          result: { ok: false, target: 'lvot', reason: 'structure-not-visible', message: gate.message },
        };
    }
    const pm = ctx.phaseMarks();
    const samePose = refFrame.acquisition.modality === '2d' || refFrame.acquisition.modality === 'color'
      ? chamberCineRun(ctx.cine, refFrame)
      : (f: CineFrame) => f.acquisition.modelVersion === refFrame.acquisition.modelVersion &&
          f.acquisition.sessionEpoch === refFrame.acquisition.sessionEpoch &&
          f.acquisition.settings.depthCm === refFrame.acquisition.settings.depthCm &&
          f.acquisition.settings.sectorDeg === refFrame.acquisition.settings.sectorDeg &&
          withinDopplerWindow(f.acquisition.probe, refFrame.acquisition.probe);
    // Pick the optimal cardiac phase frame in cine when available:
    // - mid-systole for LVOT/AV CW and RVOT PW
    // - early-diastole for mitral inflow
    // - ED for TAPSE
    const earlyDiastolicTarget = req.target === 'mitral-inflow';
    const earlyDiastoleBounds = (marks: PhaseMarks) => {
      const aEnd =
        marks.hasAWave !== false && Number.isFinite(marks.aStart) && marks.aStart > marks.mitralOpen
          ? marks.aStart
          : 1;
      const hi = Math.min(marks.eEnd, aEnd, 0.96);
      const span = Math.max(0, hi - marks.mitralOpen);
      const lo = marks.mitralOpen + Math.min(0.03, 0.35 * span);
      return { lo, hi, aEnd };
    };
    const tapsePose = req.target === 'tapse' ? stationaryTapseRun(ctx.cine, refFrame) : undefined;
    if (tapsePose) {
      const medianTapse = medianTapseCursorFromCine(ctx.cine, refFrame, tapsePose, pm);
      if (medianTapse) return { kind: 'autoDopplerTarget', result: medianTapse };
    }
    const desiredPhaseFor = (marks: PhaseMarks) => {
      if (
        req.target === 'lvot' ||
        req.target === 'av-cw' ||
        req.target === 'rvot-pw'
      ) {
        return marks.ejectionStart + 0.4 * (marks.ejectionEnd - marks.ejectionStart);
      }
      if (earlyDiastolicTarget) {
        const { aEnd } = earlyDiastoleBounds(marks);
        return marks.mitralOpen + 0.42 * (Math.min(marks.eEnd, aEnd, 1) - marks.mitralOpen);
      }
      if (req.target === 'tapse') {
        return Math.min(0.045, 0.45 * marks.ejectionStart);
      }
      return 0;
    };
    // Evaluate the active phase window inside the cine predicate using each frame's own beat marks
    // (critical in AF) so an IVRT/IVCT frame never shadows a valid open-diastole or systolic frame.
    const inTargetPhaseWindow = (f: CineFrame): boolean => {
      const fPm = f.acquisition.phaseMarks ?? pm;
      if (earlyDiastolicTarget) {
        const { lo, hi } = earlyDiastoleBounds(fPm);
        return f.phase >= lo && f.phase <= hi;
      }
      if (req.target === 'rvot-pw') {
        return f.phase >= fPm.ejectionStart && f.phase <= fPm.ejectionEnd;
      }
      return true;
    };
    const found = ctx.cine.findNearestPhaseOffsetMatching(
      (f) => desiredPhaseFor(f.acquisition.phaseMarks ?? pm),
      (f) => (tapsePose ? tapsePose(f) : samePose(f)) && inTargetPhaseWindow(f),
    );
    const cand = found ? ctx.cine.select(found.offset) : undefined;
    const hasDesired = Boolean(cand && found && found.distance <= 0.14);
    if (req.target === 'mitral-inflow' && !hasDesired) {
      // Cine has no frame inside the target phase window at this pose yet (e.g. clicking right after
      // entering A4C or while mitral leaflets are still closed in IVRT). Classify the same
      // beat and probe pose with the mitral tips open.
      const rPm = refFrame.acquisition.phaseMarks ?? pm;
      const synthPhase = desiredPhaseFor(rPm);
      const synthSpec = polarSpecFor(refFrame.acquisition.settings, 'low');
      const classifyAtPhase = (phase: number): Uint8Array => {
        const ph = ((phase % 1) + 1) % 1;
        const pose = computeHeartPose(
          refFrame.scene.heart,
          cycleStateAt(refFrame.tables, ph, refFrame.flow.flowPeaks),
        );
        return classifyStructurePolar(
          { ...refFrame.scene, heartPose: pose },
          refFrame.beam,
          synthSpec,
        );
      };
      const synthStructure = classifyAtPhase(synthPhase);
      const result = findDopplerTargetFromPolar(synthStructure, synthSpec, req.target, {
        mitralCore: mitralGateCore(refFrame),
        mitralGateInterference: mitralGateInterference(refFrame),
      });
      return { kind: 'autoDopplerTarget', result };
    }
    const chosen = hasDesired ? cand! : refFrame;
    const isSystolic =
      chosen.phase >= pm.ejectionStart && chosen.phase <= pm.ejectionEnd + 0.05;
    const result = findDopplerTargetFromPolar(chosen.structure, chosen.spec, req.target, {
      systolicFrame: isSystolic,
      gateLengthCm: ctx.input.spectral.gateLengthCm,
      mitralCore: req.target === 'mitral-inflow' ? mitralGateCore(chosen) : undefined,
      mitralGateInterference: req.target === 'mitral-inflow' ? mitralGateInterference(chosen) : undefined,
    });
    if (req.target === 'rvot-pw' && result.ok) {
      // Refine the visible hinge on the moving, registered root. A cursor
      // alone cannot correct a 45° intercept on the diagnostic short axis.
      const canonical = canonicalControl(getViewTarget('psax-av'), ctx.heart, ctx.thorax);
      const slide = !ctx.input.frozen && sameCineProbePosition(refFrame.acquisition.probe, canonical, true);
      const gate = slide
        ? alignedRvot(ctx, refFrame, canonical)
        : rvotLocator(refFrame).locate(refFrame.beam);
      if (!gate || gate.cursorThetaRad === undefined || gate.gateDepthCm === undefined) {
        return {
          kind: 'autoDopplerTarget',
          result: {
            ok: false, target: req.target, reason: 'misaligned-view',
            message: 'Ajusta la ventana para alinear el haz a menos de 20° con el TSVD antes de la válvula pulmonar.',
          },
        };
      }
      result.thetaRad = gate.cursorThetaRad;
      result.rCm = gate.gateDepthCm;
      if ('control' in gate) result.probe = gate.control;
      result.summary = `Gate PW de 2 mm en TSVD antes de la válvula pulmonar (${result.rCm.toFixed(1)} cm).`;
    }
    return { kind: 'autoDopplerTarget', result };
  }
  if (
    ctx.input.frozen &&
    ctx.displayedFrame &&
    ctx.displayedFrame.acquisition.stripAcquisitionId !== ctx.strips.historyId
  )
    return null;
  const annulus =
    req.kind === 'autoMeasureStrip' && req.target === 'tapse' && !ctx.strips.isAnatomical
      ? tapseCine(ctx.cine, ctx.strips.historyId)
      : undefined;
  const response = ctx.strips.request(req, ctx.phaseMarks(), annulus);
  if (req.kind === 'autoTraceBeat' && req.outflow === 'lvot' && response?.kind === 'autoTraceBeat' &&
      response.result.ok && ctx.displayedFrame)
    response.pwEjectionView = pwViewInEjection(ctx.cine, ctx.displayedFrame, response.result.beatIndex);
  return response;
}
