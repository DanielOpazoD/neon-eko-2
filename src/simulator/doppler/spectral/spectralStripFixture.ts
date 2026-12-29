import assert from 'node:assert/strict';
import { spectralCursorForView, spectralDefaultForView } from '@/app/store/acquisitionSlice';
import { loadCaseById } from '@/cases';
import { add, dot, scale, sub } from '@/core/vec3';
import { computeHeartPose, heartAnchors, heartDirToTorso, heartToTorso } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { effectiveSpectralSettings } from '@/simulator/core/strip/stripCalibration';
import { applySpectralRejectCurve } from '@/simulator/core/strip/stripPainter';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { SPECTRAL_BINS as N, spectralDefaultsFor, spectralRange } from './spectrum';

const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

type Target = 'pa-valve' | 'mitral' | 'lvot-pw-intercostal' | 'rvot-pw' | 'arch' |
  'av-cw' | 'ar-cw' | 'mitral-cw' | 'tr-cw' | 'septal' | 'lateral' | 'rv';

export function setup(core: SimulatorCore, id: string, target: Target, viewId: string, width: number,
  offsetCm = 0) {
  const modality = target.endsWith('-cw') ? 'cw'
    : target === 'septal' || target === 'lateral' || target === 'rv' ? 'tdi' : 'pw';
  const { heart, thorax } = core.models;
  const probe = canonicalControl(getViewTarget(viewId), heart, thorax);
  core.setInput(baseInput({ probe }));
  core.step(0.025, false);
  const focus = target === 'pa-valve' ? 'rvot-pw' : target === 'ar-cw' || target === 'av-cw' || target === 'tr-cw' ||
    target === 'lvot-pw-intercostal' || target === 'rvot-pw' ? target : undefined;
  const aim = core.request({ kind: 'canonicalControl', viewId, focus });
  assert.ok(aim?.kind === 'canonicalControl');
  const valve = target === 'tr-cw' ? 'tricuspid' : 'mitral';
  const spectral = { ...spectralDefaultsFor(modality), ...spectralDefaultForView(modality, viewId, id, valve) };
  const gate = () => {
    if (target === 'pa-valve') {
      // Stress the closest subvalvular position (one 2 mm gate length
      // before the hinge). A gate crossing the valve itself also sees
      // true diastolic regurgitation and cannot serve as a quiet control.
      const { tables } = core.models;
      const { pulmonaryOpenS: open, pulmonaryCloseS: close } = tables.timings;
      const pose = computeHeartPose(heart, cycleStateAt(tables, (open + 0.4 * (close - open)) / tables.rrS));
      const a = heartAnchors(heart);
      const valve = heartToTorso(heart.frame, add(a.rvotB, { x: pose.swingX, y: 0, z: pose.pvZ }));
      const axis = heartDirToTorso(heart.frame, a.paDir);
      const beam = beamFrameFromPose(poseFromControl(thorax, aim.control));
      const theta = aim.cursorThetaRad;
      assert.ok(theta != null);
      const dir = add(scale(beam.forward, Math.cos(theta)), scale(beam.lateral, Math.sin(theta)));
      const hingeDepth = dot(sub(valve, beam.origin), axis) / dot(dir, axis);
      return { gateDepthCm: hingeDepth - spectral.gateLengthCm, cursorThetaRad: theta };
    }
    if (target === 'mitral') {
      const r = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert.ok(r?.kind === 'autoDopplerTarget' && r.result.ok);
      return { cursorThetaRad: r.result.thetaRad, gateDepthCm: r.result.rCm };
    }
    if (target === 'septal' || target === 'lateral') return aim.a4cTdi?.[target];
    if (target === 'rv') return aim.rvTdi;
    if (target === 'mitral-cw' && aim.mitralCw) return aim.mitralCw;
    if (target === 'arch' || target === 'mitral-cw')
      return spectralCursorForView(modality, viewId, 16, 1.35, 0, id);
    return aim;
  };
  const g = gate();
  assert.ok(g && g.gateDepthCm != null && g.cursorThetaRad != null, id);
  const input = baseInput({
    modality, spectral, probe: target === 'mitral-cw' && aim.mitralCw ? aim.mitralCw.control : aim.control,
    gateDepthCm: g.gateDepthCm + offsetCm, cursorThetaRad: g.cursorThetaRad, display: { width, height: 810 },
  });
  core.setInput(input);
  return effectiveSpectralSettings({ modality, spectral, gateDepthCm: input.gateDepthCm,
    color: input.color, depthCm: input.settings.depthCm, frequencyMHz: input.settings.frequencyMHz,
    aliasing: modality !== 'cw' });
}

// Each acquisition contains a full beat. Use the receiver's calibrated bins
// (including the round-trip PRF cap), keeping the display and trace separate.
export function capture(id: string, target: Target, view = 'a4c',
  options: { inspect?: (core: SimulatorCore) => void; offsetCm?: number } = {}) {
  const core = new SimulatorCore(loadCaseById(id), baseInput());
  try {
    const s = setup(core, id, target, view, 868, options.offsetCm);
    for (let i = 0; i < (target === 'ar-cw' ? 18 : 11); i++) core.step(0.1, false, { render2d: false });
    const { data, display, head, cols, phase, clickWeights } = core.spectralStrip;
    assert.ok(data && display && clickWeights && head > 400 && head < cols);
    const { vMin, vMax } = spectralRange(s);
    const dv = (vMax - vMin) / N;
    const { tables } = core.models;
    const { rrS, timings: tm } = tables;
    const columns = Array.from({ length: head }, (_, i) => i);
    const time = (i: number) => rrS * phase[i]!;
    const during = (start: number, end: number) =>
      columns.filter(i => time(i) >= start && time(i) < end && clickWeights[i]! < 0.01);
    const eject = (u: number) => tm.ejectionStartS + u * (tm.ejectionEndS - tm.ejectionStartS);
    const velocity = (b: number) => vMax - (b + 0.5) * dv;
    const gray = (i: number, b: number) => applySpectralRejectCurve(display[i * N + b]!, 0);
    const band = (frames: number[], from: number, to: number) => {
      const bins = Array.from({ length: N }, (_, b) => b).filter(b =>
        velocity(b) > Math.min(from, to) && velocity(b) < Math.max(from, to));
      assert.ok(frames.length && bins.length, JSON.stringify({ id, from, to }));
      return mean(frames.map(i => mean(bins.map(b => gray(i, b)))));
    };
    const edge = (i: number, sign: number) => {
      let v = 0;
      for (let b = 0; b < N; b++) {
        if (data[i * N + b]! >= 0.35) v = Math.max(v, sign * velocity(b));
      }
      return v;
    };
    const peak = (frames: number[], sign: number) => Math.max(...frames.map(i => edge(i, sign)));
    let pht = 0;
    if (target === 'ar-cw') {
      const r = core.request({ kind: 'autoMeasureStrip', target: 'ar-pht' });
      assert.ok(r?.kind === 'autoMeasureStrip' && r.result.ok && r.result.target === 'ar-pht' && r.result.pht);
      pht = r.result.pht.phtMs;
    }
    options.inspect?.(core);
    return { id, tm, rrS, tables, data, columns, time, velocity, clickWeights, edge, peak, band, gray,
      pht, during, eject, dv, vMin, vMax };
  } finally {
    core.dispose();
  }
}
export type Strip = ReturnType<typeof capture>;
