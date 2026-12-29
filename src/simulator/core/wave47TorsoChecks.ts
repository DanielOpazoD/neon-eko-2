import assert from 'node:assert/strict';
import * as THREE from 'three';
import { modePolicy } from '@/app/modePolicy';
import { loadCaseById } from '@/cases';
import { distance } from '@/core/vec3';
import { buildHeartMeshes } from '@/simulator/anatomy/heartMesh';
import { makeSample } from '@/simulator/anatomy/tissue';
import { respiratoryDepth, tidalHeartOrigin } from '@/simulator/cardiac-cycle/respiration';
import { MESH_PHASE_ORDER, navigatorScenePatient } from '@/ui/navigator/navigatorBudget';
import { createHeartMeshes, type HeartFrameState } from '@/ui/navigator/navigatorHeart';
import { frozenMeshRequest } from '@/ui/navigator/navigatorScene';
import { createHeartMeshWorkerHandler, type MeshReply, type NavigatorModel } from '@/workers/heartMesh.worker';
import { simInputKey } from './acquisitionKeys';
import { baseInput } from './baseInput';
import type { CineBuffer } from './cineBuffer';
import { SimulatorCore } from './simulatorCore';
import { sampleCmmLineVelocity } from './strip/cmmVelocitySampler';
import { computeGateInfo, sampleSpectralColumn } from './strip/spectralSampler';
import type { StripCtx } from './stripEngine';

export function runBreathingDopplerChecks() {
  const input = baseInput({ modality: 'cw' });
  input.patient.respiration = 'free-breathing';
  const core = new SimulatorCore(loadCaseById('normal-excellent-window'), input);
  try {
    const aim = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
    assert.ok(aim?.kind === 'canonicalControl');
    core.setInput({ ...input, probe: aim.control });
    const internal = core as unknown as { stripCtx(): StripCtx };
    core.step(0, false); // Prime the CW gate at end-expiration.
    const start = internal.stripCtx();
    for (let i = 0; i < 6; i++) core.step(0.1, false);
    const ctx = internal.stripCtx();
    const { scene, beam, spec, phase, structure, gate } = ctx.polarAcquisition!;
    assert.equal(ctx.tablesVersion, start.tablesVersion);
    assert.ok(distance(scene.heart.frame.origin, ctx.heart.frame.origin) > 0.05);

    // The acquired scene must win even when the caller still holds the resting heart.
    const aligned = { ...ctx, heart: scene.heart };
    const flow = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    const column = (c: StripCtx) =>
      sampleSpectralColumn(beam, spec, phase, 0, 0, ctx.timeS, c, flow, makeSample());
    const spectral = column(aligned);
    assert.ok(spectral.range[1] > 0);
    assert.deepEqual(column(ctx).column, spectral.column);

    const n = spec.samples, theta = ctx.input.cursorThetaRad;
    const st = new Uint8Array(n), tr = new Float32Array(n), ti = new Uint8Array(n);
    ctx.procedural.renderMmodeLine(scene, beam, spec, n, theta, 0, new Float32Array(n), st, tr, ti);
    const velocity = (c: StripCtx) =>
      sampleCmmLineVelocity(beam, spec, phase, theta, scene, n, st, tr, ti, c, flow).velocity;
    const cmm = velocity(aligned);
    assert.ok(cmm.some(v => v > 0));
    assert.deepEqual(velocity(ctx), cmm);

    const fresh = computeGateInfo(beam, spec, phase, structure, aligned,
      { key: '', best: 0, bx: 0, by: 0, bz: 0 }, flow, makeSample());
    assert.notEqual(fresh.cwMitralCoreMps, start.polarAcquisition!.gate!.cwMitralCoreMps);
    assert.deepEqual(gate, fresh, 'CW reused the end-expiratory ray during inspiration');
  } finally {
    core.dispose();
  }
}

export async function runTorsoChecks() {
  const c = loadCaseById('pericardial-effusion-tamponade');
  const patient = { position: 'subcostal-supine', respiration: 'free-breathing', headElevationDeg: 0 } as const;
  const input = baseInput({ patient, sessionEpoch: 42 });
  const core = new SimulatorCore(c, input);
  try {
    const aim = core.request({ kind: 'canonicalControl', viewId: 'subcostal-ivc' });
    assert.ok(aim?.kind === 'canonicalControl');
    input.probe = aim.control;
    core.setInput(input);
    const { cine } = core as unknown as { cine: CineBuffer };
    const base = core.models.heart.frame;
    for (let i = 0; i < 17; i++) core.step(0.097, false);
    assert.equal(core.step(0.097)?.frozenHeartState, undefined);
    const review = { ...input, frozen: true, needFrozenHeart: true, cineOffset: -2 };
    core.setInput(review);
    const hud = core.step(0);
    const frame = cine.select(-2);
    assert.ok(hud?.frozen && frame && hud.frozenHeartState);
    assert.equal(hud.frameId, frame.frameId);
    assert.deepEqual(hud.frozenHeartState, frame.scene.heartPose.state);
    assert.ok(Math.abs(hud.phase * 16 - Math.round(hud.phase * 16)) > 0.01);
    const st = { caseId: c.id, sessionEpoch: 42, mode: 'guided', frozen: true } as const;
    const request = frozenMeshRequest(hud, st);
    assert.ok(request);
    assert.equal(frozenMeshRequest(hud, { ...st, mode: 'exam' }), null);
    assert.equal(frozenMeshRequest(hud, { ...st, sessionEpoch: 43 }), null);
    assert.equal(frozenMeshRequest(hud, { ...st, frozen: false }), null);

    const models: NavigatorModel[] = [];
    const replies: MeshReply[] = [];
    const handle = createHeartMeshWorkerHandler(msg => {
      if ('error' in msg) assert.fail(msg.error);
      if ('kind' in msg) models.push(msg);
      else replies.push(msg);
    });
    const stepCm = 0.6;
    await handle({ caseDef: c, patient: navigatorScenePatient(patient), stepCm, phases: [0] });
    const reference = models[0]!.frame;
    const origin = tidalHeartOrigin(reference.origin, respiratoryDepth(hud.timeS));
    assert.ok(distance(origin, frame.scene.heart.frame.origin) < 1e-12);
    assert.ok(distance(origin, base.origin) > 0.2);
    assert.deepEqual(reference, base);

    const heart = createHeartMeshes(new THREE.Scene(), new THREE.Plane(), 16);
    const live = replies[0]!;
    for (const i of MESH_PHASE_ORDER) heart.addPhase({ ...live, phase: i / 16 }, reference);
    const draw: HeartFrameState = {
      beam: frame.beam, phase: hud.phase, anatomy: true,
      layers: { cut: true, heart: true, chambers: true, valves: true, vessels: true },
      fan: hud.acquisition!.settings,
      segments: { on: false, model: 'LV_AHA17', selected: null, hovered: null }, structure: null,
    };
    heart.update(draw);
    const lv = heart.meshByGroup.get('lv-myocardium')!;
    const liveGeometry = lv.geometry;
    heart.setFrame({ ...reference, origin });
    assert.ok(distance(lv.position, origin) < 1e-12);
    assert.equal(lv.geometry, liveGeometry);

    await handle(structuredClone(request));
    const exact = replies[1]!;
    assert.equal(exact.frozenFrameId, hud.frameId);
    assert.ok(Math.abs(exact.phase - hud.phase) < 1e-12);
    // Compare the worker's vertices with a direct extraction from the selected 2D frame.
    const expected = buildHeartMeshes(frame.scene.heart, frame.scene.heartPose, { stepCm, thorax: frame.scene.thorax });
    for (const id of ['lv-myocardium', 'valves', 'venae-cavae']) {
      const positions = expected.find(g => g.id === id)!.positions;
      assert.ok(positions.length > 0);
      assert.deepEqual(exact.groups.find(g => g.id === id)!.positions, positions, id);
    }
    const loading = createHeartMeshes(new THREE.Scene(), new THREE.Plane(), 16);
    loading.addPhase(live, reference);
    const first = loading.meshByGroup.get('lv-myocardium')!;
    const firstLive = first.geometry;
    loading.addPhase(exact, reference);
    loading.update({ ...draw, frozenFrameId: hud.frameId });
    assert.equal(loading.phasesReady(), 1);
    assert.notEqual(first.geometry, firstLive);
    loading.update(draw);
    assert.equal(first.geometry, firstLive);

    heart.addPhase(exact, { ...reference, origin });
    heart.update({ ...draw, frozenFrameId: hud.frameId });
    const exactGeometry = lv.geometry;
    assert.notEqual(exactGeometry, liveGeometry);
    assert.equal(exactGeometry.getAttribute('position').array, exact.groups.find(g => g.id === 'lv-myocardium')!.positions);
    heart.update({ ...draw, frozenFrameId: hud.frameId + 1 });
    assert.equal(lv.geometry, liveGeometry, 'stale exact mesh survived a scrub');
    let disposed = false;
    exactGeometry.addEventListener('dispose', () => { disposed = true; });
    heart.addPhase({ ...exact, frozenFrameId: hud.frameId + 1 }, reference);
    assert.ok(disposed && !heart.lvSegmentsByGeom.has(exactGeometry));
    heart.update(draw);
    assert.equal(lv.geometry, liveGeometry);
    assert.equal(heart.phasesReady(), 16);
    heart.update({ ...draw, anatomy: modePolicy('exam').navigatorAnatomy, frozenFrameId: hud.frameId + 1 });
    assert.ok([...heart.meshByGroup.values()].every(m => !m.visible));

    const blind = { ...review, needFrozenHeart: false };
    assert.notEqual(simInputKey(blind), simInputKey(review));
    core.setInput(blind);
    const hidden = core.step(0);
    assert.ok(hidden?.frozen && !hidden.frozenHeartState);
  } finally {
    core.dispose();
  }
}
