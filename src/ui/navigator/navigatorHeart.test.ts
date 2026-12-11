import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import type { MeshGroup } from '@/simulator/anatomy/heartMesh';
import type { MeshReply } from '@/workers/heartMesh.worker';
import { MESH_PHASE_ORDER } from './navigatorBudget';
import { createHeartMeshes, type HeartFrameState } from './navigatorHeart';

const v = (x: number, y: number, z: number) => ({ x, y, z });
const FRAME = { origin: v(0, 0, 0), ex: v(1, 0, 0), ey: v(0, 1, 0), ez: v(0, 0, 1) };

/** One triangle per group, its first coordinate tagged with the slot so the geometry shown can be told apart. */
function group(id: string, slot: number): MeshGroup {
  return {
    id,
    label: id,
    color: 0x993333,
    opacity: 1,
    positions: new Float32Array([slot, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    indices: new Uint32Array([0, 1, 2]),
  };
}

function reply(index: number): MeshReply {
  const slot = MESH_PHASE_ORDER[index]!;
  // like the worker, only the first request carries the thoracic aorta
  const groups = [group('lv-myocardium', slot), ...(index === 0 ? [group('thoracic-aorta', slot)] : [])];
  return { caseId: 'test', index, total: 16, phase: slot / 16, groups, ms: 0 };
}

function state(phase: number): HeartFrameState {
  return {
    beam: { origin: v(0, 0, 0), forward: v(0, 0, -1), lateral: v(1, 0, 0), normal: v(0, 1, 0), contact: 1 },
    layers: { cut: false, heart: true, chambers: true, valves: true, vessels: true },
    anatomy: true,
    phase,
    segments: { on: false, model: 'LV_AHA17', selected: null, hovered: null },
  };
}

const slotShown = (mesh: THREE.Mesh | undefined) => mesh!.geometry.getAttribute('position').getX(0);

describe('3D heart phases arriving coarse to fine', () => {
  it('fills the slot of each phase and beats on the nearest filled slot from the fourth one on', () => {
    const heart = createHeartMeshes(new THREE.Scene(), new THREE.Plane(), 16);
    const lv = () => heart.meshByGroup.get('lv-myocardium');
    for (let i = 0; i < 3; i++) heart.addPhase(reply(i), FRAME); // slots 0, 5, 10
    assert.equal(heart.phasesReady(), 3);
    assert.equal(heart.slotFor(0.31), -1); // still: too few phases to beat
    heart.update(state(0.31));
    assert.equal(slotShown(lv()), 0);

    heart.addPhase(reply(3), FRAME); // slot 2
    assert.equal(heart.phasesReady(), 4);
    assert.equal(heart.slotFor(0.31), 5);
    assert.equal(heart.slotFor(0.45), 5); // slot 7: 2 back to 5, 3 ahead to 10
    assert.equal(heart.slotFor(0.9), 0); // slot 14 wraps to end-diastole
    heart.update(state(0.31));
    assert.equal(slotShown(lv()), 5);
    // the thoracic aorta, built with phase 0 only, keeps that geometry
    assert.equal(slotShown(heart.meshByGroup.get('thoracic-aorta')), 0);

    for (let i = 4; i < 16; i++) heart.addPhase(reply(i), FRAME);
    assert.equal(heart.phasesReady(), 16);
    heart.addPhase(reply(15), FRAME); // a repeated phase does not count twice
    assert.equal(heart.phasesReady(), 16);
    heart.update(state(7 / 16));
    assert.equal(slotShown(lv()), 7); // all slots filled: each phase shows its own slot
  });
});
