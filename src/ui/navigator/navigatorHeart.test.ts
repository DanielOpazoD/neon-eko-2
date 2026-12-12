import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { AORTA_GROUP, MESH_GROUPS, type MeshGroup } from '@/simulator/anatomy/heartMesh';
import { IMAGE_ANATOMY_LABELS } from '@/simulator/anatomy/structurePalette';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import type { MeshReply } from '@/workers/heartMesh.worker';
import { MESH_PHASE_ORDER } from './navigatorBudget';
import { createHeartMeshes, structureHoverTarget, type HeartFrameState } from './navigatorHeart';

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
    fan: { depthCm: 16, sectorDeg: 75 },
    segments: { on: false, model: 'LV_AHA17', selected: null, hovered: null },
    structure: null,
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

describe('the imaging plane traced on the intact heart', () => {
  it('injects the trace into every outer surface and draws it only with the heart intact', () => {
    const heart = createHeartMeshes(new THREE.Scene(), new THREE.Plane(), 16);
    const ids = ['lv-myocardium', 'left-atrium', 'thoracic-aorta', 'coronary-arteries'];
    heart.addPhase({ ...reply(0), groups: ids.map((id) => group(id, 0)) }, FRAME);
    // three's own standard program, so a chunk renamed in a three update fails here rather than drawing black
    const shaders = ids.map((id) => {
      const mat = heart.meshByGroup.get(id)!.material as THREE.MeshStandardMaterial;
      const shader = {
        uniforms: {} as Record<string, { value: unknown }>,
        vertexShader: THREE.ShaderLib.standard.vertexShader,
        fragmentShader: THREE.ShaderLib.standard.fragmentShader,
      };
      mat.onBeforeCompile(shader as never, undefined as never);
      return shader;
    });
    for (const [i, s] of shaders.entries()) {
      assert.match(s.vertexShader, /vTraceWorld = \(modelMatrix \* vec4\(transformed, 1\.0\)\)\.xyz;/, ids[i]);
      assert.match(s.fragmentShader, /uniform float uTraceOn;/, ids[i]);
      const traceAt = s.fragmentShader.indexOf('uTraceOn > 0.5');
      assert.ok(traceAt > 0 && traceAt < s.fragmentShader.indexOf('#include <opaque_fragment>'), ids[i]);
      // one uniform set for all: the frame's update moves every surface's trace
      assert.equal(s.uniforms['uTraceOn'], shaders[0]!.uniforms['uTraceOn']);
    }
    const u = shaders[0]!.uniforms as Record<string, { value: number | THREE.Vector3 }>;
    heart.update(state(0));
    assert.equal(u['uTraceOn']!.value, 1);
    assert.equal(u['uTraceDepth']!.value, 16);
    assert.ok(Math.abs((u['uTraceTanHalf']!.value as number) - Math.tan((37.5 * Math.PI) / 180)) < 1e-12);
    assert.deepEqual((u['uTraceNormal']!.value as THREE.Vector3).toArray(), [0, 1, 0]);
    // cut open, the caps draw the face; in the exam the anatomy is not shown at all
    heart.update({ ...state(0), layers: { ...state(0).layers, cut: true } });
    assert.equal(u['uTraceOn']!.value, 0);
    heart.update({ ...state(0), anatomy: false });
    assert.equal(u['uTraceOn']!.value, 0);
  });
});

describe('a structure pointed at on the image lit on the 3D heart', () => {
  it('maps every image label to its own outer surface, or to nothing when that surface is shared or absent', () => {
    const groups = new Map([...MESH_GROUPS, AORTA_GROUP].map((g) => [g.id, g]));
    const myocardium = groups.get('lv-myocardium')!;
    // structures inside the heart that light the vessel or chamber they belong to
    const leadsTo = new Set<number>([Structure.Lvot, Structure.Rvot, Structure.AscendingAorta, Structure.LvCavity, Structure.RvCavity]);
    for (const key of Object.keys(IMAGE_ANATOMY_LABELS)) {
      const s = Number(key) as Structure;
      const t = structureHoverTarget(s);
      if (t === null || leadsTo.has(s)) continue;
      const g = t === 'lv' || t === 'rv' ? myocardium : groups.get(t);
      assert.ok(g, `${IMAGE_ANATOMY_LABELS[s]} → ${t}: no such group`);
      assert.ok(g.has(s, Tissue.Muscle) || g.has(s, Tissue.Blood), `${IMAGE_ANATOMY_LABELS[s]} is not in ${g.id}`);
    }
    // a group shared with other structures, or hidden on the intact heart, lights nothing
    for (const s of [Structure.CoronarySinus, Structure.Ivc, Structure.Svc, Structure.MitralAnterior, Structure.AorticValve,
      Structure.TricuspidValve, Structure.PulmonaryValve, Structure.InteratrialSeptum, Structure.Pericardium, Structure.Liver])
      assert.equal(structureHoverTarget(s), null, IMAGE_ANATOMY_LABELS[s]);
    assert.equal(structureHoverTarget(Structure.LvWallSeptal), 'lv');
    assert.equal(structureHoverTarget(Structure.ModeratorBand), 'rv');
    assert.equal(structureHoverTarget(Structure.DescendingAorta), 'thoracic-aorta');
    assert.equal(structureHoverTarget(Structure.PulmonaryArtery), 'pulmonary-artery');
    assert.equal(structureHoverTarget(null), null);
  });

  it('lifts only the pointed group, or the LV or RV vertices of the myocardium, and restores them', () => {
    const heart = createHeartMeshes(new THREE.Scene(), new THREE.Plane(), 16);
    // vertex 0 is LV wall (segment 3), vertices 1 and 2 RV wall (code 0)
    const myo: MeshGroup = { ...group('lv-myocardium', 0), segments: new Uint8Array([3, 0, 0]), ao: new Float32Array([1, 0.5, 1]) };
    heart.addPhase({ ...reply(0), groups: [myo, group('left-atrium', 0), group('right-atrium', 0)] }, FRAME);
    const emissive = (id: string) => (heart.meshByGroup.get(id)!.material as THREE.MeshStandardMaterial).emissive.getHex();
    const colors = () => [...(heart.meshByGroup.get('lv-myocardium')!.geometry.getAttribute('color').array as Float32Array)];
    const natural = colors();

    heart.update({ ...state(0), structure: Structure.LaCavity });
    assert.notEqual(emissive('left-atrium'), 0);
    assert.equal(emissive('right-atrium'), 0);
    assert.equal(emissive('lv-myocardium'), 0);
    assert.deepEqual(colors(), natural);
    heart.update({ ...state(0), structure: null });
    assert.equal(emissive('left-atrium'), 0);

    heart.update({ ...state(0), structure: Structure.LvWallSeptal });
    const lv = colors();
    assert.ok(lv[0]! > natural[0]! && lv[1]! > natural[1]!, 'the LV vertex is lifted');
    assert.deepEqual(lv.slice(3), natural.slice(3), 'the RV vertices are not');
    heart.update({ ...state(0), structure: Structure.RvWall });
    const rv = colors();
    assert.deepEqual(rv.slice(0, 3), natural.slice(0, 3));
    assert.ok(rv[3]! > natural[3]! && rv[6]! > natural[6]!);
    assert.ok(rv[4]! <= 0.5 && rv[7]! <= 1, 'the lift keeps the AO');
    heart.update({ ...state(0), structure: null });
    assert.deepEqual(colors(), natural);

    // never in the exam, nor with the segment layer on (the myocardium shows segments)
    heart.update({ ...state(0), anatomy: false, structure: Structure.LaCavity });
    assert.equal(emissive('left-atrium'), 0);
    heart.update({ ...state(0), segments: { ...state(0).segments, on: true }, structure: Structure.LaCavity });
    assert.equal(emissive('left-atrium'), 0);
  });
});
