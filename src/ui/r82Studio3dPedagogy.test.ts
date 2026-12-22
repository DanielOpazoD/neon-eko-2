import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import * as THREE from 'three';
import { parsePrefs } from '@/app/prefs';
import {
  navigatorLayers,
  outlinedStructure,
  useSimStore,
  useStructureHover,
} from '@/app/store';
import type { MeshGroup } from '@/simulator/anatomy/heartMesh';
import { Structure } from '@/simulator/anatomy/tissue';
import type { MeshReply } from '@/workers/heartMesh.worker';
import {
  CUT_MAP_GRAY_FILL,
  CutMapPainter,
  computeStructureStats,
  labelObstacles,
  nearestSampleLut,
  resolveCutMapLeaderCallouts,
  splitPapillaryClusters,
} from './cutMap';
import { cutMapStoreChanged } from './cutMapInvalidation';
import { CutMapView } from './CutMapView';
import { navigatorStoreChanged, type NavigatorStoreSlice } from './navigator/navigatorBudget';
import { createCameraRig, projectAnatomicalTriad } from './navigator/navigatorCamera';
import {
  SLAB_HALF_THICKNESS_CM,
  createHeartMeshes,
  groupHoverInfo,
  orientCutPlane,
  orientSlabPlanes,
  type HeartFrameState,
} from './navigator/navigatorHeart';
import { attachNavigatorInput } from './navigator/navigatorInput';
import { resolveCompareSnapshot } from './ReferenceEchoLightbox';
import { TopBar } from './TopBar';
import { TorsoView } from './TorsoView';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';

const v = (x: number, y: number, z: number) => ({ x, y, z });
const FRAME = { origin: v(0, 0, 0), ex: v(1, 0, 0), ey: v(0, 1, 0), ez: v(0, 0, 1) };

function staged<T extends object>(store: { getInitialState: () => T }, patch: Partial<T>, run: () => void): void {
  const initial = store.getInitialState();
  const saved: Partial<T> = {};
  for (const k of Object.keys(patch) as (keyof T)[]) saved[k] = initial[k];
  Object.assign(initial, patch);
  try {
    run();
  } finally {
    Object.assign(initial, saved);
  }
}

function makeGroup(id: string, color = 0x8e242a): MeshGroup {
  return {
    id,
    label: id,
    color,
    opacity: id.includes('cavity') ? 0.55 : 1,
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    indices: new Uint32Array([0, 1, 2]),
  };
}

function heartState(over: Partial<HeartFrameState> = {}): HeartFrameState {
  return {
    beam: { origin: v(0, 0, 0), forward: v(0, 0, -1), lateral: v(1, 0, 0), normal: v(0, 1, 0), contact: 1 },
    layers: { cut: false, cutMode: 'off', heart: true, chambers: true, valves: true, vessels: true },
    anatomy: true,
    phase: 0,
    fan: { depthCm: 16, sectorDeg: 75 },
    segments: { on: false, model: 'LV_AHA17', selected: null, hovered: null },
    structure: null,
    ...over,
  };
}

describe('R82 · Store, prefs, invalidation & Exam Mode lockdown for 3D Slab and Grayscale CutMap', () => {
  it('migrates legacy navCut prefs, persists navCutMode & navGray, and locks down Exam Mode', () => {
    const legacy = parsePrefs({ navCut: true });
    assert.equal(legacy.navCut, true);
    assert.equal(legacy.navCutMode, 'half');

    const slabPref = parsePrefs({ navCutMode: 'slab', navGray: true });
    assert.equal(slabPref.navCutMode, 'slab');
    assert.equal(slabPref.navCut, true);
    assert.equal(slabPref.navGray, true);

    const bad = parsePrefs({ navCutMode: 'invalid', navGray: 'yes' });
    assert.equal(bad.navCutMode, undefined);
    assert.equal(bad.navGray, undefined);

    const saved = useSimStore.getState();
    try {
      saved.setUi({ navCutMode: 'slab', navGray: true });
      assert.equal(useSimStore.getState().ui.navCut, true);
      assert.equal(useSimStore.getState().ui.navCutMode, 'slab');
      assert.equal(navigatorLayers({ mode: 'sandbox', ui: useSimStore.getState().ui }).cutMode, 'slab');
      assert.equal(navigatorLayers({ mode: 'exam', ui: useSimStore.getState().ui }).cutMode, 'off');
      assert.equal(navigatorLayers({ mode: 'exam', ui: useSimStore.getState().ui }).cut, false);

      saved.setUi({ navCut: false });
      assert.equal(useSimStore.getState().ui.navCutMode, 'off');
      // Conflicting dual-key patch obeys authoritative navCutMode
      saved.setUi({ navCut: false, navCutMode: 'slab' });
      assert.equal(useSimStore.getState().ui.navCut, true);
      assert.equal(useSimStore.getState().ui.navCutMode, 'slab');
    } finally {
      saved.setUi({ navCut: saved.ui.navCut, navCutMode: saved.ui.navCutMode, navGray: saved.ui.navGray });
    }
  });

  it('invalidates navigator on navCutMode changes and CutMap on navGray changes', () => {
    const baseNav: NavigatorStoreSlice = {
      probe: {},
      mode: 'sandbox',
      frozen: false,
      settings: { depthCm: 16, sectorDeg: 75 },
      reviewMarkers: [],
      reviewSelectedId: null,
      ui: {
        showSkeleton: true,
        navSkin: true,
        navHeart: true,
        navChambers: true,
        navValves: true,
        navVessels: true,
        navSegments: false,
        navWindows: true,
        navAxes: true,
        navCut: true,
        navCutMode: 'half',
        navSplit: true,
        navLabels: true,
        segmentModel: 'LV_AHA17',
        selectedSegment: null,
        reviewMode: false,
        showHints: true,
      },
    };
    assert.equal(
      navigatorStoreChanged(baseNav, { ...baseNav, ui: { ...baseNav.ui, navCutMode: 'slab' } }),
      true,
    );

    const st = useSimStore.getState();
    const baseCut = {
      caseId: st.caseId,
      cinePlaying: false,
      mode: st.mode,
      probe: st.probe,
      settings: { invertLR: false, zoom: 1 },
      ui: {
        navLabels: true,
        navGray: false,
        navSegments: false,
        segmentModel: 'LV_AHA17' as const,
        selectedSegment: null,
      },
    };
    assert.equal(
      cutMapStoreChanged(baseCut, { ...baseCut, ui: { ...baseCut.ui, navGray: true } }),
      true,
    );
  });
});

describe('R82 · 3D Surface Trace Halo, Thin-Section Slab, RV/LV Nuance & Camera Triad/Presets', () => {
  it('orients parallel slab planes straddling cutPlane and configures 2-plane clipping + trace halo', () => {
    const cutPlane = new THREE.Plane();
    const slabPlanes = { front: new THREE.Plane(), back: new THREE.Plane() };
    const beam = { origin: v(1, 2, -5), normal: v(0, 1, 0) };
    orientCutPlane(cutPlane, beam, v(1, 12, -5));
    orientSlabPlanes(slabPlanes.front, slabPlanes.back, cutPlane, SLAB_HALF_THICKNESS_CM);

    // Point on plane (d = 0) and points within ±0.95 cm stay inside both planes
    for (const dy of [-0.9, 0, 0.9]) {
      const p = new THREE.Vector3(1, 2 + dy, -5);
      assert.ok(slabPlanes.front.distanceToPoint(p) >= 0, `dy=${dy} front`);
      assert.ok(slabPlanes.back.distanceToPoint(p) >= 0, `dy=${dy} back`);
    }
    // Points outside ±0.95 cm are clipped by one of the two planes
    const farFront = new THREE.Vector3(1, 2 + 1.5, -5);
    const farBack = new THREE.Vector3(1, 2 - 1.5, -5);
    assert.ok(
      slabPlanes.front.distanceToPoint(farFront) < 0 || slabPlanes.back.distanceToPoint(farFront) < 0,
    );
    assert.ok(
      slabPlanes.front.distanceToPoint(farBack) < 0 || slabPlanes.back.distanceToPoint(farBack) < 0,
    );

    const scene = new THREE.Scene();
    const heart = createHeartMeshes(scene, cutPlane, 16, slabPlanes);
    const reply: MeshReply = {
      caseId: 'test',
      index: 0,
      total: 16,
      phase: 0,
      groups: [makeGroup('lv-myocardium'), makeGroup('lv-cavity'), makeGroup('valves', 0xe3d4a3)],
      ms: 0,
    };
    heart.addPhase(reply, FRAME);

    // Verify halo + bright cyan core GLSL compiles into standard shader
    const myoMat = heart.meshByGroup.get('lv-myocardium')!.material as THREE.MeshStandardMaterial;
    const shader = {
      uniforms: {} as Record<string, { value: unknown }>,
      vertexShader: THREE.ShaderLib.standard.vertexShader,
      fragmentShader: THREE.ShaderLib.standard.fragmentShader,
    };
    myoMat.onBeforeCompile(shader as never, undefined as never);
    assert.match(shader.fragmentShader, /traceHaloW/);
    assert.match(shader.fragmentShader, /vec3\(0\.49, 1\.0, 0\.90\)/);

    // Slab mode: 2 clipping planes, trace ON, valves visible, inner blood hidden
    heart.update(
      heartState({
        layers: { cut: true, cutMode: 'slab', heart: true, chambers: true, valves: true, vessels: true },
      }),
    );
    assert.equal(myoMat.clippingPlanes?.length, 2);
    assert.equal(shader.uniforms['uTraceOn']!.value, 1);
    assert.equal(heart.meshByGroup.get('valves')!.visible, true);
    assert.equal(heart.meshByGroup.get('lv-cavity')!.visible, false);

    // Exam mode: trace strictly OFF
    heart.update(
      heartState({
        anatomy: false,
        layers: { cut: true, cutMode: 'slab', heart: false, chambers: false, valves: false, vessels: false },
      }),
    );
    assert.equal(shader.uniforms['uTraceOn']!.value, 0);
  });

  it('applies subtle RV vs LV chromatic tint on full myocardium mesh and classifies picked 3D groups', () => {
    // 12-vertex synthetic myocardium spanning both LV lateral (az ≈ 0) and RV free-wall (az ≈ 2.6 rad)
    const positions = new Float32Array(12 * 3);
    const normals = new Float32Array(12 * 3);
    const indices = new Uint32Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    for (let i = 0; i < 12; i++) {
      const ang = i < 6 ? 0.1 : 2.6; // LV lateral vs RV free wall
      positions[i * 3] = Math.cos(ang) * 3;
      positions[i * 3 + 1] = Math.sin(ang) * 3;
      positions[i * 3 + 2] = 1.0;
      normals[i * 3 + 2] = 1;
    }
    const heart = createHeartMeshes(new THREE.Scene(), new THREE.Plane(), 16);
    heart.addPhase(
      {
        caseId: 'test',
        index: 0,
        total: 16,
        phase: 0,
        groups: [{ id: 'lv-myocardium', label: 'myo', color: 0x8e242a, opacity: 1, positions, normals, indices }],
        ms: 0,
      },
      FRAME,
    );
    const colAttr = heart.meshByGroup.get('lv-myocardium')!.geometry.getAttribute('color') as THREE.BufferAttribute;
    const lvR = colAttr.getX(0), lvB = colAttr.getZ(0);
    const rvR = colAttr.getX(7), rvB = colAttr.getZ(7);
    assert.ok(rvR < lvR && rvB > lvB, 'RV sector shifts subtly cooler/plummer than warm crimson LV wall');

    assert.equal(groupHoverInfo('left-atrium')?.structure, Structure.LaCavity);
    assert.equal(groupHoverInfo('pulmonary-artery')?.structure, Structure.PulmonaryArtery);
    assert.equal(groupHoverInfo('lv-myocardium', { x: -2.5, y: 1.5, z: 1 })?.structure, Structure.RvWall);
    assert.equal(groupHoverInfo('lv-myocardium', { x: 2.5, y: 0, z: 1 })?.structure, Structure.LvWallSeptal);
    // LV septal segment code (AHA seg 2/3) takes priority over azimuth so cut-face septum never reads as RV wall
    assert.equal(groupHoverInfo('lv-myocardium', { x: -2.5, y: 1.5, z: 1 }, 2)?.structure, Structure.LvWallSeptal);
    assert.equal(groupHoverInfo('lv-myocardium', { x: 2.5, y: 0, z: 1 }, 5)?.structure, Structure.LvWallLateral);
  });

  it('positions anatomical camera presets accurately and projects sorted I/S/A triad axes', () => {
    const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
    const rig = createCameraRig(camera, () => null, () => {});

    rig.zoom.preset('anterior');
    assert.ok(camera.position.z > rig.orbit.tz + 30);
    const triadAnt = projectAnatomicalTriad(camera);
    assert.equal(triadAnt.length, 3);
    assert.ok(triadAnt[0]!.depth <= triadAnt[1]!.depth && triadAnt[1]!.depth <= triadAnt[2]!.depth);
    const axisI = triadAnt.find((a) => a.id === 'I')!;
    const axisS = triadAnt.find((a) => a.id === 'S')!;
    assert.ok(axisI.dx > 0.9, 'patient Left (+X) points screen-right in anterior view');
    assert.ok(axisS.dy < -0.9, 'Superior (+Y) points screen-up (negative SVG Y) in anterior view');

    rig.zoom.preset('posterior');
    assert.ok(camera.position.z < rig.orbit.tz - 30);
    rig.zoom.preset('left');
    assert.ok(camera.position.x > rig.orbit.tx + 30);
    rig.zoom.preset('right');
    assert.ok(camera.position.x < rig.orbit.tx - 30);
    rig.zoom.preset('superior');
    assert.ok(camera.position.y > rig.orbit.ty + 30);
    const elBefore = rig.orbit.el;
    rig.orbitBy(0.05, 0);
    assert.ok(Math.abs(rig.orbit.el - elBefore) < 1e-6, 'horizontal drag from superior preset must not snap elevation down');
  });

  it('picks 3D heart structures to sync CutMap/2D hover, respects slab clipping, and locks out Exam Mode', () => {
    assert.equal(outlinedStructure({ id: Structure.LaCavity, source: 'heart' }), Structure.LaCavity);
    assert.equal(outlinedStructure({ id: Structure.LaCavity, source: 'image' }), null);

    const camera = new THREE.PerspectiveCamera(35, 1, 1, 300);
    camera.position.set(0, 0, 20);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld(true);
    const rig = createCameraRig(camera, () => null, () => {});
    camera.position.set(0, 0, 20);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld(true);

    // Square quad for left-atrium centered at (0, 0, 0) facing +Z
    const laGeom = new THREE.BufferGeometry();
    laGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-3, -3, 0, 3, -3, 0, 3, 3, 0, -3, 3, 0]), 3));
    laGeom.setIndex([0, 1, 2, 0, 2, 3]);
    const laMesh = new THREE.Mesh(laGeom, new THREE.MeshStandardMaterial({ color: 0x7d2633 }));
    laMesh.updateMatrixWorld(true);

    const children: unknown[] = [];
    const fakeEl = () => ({
      children: [] as { textContent?: string; style: Record<string, string> }[],
      className: '',
      style: {} as Record<string, string>,
      offsetWidth: 80,
      offsetHeight: 24,
      setAttribute: () => {},
      append(...c: unknown[]) {
        (this.children as unknown[]).push(...c);
      },
    });
    const dom = Object.assign(new EventTarget(), {
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 200, height: 200 }),
      setPointerCapture: () => {},
    });
    let pendingRaf: (() => void) | null = null;
    const prevWin = globalThis.window;
    const prevDoc = globalThis.document;
    const prevRaf = globalThis.requestAnimationFrame;
    const prevCaf = globalThis.cancelAnimationFrame;
    Object.assign(globalThis, {
      window: new EventTarget(),
      document: { createElement: fakeEl },
      requestAnimationFrame: (cb: () => void) => {
        pendingRaf = cb;
        return 1;
      },
      cancelAnimationFrame: () => {
        pendingRaf = null;
      },
    });

    const hoveredGroups: (string | null)[] = [];
    const cutPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
    const slabPlanes = {
      front: new THREE.Plane(new THREE.Vector3(0, 0, 1), 1),
      back: new THREE.Plane(new THREE.Vector3(0, 0, -1), 1),
    };
    const prevStore = useSimStore.getState();
    useStructureHover.setState({ id: null, source: null, bone: 0 });
    const detach = attachNavigatorInput({
      el: { appendChild: (c: unknown) => children.push(c), removeChild: () => {} } as unknown as HTMLDivElement,
      dom: dom as unknown as HTMLCanvasElement,
      camera,
      rig,
      dragAction: { current: 'probe' },
      marker: new THREE.Object3D(),
      probe: new THREE.Object3D(),
      heart: {
        meshByGroup: new Map([['left-atrium', laMesh]]),
        lvSegmentsByGeom: new Map(),
      } as never,
      cutPlane,
      slabPlanes,
      onHeartGroupHover: (g) => hoveredGroups.push(g),
      body: () => ({ thorax: null, heartFrame: null, skin: null, skeleton: null, ghost: null }),
    });

    const moveCenter = () => {
      dom.dispatchEvent(Object.assign(new Event('mousemove'), { clientX: 100, clientY: 100 }));
      pendingRaf?.();
      pendingRaf = null;
    };

    try {
      useSimStore.setState({ mode: 'sandbox', ui: { ...prevStore.ui, navSegments: false, navCutMode: 'off', navCut: false } });
      moveCenter();
      assert.equal(useStructureHover.getState().id, Structure.LaCavity);
      assert.equal(useStructureHover.getState().source, 'heart');
      assert.equal(hoveredGroups.at(-1), 'left-atrium');

      // Slab clipping hides the mesh when slab sits at z in [3, 5] (mesh is at z = 0)
      slabPlanes.front.set(new THREE.Vector3(0, 0, 1), -3);
      slabPlanes.back.set(new THREE.Vector3(0, 0, -1), 5);
      useSimStore.setState({ ui: { ...prevStore.ui, navCutMode: 'slab', navCut: true } });
      moveCenter();
      assert.equal(useStructureHover.getState().id, null);
      assert.equal(hoveredGroups.at(-1), null);

      // Exam mode clears active 3D hover immediately via store subscription even without mousemove/mouseleave
      useSimStore.setState({ mode: 'sandbox', ui: { ...prevStore.ui, navSegments: false, navCutMode: 'off', navCut: false } });
      moveCenter();
      assert.equal(useStructureHover.getState().id, Structure.LaCavity);
      useSimStore.setState({ mode: 'exam' });
      assert.equal(useStructureHover.getState().id, null);
      assert.equal(hoveredGroups.at(-1), null);
      // And stays blocked on further moves in exam mode
      moveCenter();
      assert.equal(useStructureHover.getState().id, null);
    } finally {
      detach();
      useSimStore.setState({ mode: prevStore.mode, ui: prevStore.ui });
      useStructureHover.setState({ id: null, source: null, bone: 0 });
      Object.assign(globalThis, { window: prevWin, document: prevDoc, requestAnimationFrame: prevRaf, cancelAnimationFrame: prevCaf });
    }
  });
});

describe('R82 · CutMap Grayscale, Dual Papillary AL/PM Split, Marginal Leaders & Compare Lightbox', () => {
  it('renders acoustic echogenicity hierarchy in grayscale CutMap palette', () => {
    const lum = (s: Structure) => {
      const [r, g, b] = CUT_MAP_GRAY_FILL[s]!;
      assert.ok(Math.abs(r - g) <= 8 && Math.abs(g - b) <= 8, `neutral grey for ${s}`);
      return (r + g + b) / 3;
    };
    assert.ok(lum(Structure.Pericardium) > lum(Structure.MitralAnterior));
    assert.ok(lum(Structure.MitralAnterior) > lum(Structure.LvWallSeptal));
    assert.ok(lum(Structure.LvWallSeptal) > lum(Structure.LvCavity));

    const polar = { lines: 64, samples: 80, sectorRad: 1.3, depthCm: 16 };
    const mapping = computeSectorMapping({ ...polar, elevationSamples: 1, focusCm: 0 }, 160, 120, false);
    const painter = new CutMapPainter(polar, mapping);
    const structure = new Uint8Array(polar.lines * polar.samples).fill(Structure.LvWallSeptal);
    const rgbaColor = new Uint8ClampedArray(160 * 120 * 4);
    const rgbaGray = new Uint8ClampedArray(160 * 120 * 4);
    painter.paint(rgbaColor, structure, null, null, false);
    painter.paint(rgbaGray, structure, null, null, true);
    const center = (60 * 160 + 80) * 4;
    assert.ok(rgbaColor[center]! > rgbaColor[center + 2]! + 15, 'color mode preserves warm myocardial hue');
    assert.ok(Math.abs(rgbaGray[center]! - rgbaGray[center + 2]!) <= 10, 'grayscale mode is neutral');
  });

  it('splits PSAX-PM papillary clusters into Pap. AL / Pap. PM (respecting invertLR) and anchors leaders inside tissue', () => {
    const W = 280;
    const H = 200;
    const polar = { lines: 96, samples: 120, sectorRad: 1.35, depthCm: 16 };
    const mapping = computeSectorMapping({ ...polar, elevationSamples: 1, focusCm: 0 }, W, H, false);
    const lut = nearestSampleLut(polar, mapping);
    const ids = new Uint8Array(polar.lines * polar.samples).fill(Structure.LvCavity);

    // Stamp two separated papillary clusters (PM left-bottom, AL right-bottom) + a mitral leaflet
    const stampDisk = (cx: number, cy: number, r: number, id: Structure) => {
      for (let y = cy - r; y <= cy + r; y++) {
        for (let x = cx - r; x <= cx + r; x++) {
          if ((x - cx) ** 2 + (y - cy) ** 2 > r * r) continue;
          const k = lut[y * W + x];
          if (k !== undefined && k >= 0) ids[k] = id;
        }
      }
    };
    stampDisk(112, 122, 7, Structure.PapillaryMuscle); // screen left -> Pap. PM
    stampDisk(168, 122, 7, Structure.PapillaryMuscle); // screen right -> Pap. AL
    stampDisk(140, 88, 4, Structure.MitralAnterior);   // thin valve dropped from inline

    const papsStd = splitPapillaryClusters(lut, ids, W, false);
    assert.equal(papsStd.length, 2);
    assert.equal(papsStd[0]!.text, 'Pap. PM');
    assert.equal(papsStd[1]!.text, 'Pap. AL');
    for (const p of papsStd) {
      const k = lut[p.ay * W + p.ax]!;
      assert.ok(k >= 0 && ids[k] === Structure.PapillaryMuscle, 'papillary anchor must lie strictly inside muscle');
    }

    const papsFlip = splitPapillaryClusters(lut, ids, W, true);
    assert.equal(papsFlip[0]!.text, 'Pap. AL');
    assert.equal(papsFlip[1]!.text, 'Pap. PM');

    const stats = computeStructureStats(lut, ids, W);
    const measure = (text: string) => ({ w: text.length * 6.5 + 4, h: 14 });
    const obstacles = labelObstacles(mapping, polar.depthCm);
    const inlineIn = [
      { id: Structure.LvCavity, text: 'VI', x: 140, y: 112 },
      { id: Structure.PapillaryMuscle, text: 'MP', x: 112, y: 122 },
    ];

    // Live frame emits zero leader callouts
    const liveRes = resolveCutMapLeaderCallouts(inlineIn, stats, lut, ids, W, H, mapping, measure, obstacles, false, false);
    assert.equal(liveRes.leaders.length, 0);
    assert.equal(liveRes.inline.length, 2);

    // Still frozen frame splits Pap. AL / Pap. PM, removes generic MP, rescues VM, and avoids collisions
    const frozenRes = resolveCutMapLeaderCallouts(inlineIn, stats, lut, ids, W, H, mapping, measure, obstacles, true, false);
    assert.ok(!frozenRes.inline.some((l) => l.id === Structure.PapillaryMuscle), 'generic MP suppressed once AL/PM split');
    const texts = frozenRes.leaders.map((l) => l.text);
    assert.ok(texts.includes('Pap. PM') && texts.includes('Pap. AL'), `expected Pap. AL & Pap. PM, got ${texts}`);
    assert.ok(texts.includes('VM'), `expected rescued mitral valve VM, got ${texts}`);
    // PW/TDI gate tag matching 'VM' suppresses duplicate leader callout
    const gateDedup = resolveCutMapLeaderCallouts(inlineIn, stats, lut, ids, W, H, mapping, measure, obstacles, true, false, 'VM');
    assert.ok(!gateDedup.leaders.some((l) => l.text === 'VM'), 'gate tag text must not be duplicated by a leader');
    // Single contiguous horizontal papillary bar (no gap) must NOT falsely split into Pap. AL / Pap. PM
    const singleIds = new Uint8Array(polar.lines * polar.samples).fill(Structure.LvCavity);
    for (let y = 118; y <= 126; y++) {
      for (let x = 110; x <= 170; x++) {
        const k = lut[y * W + x];
        if (k !== undefined && k >= 0) singleIds[k] = Structure.PapillaryMuscle;
      }
    }
    assert.equal(splitPapillaryClusters(lut, singleIds, W, false).length, 0, 'contiguous single papillary must not split');
    for (const l of frozenRes.leaders) {
      const k = lut[l.ay * W + l.ax]!;
      assert.ok(k >= 0 && ids[k] === l.id, `leader ${l.text} anchor (${l.ax},${l.ay}) must sit on tissue id ${l.id}`);
      // Elbow never reverses past anchor
      if (l.side === 'left') assert.ok(l.elbowX < l.ax && l.lx < l.elbowX, `monotonic left elbow for ${l.text}`);
      else assert.ok(l.elbowX > l.ax && l.lx > l.elbowX, `monotonic right elbow for ${l.text}`);
    }
    // Zero pairwise overlap among placed leader label boxes
    const boxes = frozenRes.leaders.map((l) => {
      const { w, h } = measure(l.text);
      return l.side === 'left'
        ? { x0: l.lx, y0: l.ly - h / 2, x1: l.lx + w, y1: l.ly + h / 2 }
        : { x0: l.lx - w, y0: l.ly - h / 2, x1: l.lx, y1: l.ly + h / 2 };
    });
    for (let i = 0; i < boxes.length; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i]!, b = boxes[j]!;
        const overlap = a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;
        assert.equal(overlap, false, `leader labels ${i} and ${j} must not overlap`);
      }
    }
  });

  it('renders minimalist TorsoView 3D section toggle (hidden in exam), CutMapView Gris toggle, TopBar Present button & Compare helper', () => {
    const baseUi = useSimStore.getInitialState().ui;
    staged(
      useSimStore,
      { mode: 'sandbox', ui: { ...baseUi, navCutMode: 'slab', navCut: true, navGray: true, navSegments: false, screen: 'simulator' } },
      () => {
        const torsoSandbox = renderToStaticMarkup(createElement(TorsoView));
        assert.match(torsoSandbox, /nav-cut-btn active slab/);
        assert.match(torsoSandbox, />Lámina<\/button>/);

        const cutHtml = renderToStaticMarkup(createElement(CutMapView));
        assert.match(cutHtml, /cut-gray-btn active/);

        const topHtml = renderToStaticMarkup(createElement(TopBar));
        assert.match(topHtml, /topbar-present-btn/);
      },
    );

    staged(useSimStore, { mode: 'exam', ui: { ...baseUi, navCutMode: 'slab', navCut: true } }, () => {
      const torsoExam = renderToStaticMarkup(createElement(TorsoView));
      assert.doesNotMatch(torsoExam, /nav-cut-btn/, 'Exam mode hides 3D heart sectioning controls');
    });

    assert.deepEqual(
      resolveCompareSnapshot([{ dataUrl: 'data:image/jpeg;base64,OLD', viewScore: 88 }], () => 'data:image/jpeg;base64,LIVE'),
      { dataUrl: 'data:image/jpeg;base64,LIVE', source: 'live' },
    );
    assert.deepEqual(
      resolveCompareSnapshot([{ dataUrl: 'data:image/jpeg;base64,SAVED', viewScore: 91 }], () => null),
      { dataUrl: 'data:image/jpeg;base64,SAVED', source: 'capture', viewScore: 91 },
    );
    assert.equal(resolveCompareSnapshot([], () => null), null);
  });
});
