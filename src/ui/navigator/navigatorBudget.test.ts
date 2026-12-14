import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { createThoraxModel, type PatientState } from '@/simulator/anatomy/thoraxModel';
import {
  computeNavigatorMinIntervalMs,
  isSoftwareWebglRenderer,
  MESH_PHASE_ORDER,
  MIN_BEATING_PHASES,
  navigatorHudChanged,
  navigatorScenePatient,
  navigatorStoreChanged,
  nearestFilledSlot,
  phaseSlot,
  shouldRenderNavigatorFrame,
  type NavigatorFrameBudgetInput,
  type NavigatorStoreSlice,
} from './navigatorBudget';

function baseBudget(overrides: Partial<NavigatorFrameBudgetInput> = {}): NavigatorFrameBudgetInput {
  return {
    hidden: false,
    width: 360,
    height: 480,
    hasThorax: true,
    anatomy: true,
    dirty: false,
    phaseIdx: 0,
    shownPhaseIdx: 0,
    phasesReady: 10,
    shownPhasesReady: 10,
    totalPhases: 10,
    nowMs: 1000,
    lastRenderAtMs: 500,
    lastCostMs: 5,
    softwareGl: false,
    ...overrides,
  };
}

function baseSlice(): NavigatorStoreSlice {
  return {
    probe: { x: 0 },
    mode: 'free',
    frozen: false,
    patient: { respiration: 'expiration' },
    settings: { depthCm: 16, sectorDeg: 80 },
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
      navWindows: false,
      navAxes: false,
      navCut: true,
      navSplit: false,
      navLabels: false,
      segmentModel: 'aha17',
      selectedSegment: null,
      reviewMode: false,
      showHints: true,
    },
  };
}

describe('Torso 3D navigator render budget & invalidation', () => {
  it('detects software WebGL renderers and enforces a protective frame interval floor', () => {
    assert.equal(isSoftwareWebglRenderer('ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device))'), true);
    assert.equal(isSoftwareWebglRenderer('llvmpipe (LLVM 15.0.6, 256 bits)'), true);
    assert.equal(isSoftwareWebglRenderer('ANGLE (Apple, Apple M3 Pro, OpenGL 4.1)'), false);

    assert.equal(computeNavigatorMinIntervalMs(4, false), 0);
    assert.equal(computeNavigatorMinIntervalMs(40, false), 160);
    assert.equal(computeNavigatorMinIntervalMs(4, true), 350);
    assert.equal(computeNavigatorMinIntervalMs(120, true), 600);
  });

  it('skips idle frames, hidden tabs, collapsed containers, and too few phases to beat', () => {
    // Clean state with no changes must NOT render (no idle keepalive)
    assert.equal(shouldRenderNavigatorFrame(baseBudget()).shouldRender, false);

    // Pre-thorax renders once when dirty, never continuously when clean
    assert.equal(
      shouldRenderNavigatorFrame(baseBudget({ hasThorax: false, dirty: true })).shouldRender,
      true,
    );
    assert.equal(
      shouldRenderNavigatorFrame(baseBudget({ hasThorax: false, dirty: false })).shouldRender,
      false,
    );

    // Hidden tab or collapsed panel preserves dirty flag without drawing
    const hiddenRes = shouldRenderNavigatorFrame(baseBudget({ hidden: true, dirty: true }));
    assert.equal(hiddenRes.shouldRender, false);
    assert.equal(hiddenRes.nextDirty, true);

    const collapsedRes = shouldRenderNavigatorFrame(baseBudget({ width: 0, dirty: true }));
    assert.equal(collapsedRes.shouldRender, false);
    assert.equal(collapsedRes.nextDirty, true);

    // Fewer than MIN_BEATING_PHASES filled slots, or hidden anatomy, must not trigger beating redraws
    assert.equal(
      shouldRenderNavigatorFrame(
        baseBudget({ phasesReady: 3, shownPhasesReady: 3, phaseIdx: 3, shownPhaseIdx: 2 }),
      ).shouldRender,
      false,
    );
    // From MIN_BEATING_PHASES filled slots on, the heart beats on partial phases: a change of the slot shown renders
    assert.equal(
      shouldRenderNavigatorFrame(
        baseBudget({ phasesReady: 4, shownPhasesReady: 4, phaseIdx: 3, shownPhaseIdx: 2 }),
      ).shouldRender,
      true,
    );
    // …while the same slot shown (the cycle phase moved but the nearest filled slot did not) draws nothing
    assert.equal(
      shouldRenderNavigatorFrame(
        baseBudget({ phasesReady: 4, shownPhasesReady: 4, phaseIdx: 2, shownPhaseIdx: 2 }),
      ).shouldRender,
      false,
    );
    // a newly filled slot always redraws once, even before the heart beats
    assert.equal(
      shouldRenderNavigatorFrame(baseBudget({ phasesReady: 2, shownPhasesReady: 1 })).shouldRender,
      true,
    );
    assert.equal(
      shouldRenderNavigatorFrame(
        baseBudget({ anatomy: false, phaseIdx: 3, shownPhaseIdx: 2 }),
      ).shouldRender,
      false,
    );

    // Once all phases are ready and anatomy is visible, a new phase renders on hardware GL,
    // while software GL defers until minIntervalMs elapses
    assert.equal(
      shouldRenderNavigatorFrame(
        baseBudget({ phaseIdx: 3, shownPhaseIdx: 2, nowMs: 600, lastRenderAtMs: 500 }),
      ).shouldRender,
      true,
    );
    const swDeferred = shouldRenderNavigatorFrame(
      baseBudget({
        phaseIdx: 3,
        shownPhaseIdx: 2,
        nowMs: 600,
        lastRenderAtMs: 500,
        softwareGl: true,
      }),
    );
    assert.equal(swDeferred.shouldRender, false);
    assert.equal(swDeferred.nextDirty, true);

    // Genuine canvas resize (forceImmediate) bypasses software-WebGL cooldown so the cleared framebuffer repaints
    const swResized = shouldRenderNavigatorFrame(
      baseBudget({
        dirty: true,
        nowMs: 600,
        lastRenderAtMs: 500,
        softwareGl: true,
        forceImmediate: true,
      }),
    );
    assert.equal(swResized.shouldRender, true);
    assert.equal(swResized.nextDirty, false);
  });

  it('asks for the heart phases coarse to fine, with phase 0 (and its thoracic aorta) first', () => {
    assert.equal(MESH_PHASE_ORDER.length, 16);
    assert.equal(new Set(MESH_PHASE_ORDER).size, 16);
    assert.ok(MESH_PHASE_ORDER.every((i) => Number.isInteger(i) && i >= 0 && i < 16));
    assert.deepEqual(MESH_PHASE_ORDER.slice(0, 2), [0, 5]);
    // each reply lands in its own slot
    assert.deepEqual(
      MESH_PHASE_ORDER.map((i) => phaseSlot(i / 16, 16)),
      [...MESH_PHASE_ORDER],
    );
    // the first MIN_BEATING_PHASES spread over the cycle: no gap wider than 6 of 16 slots
    const first = [...MESH_PHASE_ORDER.slice(0, MIN_BEATING_PHASES)].sort((a, b) => a - b);
    const gaps = first.map((s, i) => ((first[(i + 1) % first.length]! - s + 16) % 16) || 16);
    assert.ok(Math.max(...gaps) <= 6, `gaps ${gaps.join(',')}`);
  });

  it('maps a cycle phase to its slot and picks the nearest filled slot around the cycle', () => {
    assert.equal(phaseSlot(0, 16), 0);
    assert.equal(phaseSlot(0.31, 16), 5);
    assert.equal(phaseSlot(0.99, 16), 0); // wraps to end-diastole
    const filled: boolean[] = [];
    for (const s of MESH_PHASE_ORDER.slice(0, MIN_BEATING_PHASES)) filled[s] = true; // 0, 5, 10, 2
    assert.equal(nearestFilledSlot(5, filled, 16), 5); // filled: itself
    assert.equal(nearestFilledSlot(4, filled, 16), 5);
    assert.equal(nearestFilledSlot(7, filled, 16), 5); // 2 back vs 3 ahead
    assert.equal(nearestFilledSlot(14, filled, 16), 0); // wraps forward past the end of the cycle
    assert.equal(nearestFilledSlot(12, filled, 16), 10);
    assert.equal(nearestFilledSlot(1, filled, 16), 0); // a tie keeps the earlier slot
    assert.equal(nearestFilledSlot(15, [true], 16), 0); // only slot 0 filled: always slot 0
    assert.equal(nearestFilledSlot(3, [], 16), -1); // nothing filled
    // with every slot filled the slot shown is the phase's own slot (the beat is unchanged)
    const all = Array.from({ length: 16 }, () => true);
    for (let s = 0; s < 16; s++) assert.equal(nearestFilledSlot(s, all, 16), s);
  });

  it('ignores unrelated store updates (such as fpsUi) and flags navigator-relevant changes', () => {
    const a = baseSlice();
    const b = { ...a, settings: { ...a.settings } };
    assert.equal(navigatorStoreChanged(a, b), false);

    assert.equal(
      navigatorStoreChanged(a, { ...a, settings: { depthCm: 18, sectorDeg: 80 } }),
      true,
    );
    assert.equal(
      navigatorStoreChanged(a, { ...a, ui: { ...a.ui, navCut: false } }),
      true,
    );
    // «Ayudas de vista» shows or hides the intercostal tag beside the probe
    assert.equal(navigatorStoreChanged(a, { ...a, ui: { ...a.ui, showHints: false } }), true);
    // Freeze toggle invalidates the navigator so probe/fan sync immediately on freeze and unfreeze
    assert.equal(navigatorStoreChanged(a, { ...a, frozen: true }), true);
    assert.equal(navigatorStoreChanged({ ...a, frozen: true }, a), true);
    // Switching expiration <-> free-breathing invalidates in-place lung border without rebuilding the 3D scene
    assert.equal(
      navigatorStoreChanged(a, { ...a, patient: { respiration: 'free-breathing' } }),
      true,
    );
    assert.equal(
      navigatorStoreChanged({ ...a, patient: { respiration: 'free-breathing' } }, a),
      true,
    );
  });

  it('triggers redraws on frozen toggle and frozen cine scrubs in both Exam and Practice without extra live renders', () => {
    const live1 = { hud: { frozen: false, frameId: 10 } };
    const live2 = { hud: { frozen: false, frameId: 11 } };
    const frozen1 = { hud: { frozen: true, frameId: 10 } };
    const frozen2 = { hud: { frozen: true, frameId: 9 } };
    const empty = { hud: null };

    // Live playback: zero extra redraws from HUD stream
    assert.equal(navigatorHudChanged(empty, live1), false);
    assert.equal(navigatorHudChanged(live1, live2), false);

    // Freeze toggle, frozen cine scrub, and unfreeze toggle all mark dirty
    assert.equal(navigatorHudChanged(live1, frozen1), true);
    assert.equal(navigatorHudChanged(frozen1, frozen2), true);
    assert.equal(navigatorHudChanged(frozen2, live2), true);
    assert.equal(navigatorHudChanged(frozen2, empty), true);

    // Same frozen frame (e.g., storeFlash update on useHudStore) does not mark dirty
    assert.equal(navigatorHudChanged(frozen1, { hud: { frozen: true, frameId: 10 } }), false);

    // Verify end-to-end render decision for both Exam (anatomy: false) and Practice (anatomy: true)
    // even when the cardiac phase slot has not changed (e.g. probe swept across frames at matching phase)
    for (const anatomy of [false, true]) {
      const liveDirty = navigatorHudChanged(live1, live2);
      assert.equal(
        shouldRenderNavigatorFrame(baseBudget({ anatomy, dirty: liveDirty, phaseIdx: 3, shownPhaseIdx: 3 }))
          .shouldRender,
        false,
        `anatomy=${anatomy}: live playback should not trigger extra render`,
      );

      const scrubDirty = navigatorHudChanged(frozen1, frozen2);
      assert.equal(
        shouldRenderNavigatorFrame(baseBudget({ anatomy, dirty: scrubDirty, phaseIdx: 3, shownPhaseIdx: 3 }))
          .shouldRender,
        true,
        `anatomy=${anatomy}: frozen cine scrub must trigger redraw`,
      );

      const unfreezeDirty = navigatorStoreChanged({ ...baseSlice(), frozen: true }, baseSlice());
      assert.equal(
        shouldRenderNavigatorFrame(baseBudget({ anatomy, dirty: unfreezeDirty, phaseIdx: 3, shownPhaseIdx: 3 }))
          .shouldRender,
        true,
        `anatomy=${anatomy}: unfreeze toggle must trigger redraw`,
      );
    }
  });

  it('builds the expiratory scene for free breathing, so Esp ↔ Libre does not rebuild the 3D', () => {
    const exp: PatientState = { position: 'left-lateral', respiration: 'expiration', headElevationDeg: 0 };
    const free: PatientState = { ...exp, respiration: 'free-breathing' };
    assert.deepEqual(navigatorScenePatient(free), exp);
    assert.equal(free.respiration, 'free-breathing', 'the store state is not changed');
    // every other state keys its own scene, unchanged
    for (const respiration of ['expiration', 'inspiration', 'breath-hold'] as const) {
      const p: PatientState = { position: 'supine', respiration, headElevationDeg: 0 };
      assert.equal(navigatorScenePatient(p), p);
    }
    // valid only while free breathing builds the same thorax (and so the same heart placement) as expiration
    const c = loadCaseById('normal-excellent-window');
    const model = (p: PatientState) =>
      createThoraxModel(c.bodyHabitus, c.acousticWindow, p, c.anatomy.ivc.collapsePct);
    for (const position of ['left-lateral', 'supine', 'subcostal-supine'] as const) {
      assert.deepEqual(model({ ...free, position }), model({ ...exp, position }), position);
    }
  });
});
