import assert from 'node:assert/strict';
import { beforeEach, describe, it } from 'node:test';
import { Structure } from '@/simulator/anatomy/tissue';
import { imageStructureHoverOn, outlinedStructure, useSimStore, useStructureHover } from './store';

const hover = () => useStructureHover.getState();

describe('the structure under the pointer, from the cut map or the image', () => {
  beforeEach(() => useStructureHover.setState({ id: null, source: null, bone: 0 }));

  it('leaving one view clears only its own hover', () => {
    hover().setHover(Structure.LaCavity, 'image');
    hover().setHover(null, 'cut'); // a late mouseleave of the map
    assert.equal(hover().id, Structure.LaCavity);
    assert.equal(hover().source, 'image');
    hover().setHover(null, 'image');
    assert.equal(hover().id, null);
    assert.equal(hover().source, null);

    hover().setHover(Structure.RvCavity, 'cut');
    hover().setHover(null, 'image');
    assert.equal(hover().id, Structure.RvCavity);
    hover().setHover(null, 'cut');
    assert.equal(hover().id, null);
  });

  it('does not notify when nothing changes', () => {
    let calls = 0;
    const unsub = useStructureHover.subscribe(() => calls++);
    hover().setHover(null, 'image');
    hover().setHover(Structure.LvCavity, 'image');
    hover().setHover(Structure.LvCavity, 'image');
    unsub();
    assert.equal(calls, 1);
  });

  it('carries the bone whose shadow the pointed sample lies in, and notifies when only that changes', () => {
    let calls = 0;
    const unsub = useStructureHover.subscribe(() => calls++);
    hover().setHover(Structure.RvCavity, 'image');
    assert.equal(hover().bone, 0);
    hover().setHover(Structure.RvCavity, 'image', Structure.Rib);
    assert.equal(hover().bone, Structure.Rib);
    hover().setHover(Structure.RvCavity, 'image', Structure.Rib);
    hover().setHover(null, 'image', Structure.Rib);
    unsub();
    assert.equal(calls, 3);
    assert.equal(hover().bone, 0, 'cleared with the hover');
  });

  it('the image outlines only what is pointed at on the map: the echo stays clean', () => {
    assert.equal(outlinedStructure({ id: Structure.LaCavity, source: 'cut' }), Structure.LaCavity);
    assert.equal(outlinedStructure({ id: Structure.LaCavity, source: 'image' }), null);
    assert.equal(outlinedStructure({ id: null, source: null }), null);
  });
});

describe('when pointing at the image names the structure on the map', () => {
  const base = useSimStore.getState();
  const st = (over: { ui?: Partial<typeof base.ui> } & Partial<Omit<typeof base, 'ui'>> = {}) => ({
    ...base,
    mode: 'sandbox' as const,
    activeTool: 'none' as const,
    teachingPointerOn: false,
    ...over,
    ui: { ...base.ui, showTorso: true, minimal: false, railMini: false, navSplit: true, navSegments: false, ...over.ui },
  });

  it('with the map shown and painting structures, nothing dragged and no tool armed', () => {
    assert.equal(imageStructureHoverOn(st(), false), true);
  });

  it('not while dragging, measuring or drawing a teaching arrow', () => {
    assert.equal(imageStructureHoverOn(st(), true), false);
    assert.equal(imageStructureHoverOn(st({ activeTool: 'caliper' }), false), false);
    assert.equal(imageStructureHoverOn(st({ teachingPointerOn: true }), false), false);
  });

  it('not with the segment layer on, nor with the map hidden or in exam mode', () => {
    assert.equal(imageStructureHoverOn(st({ ui: { navSegments: true } }), false), false);
    assert.equal(imageStructureHoverOn(st({ ui: { navSplit: false } }), false), false);
    assert.equal(imageStructureHoverOn(st({ ui: { railMini: true } }), false), false);
    assert.equal(imageStructureHoverOn(st({ ui: { minimal: true } }), false), false);
    assert.equal(imageStructureHoverOn(st({ ui: { showTorso: false } }), false), false);
    assert.equal(imageStructureHoverOn(st({ mode: 'exam' }), false), false);
  });
});
