import assert from 'node:assert/strict';
import { beforeEach, describe, it } from 'node:test';
import { captureCurrentStudyStill, isDuplicateStudyCapture, STORE_FLASH_MS } from './studyCapture';
import { useHudStore, useSimStore } from './store';
import { MAX_STUDY_CAPTURES } from './store/educationSlice';
import type { SimOutput } from '@/simulator/core/protocol';

describe('isDuplicateStudyCapture', () => {
  const base = {
    frozen: true,
    frameId: 120,
    modality: '2d' as const,
    dataUrl: 'data:image/jpeg;base64,AAA111',
  };

  it('detects repeated clicks on the exact same frozen frame', () => {
    assert.equal(isDuplicateStudyCapture([base], { ...base }), true);
  });

  it('allows saving the same frozen frame again after annotations change the rendered pixels', () => {
    assert.equal(
      isDuplicateStudyCapture([base], { ...base, dataUrl: 'data:image/jpeg;base64,BBB222' }),
      false,
    );
  });

  it('allows saving a different frame or modality even with similar payloads', () => {
    assert.equal(isDuplicateStudyCapture([base], { ...base, frameId: 121 }), false);
    assert.equal(isDuplicateStudyCapture([base], { ...base, modality: 'color' }), false);
  });

  it('never suppresses live (unfrozen) captures', () => {
    const live = { ...base, frozen: false };
    assert.equal(isDuplicateStudyCapture([live], { ...live }), false);
  });
});

describe('captureCurrentStudyStill', () => {
  const sim = () => useSimStore.getState();
  const flash = () => useHudStore.getState().storeFlash?.result ?? null;
  beforeEach(() => {
    sim().setMode('sandbox');
    sim().loadCase('normal-excellent-window');
    useHudStore.getState().setStoreFlash(null);
    useHudStore.getState().setHud(null);
  });

  it('shows what a store did on the store button, for the button and the K key alike', () => {
    assert.equal(captureCurrentStudyStill(() => 'data:image/jpeg;base64,A'), 'saved');
    assert.equal(flash(), 'saved');
    assert.equal(sim().captures.length, 1);
    // the same frozen frame twice
    sim().toggleFreeze();
    useHudStore.getState().setHud({ frameId: 7, frozen: true } as unknown as SimOutput);
    assert.equal(captureCurrentStudyStill(() => 'data:image/jpeg;base64,B'), 'saved');
    assert.equal(captureCurrentStudyStill(() => 'data:image/jpeg;base64,B'), 'duplicate');
    assert.equal(flash(), 'duplicate');
    assert.equal(sim().captures.length, 2);
  });

  it('stays silent when nothing could be stored', () => {
    assert.equal(captureCurrentStudyStill(() => null), 'blocked');
    assert.equal(flash(), null);
    assert.equal(sim().captures.length, 0);
  });

  it('the flash goes out by itself', async () => {
    captureCurrentStudyStill(() => 'data:image/jpeg;base64,C');
    assert.equal(flash(), 'saved');
    await new Promise((r) => setTimeout(r, STORE_FLASH_MS + 50));
    assert.equal(flash(), null);
  });
});

describe('a full study', () => {
  const sim = () => useSimStore.getState();
  it('keeps its first images and says «full» instead of dropping the oldest', () => {
    sim().setMode('sandbox');
    sim().loadCase('normal-excellent-window');
    useHudStore.getState().setHud(null);
    for (let i = 0; i < MAX_STUDY_CAPTURES; i++)
      assert.equal(captureCurrentStudyStill(() => `data:image/jpeg;base64,${i}`), 'saved');
    const first = sim().captures[0]!.id;
    let grabbed = false;
    assert.equal(captureCurrentStudyStill(() => ((grabbed = true), 'data:image/jpeg;base64,X')), 'full');
    assert.equal(grabbed, false, 'no frame is grabbed for a store that cannot be kept');
    assert.equal(useHudStore.getState().storeFlash?.result, 'full');
    assert.equal(sim().captures.length, MAX_STUDY_CAPTURES);
    assert.equal(sim().captures[0]!.id, first);
    // addCapture itself never evicts
    sim().addCapture({ ...sim().captures[0]!, id: 'extra' });
    assert.equal(sim().captures.length, MAX_STUDY_CAPTURES);
    assert.equal(sim().captures[0]!.id, first);
    // deleting one frees a place
    sim().removeCapture(first);
    assert.equal(captureCurrentStudyStill(() => 'data:image/jpeg;base64,Y'), 'saved');
    assert.equal(sim().captures.length, MAX_STUDY_CAPTURES);
    useHudStore.getState().setStoreFlash(null);
  });
});
