import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { isDuplicateStudyCapture } from './studyCapture';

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
