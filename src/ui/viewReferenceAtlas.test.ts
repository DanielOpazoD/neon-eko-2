import assert from 'node:assert/strict';
import test from 'node:test';
import {
  resolveViewReference,
  VIEW_REFERENCE_GALLERY,
} from './viewReferenceAtlas';

test('VIEW_REFERENCE_GALLERY contains all 6 core clinical reference views with bundled asset URLs', () => {
  assert.equal(VIEW_REFERENCE_GALLERY.length, 6);
  const ids = VIEW_REFERENCE_GALLERY.map((v) => v.id);
  assert.deepEqual(ids, ['plax', 'psax-pm', 'a4c', 'a2c', 'a3c', 'subcostal-ivc']);
  for (const item of VIEW_REFERENCE_GALLERY) {
    assert.ok(item.src.startsWith('/src/assets/images/echo_ref_'), `expected bundled asset for ${item.id}`);
    assert.ok(item.legend.length >= 2);
    assert.ok(item.checklist.length >= 3);
  }
});

test('resolveViewReference prioritizes targetViewId over bestViewId and marks related fallbacks', () => {
  const exact = resolveViewReference('plax', 'a4c');
  assert.ok(exact);
  assert.equal(exact.item.id, 'plax');
  assert.equal(exact.exactMatch, true);

  const fallbackPsax = resolveViewReference('psax-mv', 'plax');
  assert.ok(fallbackPsax);
  assert.equal(fallbackPsax.item.id, 'psax-pm');
  assert.equal(fallbackPsax.exactMatch, false);

  const fromBest = resolveViewReference(null, 'subcostal-ivc');
  assert.ok(fromBest);
  assert.equal(fromBest.item.id, 'subcostal-ivc');
  assert.equal(fromBest.exactMatch, true);

  assert.equal(resolveViewReference('suprasternal-arch', 'subcostal-4c'), null);
});
