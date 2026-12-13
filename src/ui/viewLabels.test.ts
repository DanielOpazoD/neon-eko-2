import assert from 'node:assert/strict';
import test from 'node:test';
import { CORE_VIEWS, EXTRA_VIEWS } from './PresetViews';
import { QUICK_VIEW_OPTIONS } from './ViewQuickMenu';
import { VIEW_REFERENCE_GALLERY } from './viewReferenceAtlas';

test('a PSAX label always names its level: «PSAX» alone never stands for one view in one picker and another in the next', () => {
  const labels = new Map<string, Set<string>>();
  const add = (label: string, id: string) => labels.set(label, (labels.get(label) ?? new Set()).add(id));
  for (const v of [...CORE_VIEWS, ...EXTRA_VIEWS]) add(v.level ? `${v.label} ${v.level}` : v.label, v.id);
  for (const v of QUICK_VIEW_OPTIONS) add(`${v.label} ${v.sub}`, v.id);
  for (const v of VIEW_REFERENCE_GALLERY) add(v.shortLabel, v.id);
  assert.equal(labels.has('PSAX'), false, `bare PSAX: ${[...(labels.get('PSAX') ?? [])].join(', ')}`);
  for (const [label, ids] of labels) assert.equal(ids.size, 1, `${label} names ${[...ids].join(' and ')}`);
  assert.deepEqual(labels.get('PSAX Ao'), new Set(['psax-av']));
  assert.deepEqual(labels.get('PSAX pap.'), new Set(['psax-pm']));
});
