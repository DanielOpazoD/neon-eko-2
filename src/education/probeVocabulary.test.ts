import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { VIEW_TARGETS } from '@/simulator/windows/viewDefinitions';
import { allTasks } from './curriculum';

/**
 * One word per probe motion (ASE 2019, Key Points #1): tilt changes the plane and is «abanica», like the «Tilt (abanico)»
 * slider and the live hint «Abanica el haz…»; rock stays in the plane and is «rockea», like the live hint «Rockea…». The
 * controls called rock «angula» while the hints used «angula» for a tilt, so a learner who rocked never reached the view:
 * from PSAX-PM, ±24° of rock reaches PSAX-MV 17/100 and of tilt 72/100; from A4C, A5C 37 against 85.
 */
const MOTION_VERB = /\bangul(a|ar|ando)\b/i;

describe('probe motion vocabulary', () => {
  it('asks for a tilt as «abanica» in the view hints and the curriculum, never «angula»', () => {
    const hints = VIEW_TARGETS.flatMap((v) => v.hints.map((h) => `${v.id}: ${h}`));
    assert.deepEqual(hints.filter((h) => MOTION_VERB.test(h)), []);
    const tasks = allTasks().flatMap((t) => [`${t.id}: ${t.title}`, `${t.id}: ${t.why}`]);
    assert.deepEqual(tasks.filter((s) => MOTION_VERB.test(s)), []);
    assert.ok(hints.some((h) => h.startsWith('a5c:') && /abanica ligeramente anterior/.test(h)));
  });

  it('names rock «rockea» on the controls that move it', () => {
    const src = (file: string) => readFileSync(path.resolve(import.meta.dirname, '../ui', file), 'utf8');
    for (const file of ['console/AcquireTab.tsx', 'TorsoView.tsx', 'Tutorial.tsx']) {
      assert.doesNotMatch(src(file), MOTION_VERB, file);
      assert.match(src(file), /[Rr]ockea/, file);
    }
  });
});
