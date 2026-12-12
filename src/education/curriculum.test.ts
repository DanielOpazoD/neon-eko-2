import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { allTasks, nextTask, openedTaskLine } from './curriculum';

describe('the task after the one opened', () => {
  const tasks = allTasks();
  const ids = (...done: string[]) => Object.fromEntries(done.map((id) => [id, 1]));

  it('is the first pending, unlocked task after it, in curriculum order', () => {
    // the PSAX levels wait for PLAX: from PLAX with nothing done, the next open task is A4C
    assert.equal(nextTask(tasks, {}, 'plax-70')?.id, 'a4c-70');
    assert.equal(nextTask(tasks, ids('plax-70'), 'plax-70')?.id, 'psax-mv-60');
    // tasks done in the same pass are skipped
    assert.equal(nextTask(tasks, ids('plax-70', 'opt-plax-thi', 'psax-mv-60'), 'psax-mv-60')?.id, 'psax-pm-60');
  });

  it('wraps round to the start, and is null once every task is done', () => {
    assert.equal(tasks.at(-1)?.id, 'impression-hocm');
    assert.equal(nextTask(tasks, {}, 'impression-hocm')?.id, 'plax-70');
    // a pending task before the current one is found after wrapping
    const allButFirst = ids(...tasks.slice(1).map((t) => t.id));
    assert.equal(nextTask(tasks, allButFirst, 'a4c-70')?.id, 'plax-70');
    assert.equal(nextTask(tasks, ids(...tasks.map((t) => t.id)), 'plax-70'), null);
  });

  it('shows in the guide only once the opened task is done', () => {
    assert.equal(openedTaskLine(null, ids('plax-70')), null);
    assert.equal(openedTaskLine('plax-70', {}), null);
    assert.equal(openedTaskLine('plax-70', ids('plax-70'))?.next?.id, 'psax-mv-60');
    assert.deepEqual(openedTaskLine('plax-70', ids(...tasks.map((t) => t.id))), { next: null });
  });
});
