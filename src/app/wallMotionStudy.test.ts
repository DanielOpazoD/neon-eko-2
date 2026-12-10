import assert from 'node:assert/strict';
import test from 'node:test';
import { wallMotionStudy, type WallMotionReading } from '@/education/wallMotionStudy';
import { useSimStore } from './store';

test('la hoja regional reemplaza una vista, conserva discordancias y respeta la sesión y el cierre', () => {
  const get = useSimStore.getState;
  get().setMode('sandbox');
  get().loadCase('normal-excellent-window');
  const { caseId, sessionEpoch } = get();
  const r: WallMotionReading = {
    segmentId: 10, viewId: 'a2c', score: 3,
    beat: { caseId, sessionEpoch, beatIndex: 2,
      ed: { frameId: 24, timeS: 2.01, phase: 0.01 }, es: { frameId: 31, timeS: 2.35, phase: 0.35 } },
  };
  const summary = () => wallMotionStudy(get().wallMotionReadings);
  assert.equal(summary().index.value, null);
  get().saveWallMotionReading(r);
  get().saveWallMotionReading({ ...r, score: 2 });
  assert.equal(get().wallMotionReadings.length, 1);
  get().saveWallMotionReading({ ...r, viewId: 'psax-pm' });
  assert.equal(summary().rows[0]?.result, 'Discordante');
  assert.equal(summary().index.assessed, 0);
  get().saveWallMotionReading({ ...r, viewId: 'psax-pm', score: null });
  assert.equal(summary().index.value, 2);
  get().removeWallMotionReading('a2c', 10);
  assert.equal(summary().rows[0]?.result, 'No evaluable');
  get().setMode('exam', caseId);
  get().saveWallMotionReading(r);
  assert.equal(summary().rows.length, 0);
  const exam = { ...r, beat: { ...r.beat, sessionEpoch: get().sessionEpoch } };
  get().saveWallMotionReading(exam);
  get().finishExam();
  get().removeWallMotionReading('a2c', 10);
  get().saveWallMotionReading({ ...exam, score: 4 });
  assert.equal(summary().index.value, 3);
  get().setMode('sandbox');
  get().loadCase('inferior-rwma');
  assert.equal(summary().rows.length, 0);
});
