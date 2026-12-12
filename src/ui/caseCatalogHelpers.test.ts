import test from 'node:test';
import assert from 'node:assert/strict';
import {
  completedCaseScores,
  filterCaseList,
  modeSwitchPrompt,
  nextCatalogCase,
  studyAtRisk,
  studyLossNotice,
  studyLossSummary,
} from './caseCatalogHelpers';
import { emptyProgress } from '@/education/progress';

const SAMPLE_CASES = [
  { id: 'normal-excellent-window', title: 'Corazón normal · ventana óptima', difficulty: 1 },
  { id: 'aortic-stenosis-severe', title: 'Estenosis aórtica severa', difficulty: 3 },
  { id: 'mitral-stenosis-severe', title: 'Estenosis mitral severa', difficulty: 4 },
  { id: 'inferior-rwma', title: 'Infarto inferior (motilidad)', difficulty: 3 },
  { id: 'pericardial-effusion-tamponade', title: 'Derrame pericárdico con taponamiento', difficulty: 4 },
];

test('filterCaseList matches accent-insensitively across titles and clinical keywords', () => {
  const aortic = filterCaseList(SAMPLE_CASES, 'aortica');
  assert.deepEqual(
    aortic.map((c) => c.id),
    ['aortic-stenosis-severe'],
  );

  const stenosis = filterCaseList(SAMPLE_CASES, 'estenosis');
  assert.deepEqual(
    stenosis.map((c) => c.id),
    ['aortic-stenosis-severe', 'mitral-stenosis-severe'],
  );

  const valves = filterCaseList(SAMPLE_CASES, '', 'valves');
  assert.deepEqual(
    valves.map((c) => c.id),
    ['aortic-stenosis-severe', 'mitral-stenosis-severe'],
  );

  const rightPeri = filterCaseList(SAMPLE_CASES, 'taponamiento', 'right-peri');
  assert.deepEqual(
    rightPeri.map((c) => c.id),
    ['pericardial-effusion-tamponade'],
  );
});

test('completedCaseScores picks best score from exam and impression events', () => {
  const progress = {
    ...emptyProgress(),
    events: [
      { t: 1, kind: 'case' as const, caseId: 'normal-excellent-window' },
      { t: 2, kind: 'impression' as const, caseId: 'aortic-stenosis-severe', score: 75 },
      {
        t: 3,
        kind: 'exam' as const,
        caseId: 'aortic-stenosis-severe',
        total: 92,
        acquisition: 90,
        measurements: 95,
        impression: 90,
      },
      { t: 4, kind: 'impression' as const, caseId: 'inferior-rwma', score: 80 },
    ],
  };
  const scores = completedCaseScores(progress);
  assert.equal(scores['normal-excellent-window'], undefined);
  assert.equal(scores['aortic-stenosis-severe'], 92);
  assert.equal(scores['inferior-rwma'], 80);
});

test('studyLossSummary returns null when empty and Spanish summary when populated', () => {
  assert.equal(studyLossSummary({ measurements: 0, captures: 0, wallMotion: 0 }), null);
  assert.equal(
    studyLossSummary({ measurements: 1, captures: 0, wallMotion: 0 }),
    '1 medición',
  );
  assert.equal(
    studyLossSummary({ measurements: 3, captures: 2, wallMotion: 0 }),
    '3 mediciones y 2 imágenes',
  );
  assert.equal(
    studyLossSummary({ measurements: 2, captures: 1, wallMotion: 4 }),
    '2 mediciones, 1 imagen y 4 lecturas de motilidad',
  );
});

test('studyLossNotice agrees the verb with the number of items cleared', () => {
  assert.equal(studyLossNotice({ measurements: 0, captures: 0, wallMotion: 0 }), null);
  assert.equal(
    studyLossNotice({ measurements: 0, captures: 1, wallMotion: 0 }),
    'Se borrará 1 imagen del estudio actual.',
  );
  assert.equal(
    studyLossNotice({ measurements: 6, captures: 2, wallMotion: 0 }),
    'Se borrarán 6 mediciones y 2 imágenes del estudio actual.',
  );
});

test('modeSwitchPrompt asks only before a switch that clears the study or abandons an exam', () => {
  const empty = { measurements: 0, captures: 0, wallMotion: 0, examFinished: false };
  const study = { ...empty, measurements: 6, captures: 2 };
  // an empty study, and Libre ⇄ Guiado, which share the study: no question
  assert.equal(modeSwitchPrompt({ ...empty, mode: 'sandbox' }, 'exam'), null);
  assert.equal(modeSwitchPrompt({ ...study, mode: 'sandbox' }, 'guided'), null);
  assert.equal(modeSwitchPrompt({ ...study, mode: 'guided' }, 'sandbox'), null);
  assert.equal(modeSwitchPrompt({ ...study, mode: 'sandbox' }, 'sandbox'), null);
  // starting an exam clears the study
  assert.deepEqual(modeSwitchPrompt({ ...study, mode: 'sandbox' }, 'exam'), {
    title: '¿Empezar un examen?',
    body: 'Se borrarán 6 mediciones y 2 imágenes del estudio actual.',
  });
  // leaving an unfinished exam records no grade, even with nothing measured yet
  const abandon = { title: '¿Abandonar el examen?', body: 'No se guardará la nota.' };
  assert.deepEqual(modeSwitchPrompt({ ...study, mode: 'exam' }, 'sandbox'), abandon);
  assert.deepEqual(modeSwitchPrompt({ ...empty, mode: 'exam' }, 'guided'), abandon);
  // a finished exam has its grade
  assert.equal(modeSwitchPrompt({ ...study, mode: 'exam', examFinished: true }, 'sandbox'), null);
});

test('studyAtRisk: a reload asks only while a study or an unfinished exam would be lost', () => {
  const empty = { measurements: 0, captures: 0, wallMotion: 0, examFinished: false };
  assert.equal(studyAtRisk({ ...empty, mode: 'sandbox' }), false);
  assert.equal(studyAtRisk({ ...empty, mode: 'guided' }), false);
  assert.equal(studyAtRisk({ ...empty, mode: 'sandbox', measurements: 1 }), true);
  assert.equal(studyAtRisk({ ...empty, mode: 'guided', captures: 1 }), true);
  assert.equal(studyAtRisk({ ...empty, mode: 'sandbox', wallMotion: 1 }), true);
  assert.equal(studyAtRisk({ ...empty, mode: 'exam' }), true, 'an exam under way');
  assert.equal(studyAtRisk({ ...empty, mode: 'exam', measurements: 4, examFinished: true }), false, 'graded');
});

test('nextCatalogCase cycles cleanly through cases', () => {
  assert.equal(
    nextCatalogCase(SAMPLE_CASES, 'normal-excellent-window')?.id,
    'aortic-stenosis-severe',
  );
  assert.equal(
    nextCatalogCase(SAMPLE_CASES, 'pericardial-effusion-tamponade')?.id,
    'normal-excellent-window',
  );
  assert.equal(nextCatalogCase([SAMPLE_CASES[0]!], 'normal-excellent-window'), null);
});
