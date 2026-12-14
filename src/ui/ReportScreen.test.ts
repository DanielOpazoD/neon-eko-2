import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { ReportScreen } from './ReportScreen';

type Sim = ReturnType<typeof useSimStore.getInitialState>;

/** Renders the report with the store's server snapshot patched, then restores it. */
function render(patch: Partial<Sim>): string {
  const initial = useSimStore.getInitialState();
  const saved: Partial<Sim> = {};
  for (const k of Object.keys(patch) as (keyof Sim)[]) Object.assign(saved, { [k]: initial[k] });
  Object.assign(initial, patch);
  try {
    return renderToStaticMarkup(createElement(ReportScreen));
  } finally {
    Object.assign(initial, saved);
  }
}
const whyIds = (html: string) => [...html.matchAll(/data-finding-why="([^"]+)"/g)].map((m) => m[1]);

describe('the reason under a corrected impression finding', () => {
  const truth = computeGroundTruth(loadCaseById('hocm-sam'));
  const base = {
    caseId: 'hocm-sam',
    truth,
    impressionSelection: ['ef-normal', 'lvh', 'filling-pressure-elevated'],
  } satisfies Partial<Sim>;

  it('appears only after «Corregir», or in the exam only once it is finished', () => {
    assert.deepEqual(whyIds(render({ ...base, mode: 'guided', impressionChecked: false })), []);
    assert.deepEqual(whyIds(render({ ...base, mode: 'exam', impressionChecked: false, examFinished: false })), []);
    const corrected = render({ ...base, mode: 'guided', impressionChecked: true });
    // the wrong filling pressure, wrong generic LVH (HOCM is asymmetric septal hypertrophy) and the missed findings;
    // not the correct FEVI, not the blank «Sin estenosis aórtica» group
    const ids = whyIds(corrected);
    assert.ok(ids.includes('filling-pressure-elevated'));
    assert.ok(ids.includes('lvh'));
    assert.ok(ids.includes('lvot-obstruction'));
    for (const silent of ['ef-normal', 'as-none']) assert.ok(!ids.includes(silent), silent);
    assert.deepEqual(whyIds(render({ ...base, mode: 'exam', examFinished: true })), ids);
    // never in the printed report: only inside the no-print evaluation block
    assert.ok(corrected.indexOf('finding-why') > corrected.indexOf('cr-eval-details no-print'));
  });

  it('keeps impression checkboxes enabled after «Corregir» in practice and locks them only in a finished exam', () => {
    const checkboxes = (html: string) => [...html.matchAll(/<input[^>]*type="checkbox"[^>]*>/g)].map((m) => m[0]);

    for (const mode of ['sandbox', 'guided'] as const) {
      const html = render({ ...base, mode, impressionChecked: true, examFinished: false });
      const inputs = checkboxes(html);
      assert.ok(inputs.length > 0, `${mode}: renders impression checkboxes`);
      assert.ok(
        inputs.every((tag) => !/\bdisabled\b/.test(tag)),
        `${mode}: practice checkboxes stay editable after «Corregir»`,
      );
    }

    const runningExam = checkboxes(render({ ...base, mode: 'exam', impressionChecked: false, examFinished: false }));
    assert.ok(runningExam.length > 0);
    assert.ok(runningExam.every((tag) => !/\bdisabled\b/.test(tag)), 'running exam checkboxes stay editable');

    const finishedExam = checkboxes(render({ ...base, mode: 'exam', impressionChecked: false, examFinished: true }));
    assert.ok(finishedExam.length > 0);
    assert.ok(finishedExam.every((tag) => /\bdisabled\b/.test(tag)), 'finished exam locks every checkbox');
  });
});
