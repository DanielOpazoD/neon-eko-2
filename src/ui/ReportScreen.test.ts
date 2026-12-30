import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { makeAfTestCase } from '@/cases/testFixtures';
import { expectedFindings } from '@/education/impression';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import type { Measurement } from '@/simulator/measurements/types';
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
    impressionSelection: ['ef-normal', 'lvh', 'filling-pressure-indeterminate'],
  } satisfies Partial<Sim>;

  it('appears only after «Corregir», or in the exam only once it is finished', () => {
    assert.deepEqual(whyIds(render({ ...base, mode: 'guided', impressionChecked: false })), []);
    assert.deepEqual(whyIds(render({ ...base, mode: 'exam', impressionChecked: false, examFinished: false })), []);
    const corrected = render({ ...base, mode: 'guided', impressionChecked: true });
    // the wrong filling pressure, wrong generic LVH (HOCM is asymmetric septal hypertrophy) and the missed findings;
    // not the correct FEVI, not the blank «Sin estenosis aórtica» group
    const ids = whyIds(corrected);
    assert.match(corrected, /class="finding bad" data-finding="filling-pressure-indeterminate"/);
    assert.ok(!ids.includes('filling-pressure-indeterminate')); // reason appears once, under the missed item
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

  it('reveals full missed-finding debrief on a finished blank exam while keeping a running blank exam blind', () => {
    const expected = expectedFindings(truth);
    const activeBlank = render({
      caseId: 'hocm-sam',
      truth,
      mode: 'exam',
      examFinished: false,
      impressionChecked: false,
      impressionSelection: [],
    });
    assert.match(activeBlank, /data-impression-score=""/);
    assert.doesNotMatch(activeBlank, /data-impression-result="1"/);
    assert.doesNotMatch(activeBlank, /class="finding (?:ok|bad|missed)"/);
    assert.deepEqual(whyIds(activeBlank), []);
    assert.doesNotMatch(activeBlank, /hallazgos registrados/);

    const finishedBlank = render({
      caseId: 'hocm-sam',
      truth,
      mode: 'exam',
      examFinished: true,
      impressionChecked: false,
      impressionSelection: [],
    });
    assert.match(finishedBlank, /data-impression-score="0"/);
    assert.match(finishedBlank, /data-impression-result="1"/);
    assert.match(finishedBlank, new RegExp(`Impresión: <b>0/100</b> · correctos 0 · omitidos ${expected.length} · sobrantes 0`));
    const missedIds = [...finishedBlank.matchAll(/class="finding missed" data-finding="([^"]+)"/g)].map((m) => m[1]);
    assert.deepEqual(new Set(missedIds), new Set(expected));
    const ids = whyIds(finishedBlank);
    for (const id of ['ef-normal', 'asymmetric-septal-hypertrophy', 'lvot-obstruction', 'mr-mild', 'la-dilated']) {
      assert.ok(ids.includes(id), `expected data-finding-why for ${id}`);
    }
    assert.ok(!ids.includes('as-none'), '-none group left blank stays silenced by correctionBasis');
  });

  it('does not leak hidden AF rhythm through conclusion supporting values before the exam is finished', () => {
    const afCase = makeAfTestCase();
    const afTruth = computeGroundTruth(afCase);
    const laDilated: Measurement = {
      id: 'la1',
      measurementId: 'la-volume',
      kind: 'volume',
      label: 'Volumen de la AI',
      value: 80,
      units: 'mL',
      modality: '2d',
      sourceViewId: 'a4c',
      viewScore: 90,
      frameId: 1,
      phase: 0.35,
      timeS: 0.35,
      geometry: [],
      imageQualityScore: 90,
      userAssisted: true,
      referenceGuidelineIds: [],
      createdAt: '2026-01-01T00:00:00Z',
      technique: { score: 1, findings: [] },
    };
    const afBase = {
      caseId: 'normal-excellent-window',
      truth: afTruth,
      measurements: [laDilated],
      impressionSelection: ['filling-pressure-elevated'],
    } satisfies Partial<Sim>;

    const activeExam = render({ ...afBase, mode: 'exam', examFinished: false });
    const activeConclusion = activeExam.match(/<section class="cr-section cr-conclusion">[\s\S]*?<\/section>/)?.[0] ?? '';
    assert.match(activeConclusion, /Presión de llenado izquierda elevada \(IVAI \d+ mL\/m²\)/);

    const finishedExam = render({ ...afBase, mode: 'exam', examFinished: true });
    const finishedConclusion = finishedExam.match(/<section class="cr-section cr-conclusion">[\s\S]*?<\/section>/)?.[0] ?? '';
    assert.match(finishedConclusion, /<li>Presión de llenado izquierda elevada<\/li>/);
    assert.doesNotMatch(finishedConclusion, /IVAI/);
  });

  it('withholds a linked Auto peak from the supporting evidence of a blind conclusion', () => {
    const peak: Measurement = {
      id: 'peak', autoVtiId: 'trace', measurementId: 'av-vmax', label: 'Vmáx VAo',
      modality: 'cw', kind: 'velocity', value: 4.5, units: 'm/s', userAssisted: true, userEdited: true,
      frameId: 1, phase: 0.2, timeS: 0.2, geometry: [], sourceViewId: 'a5c', viewScore: 95,
      imageQualityScore: 90, referenceGuidelineIds: [], createdAt: '',
    };
    const report = (examFinished: boolean) => render({ ...base, mode: 'exam', examFinished,
      measurements: [peak], impressionSelection: ['as-severe'] }).split('</article>')[0]!;
    const active = report(false);
    assert.match(active, /<li>Estenosis aórtica severa<\/li>/);
    assert.match(active, /4,50 m\/s/);
    assert.doesNotMatch(active, /av-vmax|av-peak-gradient|A5C|VAo/);
    assert.match(report(true), /Estenosis aórtica severa \(Vmáx 4,50 m\/s\)/);
  });

  it('does not score 100/100 or grade findings when truth is null on a finished exam, while keeping active-exam count', () => {
    const finishedNullBlank = render({
      caseId: 'hocm-sam',
      truth: null,
      mode: 'exam',
      examFinished: true,
      impressionChecked: false,
      impressionSelection: [],
    });
    assert.match(finishedNullBlank, /data-impression-score=""/);
    assert.doesNotMatch(finishedNullBlank, /data-impression-result="1"/);
    assert.doesNotMatch(finishedNullBlank, /100\/100/);
    assert.doesNotMatch(finishedNullBlank, /class="finding (?:ok|bad|missed)"/);

    const finishedNullSelected = render({
      caseId: 'hocm-sam',
      truth: null,
      mode: 'exam',
      examFinished: true,
      impressionChecked: false,
      impressionSelection: ['ef-normal'],
    });
    assert.match(finishedNullSelected, /data-impression-score=""/);
    assert.doesNotMatch(finishedNullSelected, /data-impression-result="1"/);
    assert.doesNotMatch(finishedNullSelected, /class="finding (?:ok|bad|missed)"/);

    const activeNullSelected = render({
      caseId: 'hocm-sam',
      truth: null,
      mode: 'exam',
      examFinished: false,
      impressionChecked: false,
      impressionSelection: ['ef-normal'],
    });
    assert.match(activeNullSelected, /1 hallazgos registrados; se evalúan al finalizar el examen\./);
  });
});
