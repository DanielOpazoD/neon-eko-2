import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useSimStore } from '@/app/store';
import { windowFromSkin } from '@/simulator/windows/skinWindow';
import { AcquireTab } from './AcquireTab';
import { postureChoiceOf, postureFor } from './patientPosture';

/** Server rendering reads the store's initial state (zustand's server snapshot): stage a state there for one render. */
function staged<T extends object>(store: { getInitialState: () => T }, patch: Partial<T>, run: () => void): void {
  const initial = store.getInitialState();
  const saved: Partial<T> = {};
  for (const k of Object.keys(patch) as (keyof T)[]) saved[k] = initial[k];
  Object.assign(initial, patch);
  try {
    run();
  } finally {
    Object.assign(initial, saved);
  }
}

describe('patient position in one tap (DLI | Supino)', () => {
  it('DLI is left lateral decubitus wherever the probe is', () => {
    for (const w of ['apical', 'parasternal', 'subcostal', 'suprasternal', 'none'] as const)
      assert.equal(postureFor('DLI', w), 'left-lateral');
  });

  it('Supino bends the knees only with the probe on the subcostal window', () => {
    assert.equal(postureFor('Supino', windowFromSkin(0, -9)), 'subcostal-supine');
    assert.equal(postureFor('Supino', windowFromSkin(8, -3)), 'supine'); // apical
    assert.equal(postureFor('Supino', windowFromSkin(2.5, 0.5)), 'supine'); // parasternal
    assert.equal(postureFor('Supino', 'none'), 'supine');
  });

  it('both supine positions show «Supino» pressed', () => {
    assert.equal(postureChoiceOf('left-lateral'), 'DLI');
    assert.equal(postureChoiceOf('supine'), 'Supino');
    assert.equal(postureChoiceOf('subcostal-supine'), 'Supino');
    for (const p of ['left-lateral', 'supine', 'subcostal-supine'] as const)
      assert.equal(postureChoiceOf(postureFor(postureChoiceOf(p), 'subcostal')), postureChoiceOf(p));
  });

  it('AcquireTab hides permanent respiration/position controls and shows IVC sniff only on subcostal VCI', () => {
    const patient = useSimStore.getInitialState().patient;
    const probe = useSimStore.getInitialState().probe;
    staged(useSimStore, { targetViewId: 'plax', probe: { ...probe, u: 2.5, v: 0.5 }, patient: { ...patient, position: 'left-lateral', respiration: 'expiration' } }, () => {
      const html = renderToStaticMarkup(createElement(AcquireTab));
      assert.doesNotMatch(html, /aria-label="Posición del paciente"/);
      assert.doesNotMatch(html, /aria-label="Respiración"/);
      assert.doesNotMatch(html, /Inhalar \(VCI\)/);
    });
    staged(useSimStore, { targetViewId: 'subcostal-ivc', probe: { ...probe, u: 0, v: -9 }, patient: { ...patient, position: 'subcostal-supine', respiration: 'expiration' } }, () => {
      const html = renderToStaticMarkup(createElement(AcquireTab));
      assert.match(html, /Inhalar \(VCI\)/);
      assert.doesNotMatch(html, /aria-label="Posición del paciente"/);
    });
  });
});
