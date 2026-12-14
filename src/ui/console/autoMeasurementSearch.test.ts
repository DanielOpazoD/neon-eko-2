import assert from 'node:assert/strict';
import test from 'node:test';
import { matchingAutoMeasurements } from './autoMeasurementSearch';

test('automeasure search resolves clinical names, abbreviations and prime variants', () => {
  assert.deepEqual(matchingAutoMeasurements('fraccion eyeccion dos camaras'), ['lv-a2c']);
  assert.deepEqual(matchingAutoMeasurements('regurgitacion tricuspidea PSAP'), ['tr-vmax']);
  assert.deepEqual(matchingAutoMeasurements("s' VD"), ['rv-s-prime']);
  assert.deepEqual(matchingAutoMeasurements('LAVI'), ['la-a4c', 'la-a2c']);
  assert.deepEqual(matchingAutoMeasurements('PHT'), ['ar-pht', 'mitral-mean-gradient']);
  assert.deepEqual(matchingAutoMeasurements('insuficiencia aortica'), ['ar-pht']);
  assert.deepEqual(matchingAutoMeasurements('PHT IAo'), ['ar-pht']);
  assert.deepEqual(matchingAutoMeasurements('sin coincidencias'), []);
});
