// Compare native Rodero plane landmarks with the analytically classified heart in the same anatomical frame.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { CASE_INPUTS, loadCaseById } from '../src/cases';
import { atlasMarks } from '../src/simulator/anatomy/atlasFrame';
import { buildCaseModels, REST_PATIENT } from '../src/simulator/anatomy/caseModels';
import { computeHeartPose } from '../src/simulator/anatomy/heartPose';
import { loadRoderoVolume, RODERO_RUNS_PATH } from '../src/simulator/anatomy/roderoAsset';
import { dot, meshFrame, sub, type V3 } from '../src/simulator/anatomy/volume/volumeFields';
import { takeValvePlane } from '../src/simulator/anatomy/volume/volumeWarps';
import { cycleStateAt } from '../src/simulator/cardiac-cycle/cycleModel';

const fetchNative = async (path: string) => Uint8Array.from(await readFile('public/' + path)).buffer;
const volume = await loadRoderoVolume(fetchNative);
const frame = meshFrame(volume.header);
const structures = [
  ['aorticValve', 'aortic', 9], ['tricuspidValve', 'tricuspid', 8], ['pulmonaryValve', 'pulmonary', 10],
] as const;
const centres = Object.fromEntries(structures.map(([id, landmark]) => {
  const delta = sub(volume.header.landmarks[landmark], frame.o);
  return [id, [frame.ex, frame.ey, frame.ez].map(axis => dot(delta, axis) / frame.far) as V3];
}));
const discs = Object.fromEntries<number>(([['mitral',7], ['tricuspid',8], ['aortic',9]] as const).map(([name, id]) => {
  // The production PCA/radial P98 estimator projects the labelled plane. k converts native millimetres to centimetres.
  const plane = takeValvePlane(volume.header, volume.labels.slice(), frame,
    { origin: [0,0,0], ex: [1,0,0], ey: [0,1,0], ez: [0,0,1] }, .1,
    { x: 0, y: 0, z: 1 }, id, 0);
  assert(plane);
  return [name, 2 * plane.radius] as const;
}));
const cases = CASE_INPUTS.map(item => {
  const c = loadCaseById(item.id);
  const { heart, tables } = buildCaseModels(c, REST_PATIENT);
  const marks = atlasMarks(heart, computeHeartPose(heart, cycleStateAt(tables, 0)));
  const valveCentres = Object.fromEntries(structures.map(([id]) => [id, {
    positionOverLV: marks.positions[id],
    distanceToRoderoOverLV: Math.hypot(...sub(marks.positions[id]!, centres[id]!)),
  }]));
  const diameters = { mitral: c.anatomy.mitral.annulusDiameterCm, tricuspid: c.anatomy.tricuspid.annulusDiameterCm,
    aortic: c.anatomy.aorta.annulusCm };
  return { caseId: c.id, lvLengthCm: marks.lvLength, valveCentres, configuredDiameterCm: diameters,
    configuredDiameterOverLV: Object.fromEntries(Object.entries(diameters).map(([name, size]) => [name, size / marks.lvLength])) };
});
const report = { reference: 'Rodero et al. 2021, healthy adult mean, local native 1 mm labelled CT volume',
  publication: 'https://doi.org/10.1371/journal.pcbi.1008851', sourceData: 'https://doi.org/10.5281/zenodo.4593739',
  license: 'CC BY 4.0', runsSha256: createHash('sha256').update(new Uint8Array(await fetchNative(RODERO_RUNS_PATH))).digest('hex'),
  units: 'Valve centre displacements divided by mitral-centre to LV-apex length. Native geometric diameters in centimetres.',
  method: 'Native centroids/landmarks registered by the mitral centre, LV apex and tricuspid valve. Analytic classifier sampled on 2 mm grid at phase 0. Native planar diameter = 2 x radial percentile 98 after planar projection. Analytic diameter = case parameter.',
  limitations: 'One mean end-diastolic atlas. Plane discs approximate annular extent. Leaflet surfaces, chordae and their systolic motion are not directly measured in these native voxel labels.',
  referenceLvLengthCm: frame.far / 10, referenceCentresOverLV: centres, nativeDiscDiameterCm: discs,
  nativeDiscDiameterOverLV: Object.fromEntries(Object.entries(discs).map(([name, size]) => [name, size / (frame.far/10)])), cases };
await writeFile(process.argv[2] ?? 'docs/paso-3/rodero.json', JSON.stringify(report, null, 2) + '\n');
