import { readFile } from 'node:fs/promises';
import { mock, test } from 'node:test';
import assert from 'node:assert/strict';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { computeHeartPose } from './heartPose';
import { loadRoderoVolume } from './roderoAsset';
import { volumeHeart } from './volumeHeart';
import { FAT, type LabelVolumeHeader } from './volume/volumeFields';
import {
  ctLeftAtrialShoulderApplied,
  ctLeftAtrialShoulderKey,
  fitCtLeftAtrialShoulder,
  hasCtLeftAtrialShoulder,
} from './volume/leftAtrialShoulder';

/**
 * The built-in cases whose fitted end-diastolic Rodero field (left lateral decubitus at end expiration: REST_PATIENT,
 * also the app's default patient) receives the curated LA shoulder, with the table entry each one receives.
 *
 * The other seven receive none: hfref-severe-mr, inferior-rwma, aortic-stenosis-severe, hocm-sam,
 * pulmonary-hypertension-rv, pericardial-effusion-tamponade and mitral-stenosis-severe. Their entries were generated for
 * the EKO-OPENAI fit. Two cycle changes here leave the end-diastolic annulus of the analytic heart, to which the CT is
 * registered, up to 0.2 mm further towards the apex: the A-wave solve in cycleModel.ts (hfref, PH, MS) and the
 * early-recoil cap in annularMotion.ts (inferior, AS, HOCM, PH, MS). The tamponade misses for another reason: its E and
 * A waves fuse at 108 bpm, so its early recoil runs past atrial onset (the cap is lifted) and the atrial course of that
 * fused beat, solved for a′ = A·e′/E in annularMotion.ts, sets where its annulus ends diastole (1.4 mm short of the
 * end-diastolic volume). Each rework of that course moves the pose: the last one by 0.2 mm, the key with it. What the
 * fit takes from that pose (registration scale, atrial volume targets, baked papillary muscles) moves with it, so
 * thousands of voxels and the fingerprint change. Their LA keeps the uncurated anterolateral wall (in hfref the lateral
 * wall lies about 12 mm further in), the tamponade's until the table is regenerated on its present pose.
 *
 * To regenerate the table, export the fitted fields with an empty table (scripts/preferencias/exportar_ai.mjs, as
 * capturar_esquina.py does). Rerun the surface rounds on them in order, each with the shape chosen in its round:
 * superficies_ai.py, techo_posterior.py, union_septal.py, luz_auricular.py (NumPy and SciPy; the rounds are documented
 * in EKO-OPENAI docs/validacion/preferencias-visuales). Pack the result with empaquetar_hombro_ct.py, then list every
 * case below. A case that gains or loses its edits must fail here until this list says so.
 */
const CURATED: Record<string, string> = {
  'normal-excellent-window': '2318040-32505-5da38a2e',
  'mvp-primary-mr': '2318040-51792-001f573b',
  'aortic-regurgitation-severe': '2318040-30425-012d66f4',
};

const RODERO_GRID: LabelVolumeHeader = {
  dims: [141, 120, 137],
  origin: [0, 0, 0],
  voxelMm: 1,
  landmarks: { mitral: [0, 0, 0], tricuspid: [0, 0, 0], aortic: [0, 0, 0], pulmonary: [0, 0, 0], apex: [0, 0, 0] },
};

test('an uncurated Rodero-sized field keeps its labels, is reported as such and stays quiet outside development', () => {
  const field = new Uint8Array(141 * 120 * 137).fill(3);
  const key = ctLeftAtrialShoulderKey(RODERO_GRID, field);
  assert.match(key ?? '', /^2318040-0-[0-9a-f]{8}$/);
  assert.equal(hasCtLeftAtrialShoulder(key!), false);
  assert.equal(hasCtLeftAtrialShoulder(CURATED['normal-excellent-window']!), true);
  assert.equal(ctLeftAtrialShoulderKey({ ...RODERO_GRID, voxelMm: 0.5 }, field), null);
  assert.equal(ctLeftAtrialShoulderApplied(RODERO_GRID, field), null);
  // The miss warning needs Vite's development env: tests and node scripts must not print it.
  const warn = mock.method(console, 'warn', () => {});
  try {
    assert.equal(fitCtLeftAtrialShoulder(RODERO_GRID, field), field);
    assert.equal(warn.mock.callCount(), 0);
  } finally {
    warn.mock.restore();
  }
  assert.ok(field.every(label => label === 3));
});

test('the curated LA shoulder reaches exactly the listed Rodero cases', async () => {
  const source = await loadRoderoVolume(async path =>
    Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer);
  const curated: Record<string, string> = {};
  const uncurated: string[] = [];
  for (const { id } of CASE_INPUTS) {
    const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const { labels } = volumeHeart(source, heart, computeHeartPose(heart, cycleStateAt(tables, 0))).gpu();
    const applied = ctLeftAtrialShoulderApplied(source.header, labels);
    if (applied) {
      curated[id] = applied;
      continue;
    }
    // Unedited, the built labels are the field the lookup saw once the groove fat laid after it reads as exterior again.
    const key = ctLeftAtrialShoulderKey(source.header, labels.map(label => (label === FAT ? 0 : label)))!;
    assert.equal(hasCtLeftAtrialShoulder(key), false, `${id}: the table holds ${key} but the volume lacks its edits`);
    uncurated.push(`${id} ${key}`);
  }
  assert.deepEqual(curated, CURATED, `fitted fields without curated edits: ${uncurated.join(', ')}`);
});
