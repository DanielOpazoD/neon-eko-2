import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { computeHeartPose } from './heartModel';
import { sceneClassifier } from './sceneClassifier';
import { Structure, Tissue, makeSample } from './tissue';
import {
  mediastinumDistance,
  posteriorMediastinumDistance,
  superiorMediastinumDistance,
} from './thoraxModel';
import { VIEW_TARGETS, canonicalBeam } from '@/simulator/windows/viewTargets';

const REGIONS = [
  Structure.PosteriorMediastinum,
  Structure.SuperiorMediastinum,
  Structure.PericardialFat,
] as const;

/** Structure counts over a view's canonical sector (90°, 18 cm), as the tracer classifies it. */
function sectorCounts(caseId: string, viewId: string): Map<Structure, number> {
  const def = loadCaseById(caseId);
  const { heart, thorax, tables } = buildCaseModels(def, REST_PATIENT);
  const pose = computeHeartPose(heart, cycleStateAt(tables, 0.3));
  const classify = sceneClassifier({ heart, heartPose: pose, thorax });
  const view = VIEW_TARGETS.find((v) => v.id === viewId)!;
  const b = canonicalBeam(view, heart, thorax);
  const q = makeSample();
  const counts = new Map<Structure, number>();
  for (let i = 0; i < 80; i++)
    for (let j = 1; j <= 100; j++) {
      const th = ((-45 + (90 * i) / 79) * Math.PI) / 180;
      const r = (18 * j) / 100;
      const f = Math.cos(th),
        l = Math.sin(th);
      const px = b.origin.x + r * (b.forward.x * f + b.lateral.x * l);
      const py = b.origin.y + r * (b.forward.y * f + b.lateral.y * l);
      const pz = b.origin.z + r * (b.forward.z * f + b.lateral.z * l);
      if (!classify(px, py, pz, q)) continue;
      if ((REGIONS as readonly Structure[]).includes(q.structure)) {
        // named by region, the tissue is the same soft tissue it was: the image does not change
        assert.equal(q.tissue, Tissue.Fat);
        const zc = pz - thorax.columnShiftCm;
        const inside = mediastinumDistance(px, py, zc) <= 0;
        assert.equal(q.structure === Structure.PericardialFat, !inside, `region of (${px}, ${py}, ${pz})`);
      }
      counts.set(q.structure, (counts.get(q.structure) ?? 0) + 1);
    }
  return counts;
}

describe('the thorax tissue no organ fills is named by region', () => {
  it('the mediastinum is its posterior and superior parts, exactly', () => {
    for (let k = 0; k < 4000; k++) {
      const x = -6 + 12 * ((k * 0.618034) % 1);
      const y = -4 + 14 * ((k * 0.414214) % 1);
      const z = -20 + 18 * ((k * 0.732051) % 1);
      assert.equal(
        mediastinumDistance(x, y, z),
        Math.min(posteriorMediastinumDistance(x, y, z), superiorMediastinumDistance(x, y, z)),
      );
    }
  });

  it('keeps the periaortic sleeve continuous through the root-to-arch transition and the lateral pleural recess open', () => {
    // Torso coordinates at the posterior edge of the ascending aorta in the suprasternal long axis.
    // The central beam crosses this sleeve before it reaches the descending aorta.
    for (let i = 0; i <= 24; i++) {
      const y = 3 + i / 12;
      assert.ok(superiorMediastinumDistance(1.22, y, -8.3) < 0, `periaortic sleeve at y=${y}`);
      assert.ok(mediastinumDistance(3.4, y, -8.3) > 0, `lateral recess at y=${y}`);
    }
  });

  it('the short axis at the valve shows pericardial fat, the suprasternal arch shows the superior mediastinum, and PLAX keeps only the tight retro-atrial descending-aorta contact', () => {
    const psax = sectorCounts('normal-excellent-window', 'psax-av');
    assert.ok(
      (psax.get(Structure.PericardialFat) ?? 0) > 20,
      `PericardialFat: ${psax.get(Structure.PericardialFat) ?? 0} samples`,
    );
    const ssn = sectorCounts('normal-excellent-window', 'suprasternal-arch');
    assert.ok(
      (ssn.get(Structure.SuperiorMediastinum) ?? 0) > 200,
      `SuperiorMediastinum: ${ssn.get(Structure.SuperiorMediastinum) ?? 0} samples`,
    );
    const plax = sectorCounts('normal-excellent-window', 'plax');
    assert.ok(
      (plax.get(Structure.DescendingAorta) ?? 0) > 40,
      `PLAX DescendingAorta: ${plax.get(Structure.DescendingAorta) ?? 0} samples`,
    );
    assert.equal(plax.get(Structure.SuperiorMediastinum) ?? 0, 0, 'PLAX must not show superior mediastinum stripes behind Ao');
  });

  it('occludes retro-atrial posterior mediastinum corridors behind LA in A4C and A2C with lung air', () => {
    for (const viewId of ['a4c', 'a2c'] as const) {
      const c = sectorCounts('normal-excellent-window', viewId);
      assert.equal(c.get(Structure.PosteriorMediastinum) ?? 0, 0, `${viewId} must not show posterior mediastinum bands`);
      assert.equal(c.get(Structure.Esophagus) ?? 0, 0, `${viewId} must not show esophagus bands`);
      assert.equal(c.get(Structure.Spine) ?? 0, 0, `${viewId} must not show spine bands`);
    }
  });
});
