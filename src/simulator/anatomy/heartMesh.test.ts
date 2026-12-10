import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { buildCaseModels } from './caseModels';
import { computeHeartPose } from './heartModel';
import { heartToTorso } from './heartFrame';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { buildHeartMeshes } from './heartMesh';

describe('3D navigator heart meshes, AO, physiological groups & coronaries', () => {
  const caseDef = loadCaseById('normal');
  const patient = {
    position: 'left-lateral' as const,
    respiration: 'expiration' as const,
    headElevationDeg: 0,
  };
  const { heart, thorax, tables } = buildCaseModels(caseDef, patient);
  const pose = computeHeartPose(heart, cycleStateAt(tables, 0));

  it('extracts separated physiological chambers, vessels, AO, groove masks, and epicardial coronaries', () => {
    const groups = buildHeartMeshes(heart, pose, { stepCm: 0.35, thorax });
    const byId = new Map(groups.map((g) => [g.id, g]));

    for (const id of [
      'lv-myocardium',
      'left-atrium',
      'la-cavity',
      'right-atrium',
      'ra-cavity',
      'aortic-root',
      'pulmonary-artery',
      'venae-cavae',
      'thoracic-aorta',
      'coronary-arteries',
      'coronary-veins',
    ]) {
      const g = byId.get(id);
      assert.ok(g, `expected group ${id}`);
      assert.ok(g.indices.length > 0, `expected non-empty indices for ${id}`);
      assert.ok(g.ao && g.ao.length * 3 === g.positions.length, `expected per-vertex AO for ${id}`);
      for (let i = 0; i < g.ao.length; i++) {
        assert.ok(g.ao[i]! >= 0.5 && g.ao[i]! <= 1.1, `AO out of range for ${id}: ${g.ao[i]}`);
      }
    }

    assert.notEqual(byId.get('left-atrium')!.color, byId.get('la-cavity')!.color);
    assert.ok(groups.indexOf(byId.get('la-cavity')!) > groups.indexOf(byId.get('left-atrium')!));
    // Unified biventricular myocardium: no detached separate rv-myocardium overhang shell
    assert.equal(byId.has('rv-myocardium'), false);

    // Distinct physiological color coding: arterial aorta vs venous cavae & PA, LA vs RA
    assert.notEqual(byId.get('aortic-root')!.color, byId.get('pulmonary-artery')!.color);
    assert.notEqual(byId.get('aortic-root')!.color, byId.get('venae-cavae')!.color);
    assert.notEqual(byId.get('left-atrium')!.color, byId.get('right-atrium')!.color);

    // Unified ventricles still tag LV walls with AHA 17 segments and leave RV vertices as 0
    const lv = byId.get('lv-myocardium')!;
    assert.ok(lv.segments && lv.segments.length * 3 === lv.positions.length);
    assert.ok(lv.segments.some((c) => c > 0), 'expected LV AHA segments > 0');
    assert.ok(lv.segments.some((c) => c === 0), 'expected RV vertices tagged as segment 0');

    // Inferior trim keeps IVC and descending aorta cleanly tucked to the cardiac silhouette
    for (const vesselId of ['venae-cavae', 'thoracic-aorta']) {
      const g = byId.get(vesselId)!;
      let minTorsoY = Infinity;
      for (let i = 0; i < g.positions.length; i += 3) {
        const p = heartToTorso(heart.frame, {
          x: g.positions[i]!,
          y: g.positions[i + 1]!,
          z: g.positions[i + 2]!,
        });
        if (p.y < minTorsoY) minTorsoY = p.y;
      }
      assert.ok(
        minTorsoY >= heart.frame.origin.y - 6.2,
        `${vesselId} should not dangle below cardiac silhouette (minTorsoY=${minTorsoY.toFixed(2)})`,
      );
    }
  });

  it('distributes 3D systolic contraction across base, mid, and apex with inward apical shortening', () => {
    const edPose = computeHeartPose(heart, cycleStateAt(tables, 0));
    const sysPose = computeHeartPose(heart, cycleStateAt(tables, 0.5));
    const edLv = buildHeartMeshes(heart, edPose, {
      stepCm: 0.35,
      thorax,
      includeAorta: false,
      includeCoronaries: false,
    }).find((g) => g.id === 'lv-myocardium')!;
    const sysLv = buildHeartMeshes(heart, sysPose, {
      stepCm: 0.35,
      thorax,
      includeAorta: false,
      includeCoronaries: false,
    }).find((g) => g.id === 'lv-myocardium')!;

    const stats = (pos: Float32Array) => {
      let maxZ = -Infinity,
        minY = Infinity,
        maxY = -Infinity,
        apexR = 0,
        apexN = 0;
      for (let i = 0; i < pos.length; i += 3) {
        const x = pos[i]!,
          y = pos[i + 1]!,
          z = pos[i + 2]!;
        if (z > maxZ) maxZ = z;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (z > 7.2) {
          apexR += Math.hypot(x, y);
          apexN++;
        }
      }
      return { maxZ, ySpan: maxY - minY, apexR: apexR / Math.max(1, apexN) };
    };
    const ed = stats(edLv.positions);
    const sys = stats(sysLv.positions);
    // Apex must contract visibly inward both longitudinally (no outward bulge) and radially
    assert.ok(
      ed.maxZ - sys.maxZ >= 0.25,
      `expected systolic apical longitudinal inward motion >= 0.25 cm (ed=${ed.maxZ.toFixed(2)}, sys=${sys.maxZ.toFixed(2)})`,
    );
    assert.ok(
      ed.apexR - sys.apexR >= 0.15,
      `expected systolic apical radial contraction >= 0.15 cm (ed=${ed.apexR.toFixed(2)}, sys=${sys.apexR.toFixed(2)})`,
    );
    assert.ok(
      ed.ySpan - sys.ySpan >= 0.5,
      `expected anterior-inferior systolic shortening >= 0.5 cm (ed=${ed.ySpan.toFixed(2)}, sys=${sys.ySpan.toFixed(2)})`,
    );
  });

  it('prevents exaggerated focal RV free-wall collapse across normal, HFrEF, and RV dysfunction cases', () => {
    for (const [id, maxAllowedRvDrop] of [
      ['normal', 1.2],
      ['hfref-severe-mr', 0.75],
      ['pulmonary-hypertension-rv', 0.9],
    ] as const) {
      const m = buildCaseModels(loadCaseById(id), patient);
      const edLv = buildHeartMeshes(m.heart, computeHeartPose(m.heart, cycleStateAt(m.tables, 0)), {
        stepCm: 0.35,
        thorax: m.thorax,
        includeAorta: false,
        includeCoronaries: false,
      }).find((g) => g.id === 'lv-myocardium')!;
      const esLv = buildHeartMeshes(
        m.heart,
        computeHeartPose(m.heart, cycleStateAt(m.tables, 0.5)),
        {
          stepCm: 0.35,
          thorax: m.thorax,
          includeAorta: false,
          includeCoronaries: false,
        },
      ).find((g) => g.id === 'lv-myocardium')!;

      const sectorMaxR = (pos: Float32Array, zTarget: number, degTarget: number) => {
        let maxR = 0;
        for (let i = 0; i < pos.length; i += 3) {
          const x = pos[i]!,
            y = pos[i + 1]!,
            z = pos[i + 2]!;
          if (Math.abs(z - zTarget) > 0.45) continue;
          let d = (Math.atan2(y, x) * 180) / Math.PI;
          if (d < 0) d += 360;
          const diff = Math.abs(((d - degTarget + 540) % 360) - 180);
          if (diff <= 10) {
            const r = Math.hypot(x, y);
            if (r > maxR) maxR = r;
          }
        }
        return maxR;
      };

      for (const zT of [2.5, 4.0, 5.5]) {
        for (const deg of [120, 150, 180]) {
          const drop = sectorMaxR(edLv.positions, zT, deg) - sectorMaxR(esLv.positions, zT, deg);
          assert.ok(
            drop <= maxAllowedRvDrop,
            `${id} RV at z=${zT} ${deg}° dropped ${drop.toFixed(2)} cm (max allowed ${maxAllowedRvDrop} cm)`,
          );
        }
      }
    }
  });

  it('supports omitting thoracic-aorta on secondary phases for fast 16-phase extraction', () => {
    const secondary = buildHeartMeshes(heart, pose, {
      stepCm: 0.35,
      thorax,
      includeAorta: false,
    });
    assert.equal(
      secondary.some((g) => g.id === 'thoracic-aorta'),
      false,
    );
    assert.equal(
      secondary.some((g) => g.id === 'coronary-arteries'),
      true,
    );
  });
});
