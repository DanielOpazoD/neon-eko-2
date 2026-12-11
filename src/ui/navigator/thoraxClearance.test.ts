import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { listCases, loadCaseById } from '@/cases';
import { buildCaseModels } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { heartToTorso } from '@/simulator/anatomy/heartFrame';
import { buildHeartMeshes } from '@/simulator/anatomy/heartMesh';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { ribCenterY, ribIndexAt, type ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  SKIN_BOTTOM_Y_CM,
  computeAnteriorRibClearanceCm,
  skinCrossSection,
  skinTaperAt,
  visualRibCenterline,
  visualRibInnerZ,
  visualSkinZ,
} from './thoraxClearance';

describe('3D navigator rib-cage vs heart zero-collision clearance', () => {
  it('keeps the beating 3D heart strictly behind the anterior ribs across all cases in left-lateral decubitus', () => {
    const patient = {
      position: 'left-lateral' as const,
      respiration: 'expiration' as const,
      headElevationDeg: 0,
    };

    for (const meta of listCases()) {
      const caseDef = loadCaseById(meta.id);
      const { heart, thorax, tables } = buildCaseModels(caseDef, patient);
      const edPose = computeHeartPose(heart, cycleStateAt(tables, 0));
      const sysPose = computeHeartPose(heart, cycleStateAt(tables, 0.28));
      const clearanceCm = computeAnteriorRibClearanceCm(heart, thorax, [edPose, sysPose]);

      assert.ok(
        clearanceCm >= 0 && clearanceCm <= 2.4,
        `${meta.id}: unexpected clearance ${clearanceCm}`,
      );

      for (const pose of [edPose, sysPose]) {
        const groups = buildHeartMeshes(heart, pose, {
          stepCm: 0.4,
          thorax,
          includeAorta: false,
          includeCoronaries: true,
        });
        for (const g of groups) {
          if (g.id === 'lv-cavity' || g.id === 'rv-cavity' || g.id === 'valves') continue;
          for (let i = 0; i < g.positions.length; i += 3) {
            const p = heartToTorso(heart.frame, {
              x: g.positions[i]!,
              y: g.positions[i + 1]!,
              z: g.positions[i + 2]!,
            });
            const innerZ = visualRibInnerZ(thorax, p.x, p.y, clearanceCm);
            const outerSkinZ = visualSkinZ(thorax, p.x, p.y, clearanceCm);
            assert.ok(
              p.z < innerZ - 0.15,
              `${meta.id} (${g.id}) collides with anterior rib at (${p.x.toFixed(1)}, ${p.y.toFixed(1)}): heartZ=${p.z.toFixed(2)} vs ribInnerZ=${innerZ.toFixed(2)}`,
            );
            assert.ok(
              innerZ < outerSkinZ,
              `${meta.id}: rib inner face must remain beneath outer skin`,
            );
          }
        }
      }
    }
  });
});

describe('3D navigator ribs drawn where the image has them', () => {
  const patient = {
    position: 'left-lateral' as const,
    respiration: 'expiration' as const,
    headElevationDeg: 0,
  };
  const cases = listCases().map((meta) => {
    const { heart, thorax } = buildCaseModels(loadCaseById(meta.id), patient);
    return { id: meta.id, heart, thorax };
  });

  /** Height of drawn rib `k` at `x` along its cartilage or bony shaft; null where the rib is not drawn. */
  const drawnRibY = (t: ThoraxModel, k: number, x: number): number | null => {
    const line = visualRibCenterline(t, k, x < 0 ? -1 : 1);
    for (const pts of [line.cartilage, line.bone]) {
      for (let i = 1; i < pts.length; i++) {
        const a = pts[i - 1]!,
          b = pts[i]!;
        if (a.x !== b.x && (a.x - x) * (b.x - x) <= 0) return a.y + ((b.y - a.y) * (x - a.x)) / (b.x - a.x);
      }
    }
    return null;
  };
  /** The drawn intercostal space at a skin point: the lowest drawn rib still above it. */
  const drawnSpace = (t: ThoraxModel, u: number, v: number): number => {
    let space = 0;
    for (let k = 1; k <= 10; k++) {
      const y = drawnRibY(t, k, u);
      if (y !== null && y >= v) space = k;
    }
    return space;
  };

  it('draws ribs 2–7 within 0.1 cm of the acoustic ribs from 2.5 to 14 cm off the midline', () => {
    for (const { id, thorax: t } of cases) {
      for (let k = 2; k <= 7; k++) {
        for (const side of [-1, 1]) {
          for (let ax = 2.5; ax <= 14; ax += 0.5) {
            const y = drawnRibY(t, k, side * ax);
            assert.ok(y !== null, `${id}: rib ${k} not drawn at x=${side * ax}`);
            const dy = Math.abs(y - ribCenterY(t, k, ax));
            assert.ok(dy <= 0.1, `${id}: rib ${k} at x=${side * ax} drawn ${dy.toFixed(2)} cm off`);
          }
        }
      }
    }
  });

  it('puts the canonical apical and parasternal probes in the drawn space the image uses (apical: 5th)', () => {
    for (const { id, heart, thorax: t } of cases) {
      for (const view of ['a4c', 'plax']) {
        const c = canonicalControl(getViewTarget(view), heart, t);
        const acoustic = Math.floor(ribIndexAt(t, c.u, c.v));
        assert.equal(drawnSpace(t, c.u, c.v), acoustic, `${id} ${view} at (${c.u.toFixed(1)}, ${c.v.toFixed(1)})`);
        if (view === 'a4c' && id === 'normal-excellent-window') assert.equal(acoustic, 5);
      }
    }
  });

  it('keeps the ribs in order and inside the drawn skin, with ribs 8–10 joined to the 7th cartilage', () => {
    for (const { id, thorax: t } of cases) {
      for (let x = 1; x <= 15; x += 0.25) {
        let above = Infinity;
        for (let k = 1; k <= 10; k++) {
          const y = drawnRibY(t, k, x);
          if (y === null) continue;
          assert.ok(y < above, `${id}: rib ${k} crosses the rib above it at x=${x}`);
          above = y;
        }
      }
      const cart7 = visualRibCenterline(t, 7, 1).cartilage;
      for (let k = 1; k <= 10; k++) {
        for (const side of [-1, 1] as const) {
          const line = visualRibCenterline(t, k, side);
          assert.ok(line.bone.length >= 3 && line.cartilage.length >= 3, `${id}: rib ${k} incomplete`);
          for (const p of [...line.bone, ...line.cartilage]) {
            const skinX = skinCrossSection(t, 1.45, p.y).x * skinTaperAt(p.y);
            assert.ok(Math.abs(p.x) < skinX && p.y > SKIN_BOTTOM_Y_CM, `${id}: rib ${k} leaves the skin`);
          }
          if (k >= 8 && side === 1) {
            const join = line.cartilage[0]!;
            const nearest = Math.min(...cart7.map((q) => Math.hypot(q.x - join.x, q.y - join.y)));
            assert.ok(nearest < 0.5, `${id}: rib ${k} cartilage does not reach the 7th`);
            const end = line.cartilage.at(-1)!;
            assert.ok(Math.hypot(end.x - line.bone[0]!.x, end.y - line.bone[0]!.y) < 1e-9);
          }
        }
      }
    }
  });
});
