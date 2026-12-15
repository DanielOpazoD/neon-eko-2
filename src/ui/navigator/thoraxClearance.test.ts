import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { listCases, loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose, type HeartModel, type HeartPose } from '@/simulator/anatomy/heartModel';
import { heartToTorso } from '@/simulator/anatomy/heartFrame';
import { buildHeartMeshes } from '@/simulator/anatomy/heartMesh';
import { loadRoderoVolume } from '@/simulator/anatomy/roderoAsset';
import { volumeHeart } from '@/simulator/anatomy/volumeHeart';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import {
  createThoraxModel,
  ribCenterY,
  ribIndexAt,
  skinZ,
  type PatientState,
  type ThoraxModel,
} from '@/simulator/anatomy/thoraxModel';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  SKIN_BOTTOM_Y_CM,
  computeAnteriorRibClearanceCm,
  intercostalLabel,
  navigatorRibClearanceCm,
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

describe('3D navigator chest wall stays put when posture or breathing change', () => {
  const STATES: [string, PatientState][] = [
    ['DLI espiración', REST_PATIENT],
    ['DLI inspiración', { ...REST_PATIENT, respiration: 'inspiration' }],
    ['supino', { position: 'supine', respiration: 'expiration', headElevationDeg: 0 }],
    ['subcostal', { position: 'subcostal-supine', respiration: 'expiration', headElevationDeg: 0 }],
  ];

  /** Smallest epicardium-to-skin gap at end-diastole (LV and RV myocardium): acoustic, and drawn with lift `lift`. */
  const epicardiumToSkin = (heart: HeartModel, thorax: ThoraxModel, ed: HeartPose, lift: number) => {
    let acoustic = Infinity;
    let drawn = Infinity;
    const groups = buildHeartMeshes(heart, ed, { stepCm: 0.48, thorax, includeAorta: false, includeCoronaries: false });
    for (const g of groups) {
      if (g.id !== 'lv-myocardium' && g.id !== 'rv-myocardium') continue;
      for (let i = 0; i < g.positions.length; i += 3) {
        const q = heartToTorso(heart.frame, { x: g.positions[i]!, y: g.positions[i + 1]!, z: g.positions[i + 2]! });
        acoustic = Math.min(acoustic, skinZ(thorax, q.x, q.y) - q.z);
        drawn = Math.min(drawn, visualSkinZ(thorax, q.x, q.y, lift) - q.z);
      }
    }
    return { acoustic, drawn };
  };

  it('lifts the chest wall by one amount in every state, so DLI brings the drawn heart as close as the image does', () => {
    for (const id of ['normal-excellent-window', 'hfref-severe-mr', 'aortic-regurgitation-severe']) {
      const caseDef = loadCaseById(id);
      const restOffset = createThoraxModel(
        caseDef.bodyHabitus,
        caseDef.acousticWindow,
        REST_PATIENT,
        caseDef.anatomy.ivc.collapsePct,
        caseDef.anatomy.pericardium.effusionCm,
      ).heartOffset;
      const lifts: number[] = [];
      const gaps: { acoustic: number; drawn: number }[] = [];
      for (const [name, patient] of STATES) {
        const { heart, thorax, tables } = buildCaseModels(caseDef, patient);
        const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
        const sys = computeHeartPose(heart, cycleStateAt(tables, 0.28));
        const lift = navigatorRibClearanceCm(heart, thorax, [ed, sys], restOffset);
        lifts.push(lift);
        if (name === 'DLI espiración' || name === 'supino') gaps.push(epicardiumToSkin(heart, thorax, ed, lift));
      }
      assert.ok(lifts[0]! > 0, `${id}: a lifted chest wall`);
      for (let i = 1; i < STATES.length; i++) {
        assert.equal(lifts[i], lifts[0], `${id}: lift in ${STATES[i]![0]} ${lifts[i]} vs ${lifts[0]} in DLI`);
      }
      const [dli, supine] = gaps as [{ acoustic: number; drawn: number }, { acoustic: number; drawn: number }];
      const acoustic = supine.acoustic - dli.acoustic;
      const drawn = supine.drawn - dli.drawn;
      assert.ok(acoustic > 1.2, `${id}: the image moves the heart ${acoustic.toFixed(2)} cm`);
      assert.ok(
        Math.abs(drawn - acoustic) < 0.1,
        `${id}: DLI → supine moves the drawn heart ${drawn.toFixed(2)} cm from the skin, the image ${acoustic.toFixed(2)} cm`,
      );
    }
  });

  it('keeps the Rodero 3D chest-wall clearance identical across postures with zero rib collision', async () => {
    const fetchAsset = async (path: string) =>
      Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer;
    const vol = await loadRoderoVolume(fetchAsset);
    const caseDef = loadCaseById('normal-excellent-window');
    const restOffset = createThoraxModel(
      caseDef.bodyHabitus,
      caseDef.acousticWindow,
      REST_PATIENT,
      caseDef.anatomy.ivc.collapsePct,
      caseDef.anatomy.pericardium.effusionCm,
    ).heartOffset;
    const lifts: number[] = [];
    for (const [name, patient] of STATES) {
      const { heart: caseHeart, thorax, tables } = buildCaseModels(caseDef, patient);
      const caseEd = computeHeartPose(caseHeart, cycleStateAt(tables, 0));
      const ct = volumeHeart(vol, caseHeart, caseEd);
      const heart = ct.referenceHeart;
      const ed = ct.endDiastole;
      const sys = computeHeartPose(heart, cycleStateAt(tables, 0.28));
      const classifierFor = (pose: HeartPose) =>
        ct.classifier({ apparatus: pose, motion: { pose, endDiastole: ed } });
      const lift = navigatorRibClearanceCm(heart, thorax, [ed, sys], restOffset, classifierFor);
      lifts.push(lift);
      // Verify no Rodero epicardial vertex clips the lifted anterior ribs in any posture
      const groups = buildHeartMeshes(heart, ed, {
        stepCm: 0.48,
        heartClassifier: classifierFor(ed),
        thorax,
        includeAorta: false,
        includeCoronaries: false,
      });
      for (const g of groups) {
        if (g.id === 'lv-cavity' || g.id === 'rv-cavity' || g.id === 'la-cavity' || g.id === 'ra-cavity' || g.id === 'valves') continue;
        for (let i = 0; i < g.positions.length; i += 3) {
          const p = heartToTorso(heart.frame, {
            x: g.positions[i]!,
            y: g.positions[i + 1]!,
            z: g.positions[i + 2]!,
          });
          const innerZ = visualRibInnerZ(thorax, p.x, p.y, lift);
          assert.ok(
            p.z < innerZ - 0.15,
            `Rodero ${name} (${g.id}) clipped anterior rib: heartZ=${p.z.toFixed(2)} vs ribInnerZ=${innerZ.toFixed(2)}`,
          );
        }
      }
    }
    assert.ok(lifts[0]! > 0, `expected positive Rodero lift at rest, got ${lifts[0]}`);
    for (let i = 1; i < STATES.length; i++) {
      assert.equal(lifts[i], lifts[0], `Rodero ${STATES[i]![0]} lift ${lifts[i]} vs DLI ${lifts[0]}`);
    }
  });

  it('matches skinCrossSection z to skinZ below y = -8 in subcostal-supine (relaxed abdomenSlope)', () => {
    for (const meta of listCases()) {
      const caseDef = loadCaseById(meta.id);
      for (const patient of [
        { position: 'subcostal-supine' as const, respiration: 'expiration' as const, headElevationDeg: 0 },
        REST_PATIENT,
      ]) {
        const thorax = createThoraxModel(caseDef.bodyHabitus, caseDef.acousticWindow, patient);
        for (const y of [-9, -11, -14]) {
          for (const theta of [-1.0, -0.5, 0, 0.5, 1.0]) {
            const p = skinCrossSection(thorax, theta, y);
            const expectedZ = skinZ(thorax, p.x, y);
            assert.ok(
              Math.abs(p.z - expectedZ) < 1e-6,
              `${meta.id} ${patient.position} y=${y} theta=${theta}: crossSection.z=${p.z} vs skinZ=${expectedZ}`,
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

  it('names the intercostal space under the probe as the guidance does: «5.º EIC» apical, none subcostal', () => {
    for (const { id, heart, thorax: t } of cases) {
      const at = (view: string) => {
        const c = canonicalControl(getViewTarget(view), heart, t);
        return intercostalLabel(t, c.u, c.v);
      };
      for (const view of ['a4c', 'a2c', 'rv-focused']) assert.equal(at(view), '5.º EIC', `${id} ${view}`);
      for (const view of ['subcostal-4c', 'subcostal-ivc', 'suprasternal-arch']) {
        assert.equal(at(view), null, `${id} ${view}`);
      }
      if (id === 'normal-excellent-window') assert.equal(at('plax'), '3.º EIC');
      // the PLAX slid onto the sternum, where the image is all shadow, is not named as a space
      const plax = canonicalControl(getViewTarget('plax'), heart, t);
      assert.equal(intercostalLabel(t, 0.5, plax.v), 'esternón', `${id} plax on the sternum`);
      // the papillary and mitral short axes stay in the PLAX space, even where the long axis climbs for a dilated root; the
      // great-vessel level climbs one space so that its cut stands perpendicular to the root
      assert.equal(at('psax-pm'), '3.º EIC', `${id} psax-pm`);
      assert.equal(at('psax-mv'), '3.º EIC', `${id} psax-mv`);
      assert.equal(at('psax-av'), '2.º EIC', `${id} psax-av`);
      // the tag turns over where the probe crosses a drawn rib (ribs 1–7 are drawn at ribCenterY)
      for (const u of [-2, 3, 9]) {
        assert.equal(intercostalLabel(t, u, ribCenterY(t, 1, u) + 1e-3), null, `${id}: above the 1st rib`);
        for (let k = 1; k <= 6; k++) {
          const y = ribCenterY(t, k + 1, u);
          assert.equal(intercostalLabel(t, u, y + 1e-3), `${k}.º EIC`, `${id}: above rib ${k + 1} at u=${u}`);
          assert.equal(intercostalLabel(t, u, y - 1e-3), k < 6 ? `${k + 1}.º EIC` : null, `${id}: below rib ${k + 1}`);
        }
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
