import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { Structure } from '@/simulator/anatomy/tissue';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { orientationMarker } from '@/simulator/renderer/scanConvert';
import { nearestSampleLut } from '../cutMap';
import { segmentIds } from '../segmentMap';
import { drawAnatomyLabelsLayer, drawSegmentLayer } from './rasterLayers';

interface DrawnText {
  text: string;
  x: number;
  y: number;
}

function makeMockCanvasContext(): {
  ctx: CanvasRenderingContext2D;
  texts: DrawnText[];
  dataset: Record<string, string>;
} {
  const texts: DrawnText[] = [];
  const dataset: Record<string, string> = {};
  const ctx = {
    canvas: { dataset },
    font: '',
    textAlign: 'center',
    textBaseline: 'middle',
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    lineJoin: 'round',
    imageSmoothingEnabled: true,
    save() {},
    restore() {},
    beginPath() {},
    rect() {},
    clip() {},
    roundRect() {},
    fill() {},
    stroke() {},
    drawImage() {},
    moveTo() {},
    lineTo() {},
    closePath() {},
    strokeText() {},
    measureText(text: string) {
      return { width: text.length * 6.5 };
    },
    fillText(text: string, x: number, y: number) {
      texts.push({ text, x, y });
    },
  } as unknown as CanvasRenderingContext2D;
  return { ctx, texts, dataset };
}

function withMockOffscreenDom<T>(fn: () => T): T {
  const g = globalThis as unknown as {
    document?: unknown;
    ImageData?: unknown;
  };
  const prevDoc = g.document;
  const prevImageData = g.ImageData;
  g.ImageData = class MockImageData {
    readonly width: number;
    readonly height: number;
    readonly data: Uint8ClampedArray;
    constructor(w: number, h: number) {
      this.width = w;
      this.height = h;
      this.data = new Uint8ClampedArray(w * h * 4);
    }
  };
  g.document = {
    createElement: () => ({
      width: 0,
      height: 0,
      getContext: () => ({ putImageData() {} }),
    }),
  };
  try {
    return fn();
  } finally {
    if (prevDoc === undefined) delete g.document;
    else g.document = prevDoc;
    if (prevImageData === undefined) delete g.ImageData;
    else g.ImageData = prevImageData;
  }
}

describe('2D live anatomy pills and segment anchoring (rasterLayers)', () => {
  it('excludes Pericardio/Diafragma, ranks Derrame/VD/TSVD via cutMapLabelRank, and keeps clear of orientationMarker', () => {
    const base = useSimStore.getInitialState();
    const cases: { caseId: string; viewId: string; expectAny: string[] }[] = [
      { caseId: 'pericardial-effusion-tamponade', viewId: 'plax', expectAny: ['Derrame', 'VD'] },
      { caseId: 'normal-excellent-window', viewId: 'psax-av', expectAny: ['TSVD'] },
    ];
    for (const { caseId, viewId, expectAny } of cases) {
      const inp = baseInput({
        rendererBackend: 'procedural',
        quality: 'low',
        needStructure: true,
        needSegments: true,
        display: { width: 800, height: 600 },
      });
      const core = new SimulatorCore(loadCaseById(caseId), inp);
      try {
        const preset = core.request({ kind: 'canonicalControl', viewId });
        assert.ok(preset?.kind === 'canonicalControl');
        core.setInput({ ...inp, probe: preset.control });
        let out: SimOutput | null = null;
        for (let i = 0; i < 12; i++) {
          const o = core.step(1 / 30);
          if (o) {
            if (out) core.recycle(out.rgba);
            out = o;
          }
        }
        assert.ok(out && out.structure.length > 0, `${caseId} ${viewId} frame`);
        const { ctx, texts } = makeMockCanvasContext();
        const st = {
          ...base,
          caseId,
          probe: preset.control,
          mode: 'sandbox' as const,
          ui: { ...base.ui, imageSegments: false, imageAnatomyLabels: true },
        };
        drawAnatomyLabelsLayer(ctx, out, st);
        const names = texts.map((t) => t.text);
        assert.ok(!names.includes('Pericardio'), `${caseId} ${viewId} must exclude Pericardio (${names.join(', ')})`);
        assert.ok(!names.includes('Diafragma'), `${caseId} ${viewId} must exclude Diafragma (${names.join(', ')})`);
        for (const wanted of expectAny) {
          assert.ok(names.includes(wanted), `${caseId} ${viewId} expected «${wanted}» in [${names.join(', ')}]`);
        }
        const dot = orientationMarker(out.sector);
        for (const t of texts) {
          const halfW = (t.text.length * 6.5 + 12) / 2;
          const halfH = 9;
          const lx = t.x - out.sector.x;
          const ly = t.y - out.sector.y;
          const hitsDot =
            lx - halfW < dot.x + 7 &&
            lx + halfW > dot.x - 7 &&
            ly - halfH < dot.y + 7 &&
            ly + halfH > dot.y - 7;
          assert.ok(!hitsDot, `${caseId} ${viewId}: label «${t.text}» overlaps orientationMarker`);
        }
        core.recycle(out.rgba);
      } finally {
        core.dispose();
      }
    }
  });

  it('keeps 2D segment numbers anchored on their own myocardium segment during free-breathing and systole', () => {
    const base = useSimStore.getInitialState();
    const inp = baseInput({
      rendererBackend: 'procedural',
      quality: 'low',
      needStructure: true,
      needSegments: true,
      patient: { position: 'left-lateral', respiration: 'free-breathing', headElevationDeg: 0 },
      display: { width: 720, height: 540 },
    });
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), inp);
    try {
      const preset = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
      assert.ok(preset?.kind === 'canonicalControl');
      core.setInput({ ...inp, probe: preset.control });
      const st = {
        ...base,
        caseId: 'normal-excellent-window-seg-anchor-test',
        probe: preset.control,
        mode: 'sandbox' as const,
        ui: { ...base.ui, imageSegments: true, segmentModel: 'LV_16' as const, selectedSegment: null },
      };

      let framesChecked = 0;
      let totalLabels = 0;
      withMockOffscreenDom(() => {
        for (let i = 0; i < 45; i++) {
          const out = core.step(1 / 15);
          if (!out) continue;
          const { ctx, texts } = makeMockCanvasContext();
          drawSegmentLayer(ctx, out, st);
          const w = Math.round(out.sector.width);
          const h = Math.round(out.sector.height);
          const lut = nearestSampleLut(out.polar, { ...out.sector, width: w, height: h });
          const ids = segmentIds(out.segment, 'LV_16');
          for (const t of texts) {
            const segId = Number(t.text);
            const lx = Math.round(t.x - out.sector.x);
            const ly = Math.round(t.y - out.sector.y);
            const sample = lut[ly * w + lx] ?? -1;
            assert.ok(sample >= 0, `frame ${i}: segment ${segId} drawn outside sector at (${lx},${ly})`);
            assert.equal(
              ids[sample],
              segId,
              `frame ${i}: segment ${segId} drifted off its myocardium onto id=${ids[sample]} (struct=${out.structure[sample] ?? Structure.None})`,
            );
            totalLabels++;
          }
          framesChecked++;
          core.recycle(out.rgba);
        }
      });
      assert.ok(framesChecked >= 15 && totalLabels >= 40, `checked ${framesChecked} frames, ${totalLabels} segment labels`);
    } finally {
      core.dispose();
    }
  });
});
