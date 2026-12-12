import assert from 'node:assert/strict';
import { after, describe, it } from 'node:test';
import type { FrameAcquisition } from '@/simulator/core/protocol';
import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import type { Measurement } from '@/simulator/measurements/types';
import { frameBus } from './frameBus';
import { captureMeasurementEvidence, keepsEvidence, sharedImage } from './measurementEvidence';

const sector = { width: 40, height: 30, apexX: 20, apexY: 0, pxPerCm: 5, depthCm: 6, sectorRad: 1.4, invertLR: false } as SectorMapping;

function row(overrides: Partial<Measurement> = {}): Measurement {
  return {
    id: 'm1', kind: 'linear', measurementId: 'lv-edd', label: 'Diámetro telediastólico del VI (DTDVI)', value: 3.81,
    units: 'cm', modality: '2d', sourceViewId: 'plax', viewScore: 90, frameId: 12, phase: 0, timeS: 1.2,
    geometry: [{ x: 1, y: 1 }, { x: 2, y: 2 }], captureSector: sector,
    acquisition: { caseId: 'normal-excellent-window', sessionEpoch: 1 } as FrameAcquisition,
    imageQualityScore: 80, userAssisted: true, referenceGuidelineIds: [], createdAt: '', ...overrides,
  };
}

describe('measurement evidence', () => {
  it('keeps the image of every protocol row, not of a free caliper', () => {
    assert.equal(keepsEvidence(row()), true);
    assert.equal(keepsEvidence(row({ measurementId: 'e-prime-septal', captureSector: undefined,
      captureStrip: { width: 10 } as Measurement['captureStrip'] })), true);
    assert.equal(keepsEvidence(row({ measurementId: null, label: 'Distancia' })), false);
    assert.equal(keepsEvidence(row({ captureSector: undefined })), false);
  });

  it('shares a pending image by key and reads again once it settled', async () => {
    let reads = 0;
    const read = () => { reads++; return Promise.resolve('data:x'); };
    const a = sharedImage('k', read);
    assert.equal(sharedImage('k', read), a);
    await a;
    await Promise.resolve();
    assert.notEqual(sharedImage('k', read), a);
    assert.equal(reads, 2);
  });

  describe('readback', () => {
    const g = globalThis as { document?: unknown };
    const savedRequest = frameBus.request;
    let requests = 0;
    const encodes: string[] = [];
    g.document = {
      querySelector: () => null,
      createElement: () => ({
        width: 0, height: 0,
        getContext: () => ({ createImageData: (w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4) }), putImageData() {} }),
        toDataURL: (type: string, q?: number) => { encodes.push(q ? `${type} ${q}` : type); return `data:${type};base64,AA==`; },
      }),
    };
    frameBus.request = async () => { requests++; return { kind: 'measurementSector', rgba: new Uint8ClampedArray(40 * 30 * 4) }; };
    after(() => { delete g.document; frameBus.request = savedRequest; });

    it('reads a frame once for the rows committed on it, as JPEG for new rows and PNG for the traced protocols', async () => {
      requests = 0; encodes.length = 0;
      const plax = ['ivsd', 'lv-edd', 'lvpwd'].map((id, i) => captureMeasurementEvidence(row({ id: 'r' + i, measurementId: id })));
      const images = await Promise.all(plax);
      assert.equal(requests, 1);
      assert.deepEqual(encodes, ['image/jpeg 0.85']);
      assert.ok(images.every(e => e?.png === images[0]?.png && e?.sector === sector));
      const simpson = await captureMeasurementEvidence(row({ id: 's', measurementId: 'lv-edv-simpson', kind: 'volume' }));
      assert.equal(requests, 2);
      assert.equal(encodes[1], 'image/png');
      assert.match(simpson?.png ?? '', /^data:image\/png/);
    });
  });
});
