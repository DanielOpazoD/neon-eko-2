import type { SimOutput } from '@/simulator/core/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { frameBus } from './frameBus';

type Evidence = NonNullable<Measurement['evidence']>;
const protocols = new Set(['lvot-vti', 'lv-edv-simpson', 'lv-esv-simpson', 'rv-edv', 'rv-esv']);
export const hasEvidenceProtocol = (m: Measurement) => protocols.has(m.measurementId ?? '');

// Metadata changes only after the display canvas has finished painting the corresponding pixels.
export const paintedFrames = new WeakMap<HTMLCanvasElement, SimOutput>();
export function displayedUltrasound() {
  const canvas = typeof document !== 'undefined' && document.querySelector<HTMLCanvasElement>('canvas[aria-label="Imagen ecográfica simulada"]');
  return canvas ? { canvas, frame: paintedFrames.get(canvas) } : undefined;
}

export async function captureMeasurementEvidence(m: Measurement): Promise<Evidence | undefined> {
  const a = m.acquisition;
  if (!a?.caseId || a.sessionEpoch === undefined || typeof document === 'undefined') return;
  if (m.captureStrip) {
    const displayed = displayedUltrasound();
    const canvas = displayed?.canvas;
    const h = displayed?.frame;
    const strip = m.captureStrip;
    if (!canvas || !h?.frozen || h.frameId !== m.frameId || h.timeS !== m.timeS ||
        h.acquisition?.caseId !== a.caseId || h.acquisition.sessionEpoch !== a.sessionEpoch ||
        strip.acquisitionId === undefined || h.strip.acquisitionId !== strip.acquisitionId ||
        strip.headTimeS !== h.strip.headTimeS || strip.headColumn !== h.strip.headColumn ||
        h.strip.width !== strip.width || h.strip.height !== strip.height ||
        h.strip.topValue !== strip.topValue || h.strip.bottomValue !== strip.bottomValue ||
        h.strip.secondsPerColumn !== strip.secondsPerColumn) return;
    return { png: canvas.toDataURL('image/png'), sector: h.sector, strip, flowAngleDeg: h.gate?.flowAngleDeg };
  }
  const sector = m.captureSector;
  if (!sector) return;
  const res = await frameBus.request({ kind: 'measurementSector', frameId: m.frameId, timeS: m.timeS,
    caseId: a.caseId, sessionEpoch: a.sessionEpoch, sector });
  if (res?.kind !== 'measurementSector') return;
  const canvas = document.createElement('canvas');
  canvas.width = sector.width;
  canvas.height = sector.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const img = ctx.createImageData(canvas.width, canvas.height);
  img.data.set(res.rgba);
  ctx.putImageData(img, 0, 0);
  return { png: canvas.toDataURL('image/png'), sector };
}
