import type { SimOutput } from '@/simulator/core/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import { frameBus } from './frameBus';

type Evidence = NonNullable<Measurement['evidence']>;
const protocols = new Set(['lvot-vti', 'lv-edv-simpson', 'lv-esv-simpson', 'rv-edv', 'rv-esv']);
/** The traced protocols whose review carries the technique line and the «Imagen no disponible» note. */
export const hasEvidenceProtocol = (m: Measurement) => protocols.has(m.measurementId ?? '');
/**
 * Every protocol row keeps the image it was measured on. Before, only the 5 traced protocols did (5 of 42 specs,
 * 10 of the 38 case-required rows); the rest could be reviewed only while their frame stayed in the 96-frame cine,
 * about 1.9-3.2 s of live scanning, so a «DTDVI 3,8 cm · bajo» could not be checked against the caliper afterwards.
 * Free calipers (no protocol id) keep none.
 */
export const keepsEvidence = (m: Measurement) => Boolean(m.measurementId) && Boolean(m.captureSector || m.captureStrip);

/**
 * Rows committed together on one frame («Dimensiones PLAX» commits 7 from up to 3 frames: ED, mid-systole, ES) share one readback and one
 * data URL: a 2D readback costs 4-13 ms of worker time per row (480×420 to 1024×820). An entry lives only while it is
 * pending, so a later row on the same frozen frame, after a gain or map change, reads the image again.
 */
const pending = new Map<string, Promise<string | undefined>>();
export function sharedImage(key: string, read: () => Promise<string | undefined>): Promise<string | undefined> {
  const hit = pending.get(key);
  if (hit) return hit;
  const p = read();
  pending.set(key, p);
  const drop = () => { if (pending.get(key) === p) pending.delete(key); };
  p.then(drop, drop);
  return p;
}

/**
 * The 5 traced protocols keep a PNG, byte-identical to the display (scripts/verifyMeasurementRecovery.mjs checks it).
 * The other rows keep a JPEG q0.85: 61 KB instead of 362 KB for an 868×790 display, about 2 MB for a 30-row study,
 * held in memory only.
 */
const imageFormat = (m: Measurement) => hasEvidenceProtocol(m) ? 'image/png' : 'image/jpeg';
const encode = (canvas: HTMLCanvasElement, type: string) =>
  type === 'image/jpeg' ? canvas.toDataURL(type, 0.85) : canvas.toDataURL(type);

// Metadata changes only after the display canvas has finished painting the corresponding pixels.
export const paintedFrames = new WeakMap<HTMLCanvasElement, SimOutput>();
export function displayedUltrasound() {
  const canvas = typeof document !== 'undefined' && document.querySelector<HTMLCanvasElement>('canvas[aria-label="Imagen ecográfica simulada"]');
  return canvas ? { canvas, frame: paintedFrames.get(canvas) } : undefined;
}

export async function captureMeasurementEvidence(m: Measurement): Promise<Evidence | undefined> {
  const a = m.acquisition;
  if (!a?.caseId || a.sessionEpoch === undefined || typeof document === 'undefined') return;
  const type = imageFormat(m);
  const frameKey = `${a.caseId}:${a.sessionEpoch}:${m.frameId}:${m.timeS}`;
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
    const png = await sharedImage(`strip:${frameKey}:${canvas.width}x${canvas.height}:${type}`,
      async () => encode(canvas, type));
    return png ? {
      png, sector: h.sector, strip, flowAngleDeg: h.gate?.flowAngleDeg,
      trackedDepthCm: h.gate?.trackedDepthCm,
    } : undefined;
  }
  const sector = m.captureSector;
  if (!sector) return;
  const png = await sharedImage(`sector:${frameKey}:${JSON.stringify(sector)}:${type}`, async () => {
    const res = await frameBus.request({ kind: 'measurementSector', frameId: m.frameId, timeS: m.timeS,
      caseId: a.caseId!, sessionEpoch: a.sessionEpoch!, sector });
    if (res?.kind !== 'measurementSector') return;
    const canvas = document.createElement('canvas');
    canvas.width = sector.width;
    canvas.height = sector.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(canvas.width, canvas.height);
    img.data.set(res.rgba);
    ctx.putImageData(img, 0, 0);
    return encode(canvas, type);
  });
  return png ? { png, sector } : undefined;
}
