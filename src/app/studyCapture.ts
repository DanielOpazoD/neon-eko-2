import { modalityLabel } from '@/simulator/renderer/modality';
import { viewLabel } from '@/simulator/windows/viewLabels';
import { captureStudyStillDataUrl } from './exportImage';
import { examClosed } from './modePolicy';
import { useHudStore, useSimStore, type StudyCapture } from './store';

export type StudyCaptureResult = 'saved' | 'duplicate' | 'blocked';

/**
 * Format the clinical caption for a stored study still.
 * Strictly suppresses `viewId` when `revealed === false` (active Exam mode) so stored thumbnails
 * never reveal the recognized view before the exam is finished.
 */
export function formatCaptureCaption(cap: Pick<StudyCapture, 'modality' | 'viewId'>, revealed: boolean): string {
  const mod = modalityLabel(cap.modality);
  if (revealed && cap.viewId) return `${viewLabel(cap.viewId)} · ${mod}`;
  return mod;
}

/**
 * Pure check: returns `true` when an identical frozen frame still (same modality, frameId, and
 * composited pixel payload) is already stored in the active session gallery.
 * If the user annotates the same frozen frame (caliper or teaching arrow), `dataUrl` changes so
 * the updated capture is still saved.
 */
export function isDuplicateStudyCapture(
  existing: readonly Pick<StudyCapture, 'frozen' | 'frameId' | 'modality' | 'dataUrl'>[],
  candidate: Pick<StudyCapture, 'frozen' | 'frameId' | 'modality' | 'dataUrl'>,
): boolean {
  if (!candidate.frozen || candidate.frameId <= 0) return false;
  return existing.some(
    (c) =>
      c.frozen &&
      c.frameId === candidate.frameId &&
      c.modality === candidate.modality &&
      c.dataUrl === candidate.dataUrl,
  );
}

/**
 * Store the currently displayed composited ultrasound frame (image + overlays + watermark) into the
 * active session's capture gallery. Returns `'saved'`, `'duplicate'` (identical frozen still already
 * stored), or `'blocked'` (exam closed / canvas unavailable).
 */
export function captureCurrentStudyStill(): StudyCaptureResult {
  const st = useSimStore.getState();
  if (examClosed(st)) return 'blocked';
  const dataUrl = captureStudyStillDataUrl(640);
  if (!dataUrl) return 'blocked';
  const hud = useHudStore.getState().hud;
  const modality = hud?.frozen && hud.acquisition ? hud.acquisition.modality : st.modality;
  const frameId = hud?.frameId ?? 0;
  const candidate = {
    dataUrl,
    modality,
    frameId,
    frozen: st.frozen,
  };
  if (isDuplicateStudyCapture(st.captures, candidate)) {
    return 'duplicate';
  }
  st.addCapture({
    id: `cap-${Date.now().toString(36)}-${Math.floor(Math.random() * 1e4)}`,
    dataUrl,
    modality,
    viewId: hud?.view?.bestViewId ?? null,
    viewScore: hud?.view?.score ?? null,
    phase: hud?.phase ?? 0,
    frameId,
    frozen: st.frozen,
    createdAt: new Date().toISOString(),
  });
  return 'saved';
}
