import type { PatientState } from '@/simulator/anatomy/thoraxModel';
import type { WindowId } from '@/simulator/windows/viewDefinitions';

/** The two positions the console offers in one tap: left lateral decubitus or supine. */
export type PostureChoice = 'DLI' | 'Supino';

/**
 * The patient position a tap on «DLI | Supino» sets: left lateral for DLI; for Supino, supine with the knees bent
 * when the probe is on the subcostal window (the relaxed abdomen the subcostal presets use), plain supine elsewhere.
 */
export function postureFor(
  choice: PostureChoice,
  skinWindow: WindowId | 'none',
): PatientState['position'] {
  if (choice === 'DLI') return 'left-lateral';
  return skinWindow === 'subcostal' ? 'subcostal-supine' : 'supine';
}

/** The choice shown pressed for a patient position: both supine positions read «Supino». */
export function postureChoiceOf(position: PatientState['position']): PostureChoice {
  return position === 'left-lateral' ? 'DLI' : 'Supino';
}
