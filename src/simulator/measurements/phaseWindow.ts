import type { PhaseRequirement } from './protocol';

// The cardiac-phase windows a frame-based measurement is graded against (education/technique.ts). They live in the
// measurements layer so the automatic tools pick their frames inside the same windows the grading uses.

/** Cardiac phase landmarks as fractions of the RR interval (from the beat tables). */
export interface PhaseMarks {
  ejectionStart: number;
  ejectionEnd: number;
  /** The smallest cavity (decision 245); aortic closure when omitted. */
  endSystole?: number;
  tricuspidOpen?: number;
  mitralOpen: number;
  eEnd: number;
  aStart: number;
  aEnd: number;
  hasAWave: boolean;
}

export function phaseWindow(
  req: PhaseRequirement,
  m: PhaseMarks,
): { lo: number; hi: number; label: string } | null {
  switch (req) {
    case 'ed':
      return { lo: -0.06, hi: 0.04, label: 'telediástole (inicio del QRS)' };
    case 'es':
      // from aortic closure to the smallest cavity, which a regurgitant mitral valve delays to its opening (decision 245)
      return {
        lo: m.ejectionEnd - 0.05,
        hi: Math.max(m.ejectionEnd, m.endSystole ?? m.ejectionEnd) + 0.05,
        label: 'telesístole (cierre aórtico a cavidad mínima)',
      };
    case 'mid-systole':
      return {
        lo: m.ejectionStart + 0.15 * (m.ejectionEnd - m.ejectionStart),
        hi: m.ejectionStart + 0.7 * (m.ejectionEnd - m.ejectionStart),
        label: 'mesosístole (válvula aórtica abierta)',
      };
    case 'systole':
      return { lo: m.ejectionStart - 0.02, hi: m.ejectionEnd + 0.02, label: 'sístole' };
    case 'early-diastole':
      return { lo: m.mitralOpen - 0.02, hi: m.eEnd + 0.05, label: 'diástole precoz (onda E)' };
    case 'diastole':
      // from aortic closure to the next QRS: the AR jet peaks in the isovolumic relaxation, before the mitral opens
      // (severe AR case: 191–200 mL/s at 0.47–0.55 RR), where its colour neck shows best; the early-diastole window,
      // opening at 0.535, left out 0.07 of the 0.33 RR the flow stays above 60 % of its peak
      return { lo: m.ejectionEnd - 0.02, hi: 1.02, label: 'diástole' };
    case 'late-diastole':
      return m.hasAWave
        ? { lo: m.aStart - 0.02, hi: m.aEnd + 0.03, label: 'diástole tardía (onda A)' }
        : null;
    default:
      return null;
  }
}

export function inWindow(phase: number, lo: number, hi: number): boolean {
  const p = ((phase % 1) + 1) % 1;
  // windows may wrap around 0
  const test = (x: number) => x >= lo && x <= hi;
  return test(p) || test(p - 1) || test(p + 1);
}

/** Whether `phase` falls inside the window of `req`; null when the requirement has no window. */
export function inPhaseWindow(req: PhaseRequirement, phase: number, marks: PhaseMarks): boolean | null {
  const w = phaseWindow(req, marks);
  return w ? inWindow(phase, w.lo, w.hi) : null;
}
