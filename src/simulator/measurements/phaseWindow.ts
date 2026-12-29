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
      // Only the closed interval after the A wave may precede QRS. Legacy marks can
      // put A-end much earlier, so never extend this allowance past the last 1% of RR.
      return {
        lo: m.hasAWave && Number.isFinite(m.aEnd) ? Math.max(-0.01, Math.min(0, m.aEnd - 1)) : 0,
        // Admit the first 20 Hz sample at 70 bpm, always before aortic opening.
        hi: Math.min(0.08, Math.max(0.05, m.ejectionStart - 0.02), m.ejectionStart - Number.EPSILON),
        label: 'telediástole (cierre mitral e inicio del QRS)',
      };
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
    case 'mid-diastole': {
      const filling = Math.min(m.eEnd, 1) - m.mitralOpen;
      return {
        lo: m.mitralOpen + 0.15 * filling,
        hi: m.mitralOpen + 0.6 * filling,
        label: 'diástole con apertura máxima de las puntas mitrales',
      };
    }
    case 'early-diastole': {
      // In severe MS the extrapolated E-wave tail can exceed one RR. Never
      // let this window wrap into the next systole or include the A-wave peak.
      const aStart = m.hasAWave && m.aStart > m.mitralOpen ? m.aStart : 1;
      return {
        lo: m.mitralOpen - 0.02,
        hi: Math.min(m.eEnd + 0.05, aStart, 1 - Number.EPSILON),
        label: 'diástole precoz (onda E)',
      };
    }
    case 'diastole':
      // from aortic closure to the next QRS: the AR jet peaks in the isovolumic relaxation, before the mitral opens
      // (severe AR case: 191–200 mL/s at 0.47–0.55 RR), where its colour neck shows best; the early-diastole window,
      // opening at 0.535, left out 0.07 of the 0.33 RR the flow stays above 60 % of its peak
      return { lo: m.ejectionEnd - 0.02, hi: 1.02, label: 'diástole' };
    case 'late-diastole':
      return m.hasAWave
        ? {
          lo: m.aStart - 0.02,
          // A now crosses QRS and ends at the next MVC. Older captures
          // placed A-end before QRS and retain the original tolerance.
          hi: m.aEnd > 1 ? m.aEnd : Math.min(m.aEnd + 0.03, 1 - Number.EPSILON),
          label: 'diástole tardía (onda A)',
        }
        : null;
    default:
      return null;
  }
}

export function inWindow(phase: number, lo: number, hi: number): boolean {
  const p = phase - Math.floor(phase);
  // windows may wrap around 0
  const test = (x: number) => x >= lo && x <= hi;
  return test(p) || test(p - 1) || test(p + 1);
}

/** Whether `phase` falls inside the window of `req`; null when the requirement has no window. */
export function inPhaseWindow(req: PhaseRequirement, phase: number, marks: PhaseMarks): boolean | null {
  const w = phaseWindow(req, marks);
  return w ? inWindow(phase, w.lo, w.hi) : null;
}
