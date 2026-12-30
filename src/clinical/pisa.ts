/** Convergence direction is physiological (toward the probe = +1), before display inversion. */
export const PISA_TARGETS = ['mr', 'tr', 'ar'] as const;
export type PisaTarget = typeof PISA_TARGETS[number];

export const PISA = {
  mr: { views: ['a4c', 'a3c', 'a2c', 'plax'], phase: 'systole', va: 0.38, label: 'IM', valve: 'mitral' },
  tr: { views: ['a4c', 'rv-focused', 'psax-av', 'subcostal-4c'], phase: 'systole', va: 0.32, label: 'IT', valve: 'tricuspídea' },
  ar: { views: ['a5c', 'a3c', 'plax'], phase: 'diastole', va: 0.38, label: 'IAo', valve: 'aórtica' },
} as const;

export function pisaTargetFor(id: string | null | undefined): PisaTarget | null {
  switch (id) {
    case 'mr-pisa-radius': return 'mr';
    case 'tr-pisa-radius': return 'tr';
    case 'ar-pisa-radius': return 'ar';
    default: return null;
  }
}

export function pisaEligible(target: PisaTarget, view: string | null | undefined): boolean {
  return !!view && PISA[target].views.some(v => v === view);
}

export function pisaDirection(target: PisaTarget, view?: string | null): 1 | -1 {
  return target === 'ar' && view !== 'plax' ? 1 : -1;
}

/** ASE 2017 quantitative criteria. Each is supporting evidence for integrative grading. */
export const PISA_SEVERE = {
  tr: { eroaCm2: 0.40, rvolMl: 45 },
  ar: { eroaCm2: 0.30, rvolMl: 60 },
} as const;
