import type { CaseDefinition } from '@/cases/schema';

export const WINDOW_DIFFICULTIES = ['case', 'optimal', 'moderate', 'difficult'] as const;
export type WindowDifficulty = (typeof WINDOW_DIFFICULTIES)[number];

export function isWindowDifficulty(value: unknown): value is WindowDifficulty {
  return WINDOW_DIFFICULTIES.some(difficulty => value === difficulty);
}

// The difficult profile follows the simulator's difficult-window fixture. Chest wall
// thickness is anatomical, before the thorax model's additional adipose path length.
const profiles = {
  optimal: {
    chestWallThicknessCm: 1.8, chestWallAttenuation: 0.04, lungOverlapCm: 0,
    clutterLevel: 0.04, obesityAttenuation: 0, emphysemaScatter: 0,
  },
  moderate: {
    chestWallThicknessCm: 2.6, chestWallAttenuation: 0.32, lungOverlapCm: 0.6,
    clutterLevel: 0.28, obesityAttenuation: 0.22, emphysemaScatter: 0.16,
  },
  difficult: {
    chestWallThicknessCm: 3.4, chestWallAttenuation: 0.6, lungOverlapCm: 1.2,
    clutterLevel: 0.55, obesityAttenuation: 0.5, emphysemaScatter: 0.4,
  },
} as const;

/** Acquisition-only overrides. Keep the cached case, its rotation and its physiology intact. */
export function caseWithWindowDifficulty(
  source: CaseDefinition,
  difficulty: WindowDifficulty = 'case',
): CaseDefinition {
  if (difficulty === 'case') return source;
  const { chestWallThicknessCm, ...acoustic } = profiles[difficulty];
  return {
    ...source,
    bodyHabitus: { ...source.bodyHabitus, chestWallThicknessCm },
    acousticWindow: { ...source.acousticWindow, ...acoustic },
  };
}
