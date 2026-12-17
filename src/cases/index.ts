import { normalExcellentCase } from './normal-excellent';
import { aorticStenosisSevereCase } from './aortic-stenosis-severe';
import { hfrefSevereMrCase } from './hfref-severe-mr';
import { inferiorRwmaCase } from './inferior-rwma';
import { hocmSamCase } from './hocm-sam';
import { mvpPrimaryMrCase } from './mvp-primary-mr';
import { pulmonaryHypertensionRvCase } from './pulmonary-hypertension-rv';
import { pericardialEffusionTamponadeCase } from './pericardial-effusion-tamponade';
import { aorticRegurgitationSevereCase } from './aortic-regurgitation-severe';
import { mitralStenosisSevereCase } from './mitral-stenosis-severe';
import { hfpefConcentricLvhCase } from './hfpef-concentric-lvh';
import type { CaseDefinition, CaseDefinitionInput } from './schema';
import { normalizeCase } from './normalizeCase';

/** Clinical case catalogue (1 normal reference + 10 distinct pathological phenotypes). */
export const CASE_INPUTS: CaseDefinitionInput[] = [
  normalExcellentCase,
  hfrefSevereMrCase,
  inferiorRwmaCase,
  aorticStenosisSevereCase,
  hocmSamCase,
  mvpPrimaryMrCase,
  pulmonaryHypertensionRvCase,
  pericardialEffusionTamponadeCase,
  aorticRegurgitationSevereCase,
  mitralStenosisSevereCase,
  hfpefConcentricLvhCase,
];

export function listCases(): { id: string; title: string; difficulty: number }[] {
  return CASE_INPUTS.map((c) => ({ id: c.id, title: c.title, difficulty: c.difficulty }));
}

const normalizedCache = new Map<string, CaseDefinition>();

export function loadCaseById(id: string): CaseDefinition {
  const input = CASE_INPUTS.find((c) => c.id === id) ?? normalExcellentCase;
  const cached = normalizedCache.get(input.id);
  if (cached) return cached;
  const normalized = normalizeCase(input);
  normalizedCache.set(input.id, normalized);
  return normalized;
}
