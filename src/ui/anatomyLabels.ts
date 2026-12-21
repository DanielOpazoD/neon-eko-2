import type { AnatomyChoice } from '@/simulator/core/protocol';

/**
 * The anatomy choices as the interface names them: a short label for the top bar's selector (decision 376), the panel's
 * label and the tooltip that says what each heart is. One table for the top bar and the Dev panel.
 */
export const ANATOMY_LABELS: Record<AnatomyChoice, { short: string; panel: string; tip: string }> =
  {
    analytic: {
      short: 'Analítica',
      panel: 'analítica',
      tip: 'Corazón del modelo analítico de referencia (por omisión)',
    },
    ct4d: {
      short: 'TC 4D',
      panel: 'TC 4D multipaciente',
      tip: 'Corazones humanos reales por TC (Rodero 2021 + Strocchi 2020, CC BY 4.0) asignados automáticamente al fenotipo clínico con mecánica 4D regional',
    },
    rodero: {
      short: 'Rodero',
      panel: 'Rodero (legado)',
      tip: 'Corazón medio de Rodero et al. 2021 (TC, CC BY 4.0) conservado para compatibilidad y regresión',
    },
  };
