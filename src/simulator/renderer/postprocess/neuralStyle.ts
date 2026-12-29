/** Supported real-scanner FiLM tone/texture profiles for EchoRealNet-GL v10. */
export const NEURAL_SCANNER_STYLES = ['vivid', 'epiq', 'pocus'] as const;
export type NeuralScannerStyle = (typeof NEURAL_SCANNER_STYLES)[number];

export function isNeuralScannerStyle(v: unknown): v is NeuralScannerStyle {
  return v === 'vivid' || v === 'epiq' || v === 'pocus';
}

export function neuralStyleIndex(style: NeuralScannerStyle | undefined): 0 | 1 | 2 {
  return style === 'epiq' ? 1 : style === 'pocus' ? 2 : 0;
}
