/** Explicit per-beat snapshot. Runtime beat tables are replaced, not edited, when physiology changes.
 * Offline callers that edit arrays can omit the snapshot from cycleStateAt to measure current values.
 */
export interface FlowPeaks {
  readonly mitral: number;
  /** Early-diastolic mitral E-wave peak flow (mL/s), decoupled from late-diastolic A when A > E. */
  readonly mitralE?: number;
  readonly tricuspid: number;
  readonly aortic: number;
  readonly pulmonary: number;
}
interface FlowTables {
  n: number;
  rrS?: number;
  timings?: { mitralOpenS: number; eAccelS: number };
  mitralFlowMlps: Float32Array;
  tricuspidFlowMlps: Float32Array;
  aorticFlowMlps: Float32Array;
  pulmonaryFlowMlps: Float32Array;
}
export function measureFlowPeaks(tables: FlowTables): FlowPeaks {
  let mitral = 1e-6,
    tricuspid = 1e-6,
    aortic = 1e-6,
    pulmonary = 1e-6;
  for (let i = 0; i < tables.n; i++) {
    mitral = Math.max(mitral, tables.mitralFlowMlps[i] ?? 0);
    tricuspid = Math.max(tricuspid, tables.tricuspidFlowMlps[i] ?? 0);
    aortic = Math.max(aortic, tables.aorticFlowMlps[i] ?? 0);
    pulmonary = Math.max(pulmonary, tables.pulmonaryFlowMlps[i] ?? 0);
  }
  let mitralE: number | undefined;
  if (
    tables.rrS &&
    tables.rrS > 0 &&
    tables.timings &&
    tables.timings.mitralOpenS < tables.rrS &&
    tables.mitralFlowMlps.length > 0
  ) {
    const len = tables.mitralFlowMlps.length;
    const phase = Math.min(0.999, (tables.timings.mitralOpenS + tables.timings.eAccelS) / tables.rrS);
    const f = phase * len - 0.5;
    const i0 = Math.floor(f);
    const frac = f - i0;
    const a = tables.mitralFlowMlps[((i0 % len) + len) % len] ?? 0;
    const b = tables.mitralFlowMlps[(((i0 + 1) % len) + len) % len] ?? 0;
    mitralE = a + (b - a) * frac;
  }
  return mitralE !== undefined
    ? { mitral, mitralE, tricuspid, aortic, pulmonary }
    : { mitral, tricuspid, aortic, pulmonary };
}
