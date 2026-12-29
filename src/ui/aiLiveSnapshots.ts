import type {
  AiChamberSnapshot,
  AiPlaxSnapshot,
  AiReportSnapshot,
  AiStrainSnapshot,
} from '@/simulator/ai/aiReportTypes';

export interface LiveAiSnapshots {
  strain: AiStrainSnapshot | null;
  plax: AiPlaxSnapshot | null;
  chambers: AiChamberSnapshot | null;
  /** Version token incremented only when an available snapshot meaningfully changes. */
  version: number;
}

const listeners = new Set<() => void>();

let current: LiveAiSnapshots = {
  strain: null,
  plax: null,
  chambers: null,
  version: 0,
};

function notify(): void {
  for (const fn of listeners) fn();
}

function sameStrain(a: AiStrainSnapshot | null, b: AiStrainSnapshot | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  if (
    a.studyKey !== b.studyKey ||
    a.viewCount !== b.viewCount ||
    a.layer !== b.layer ||
    a.primaryView !== b.primaryView ||
    Math.round(a.glsPct * 10) !== Math.round(b.glsPct * 10) ||
    a.viewsAcquired.length !== b.viewsAcquired.length
  ) {
    return false;
  }
  for (let i = 0; i < a.viewsAcquired.length; i++) {
    if (a.viewsAcquired[i] !== b.viewsAcquired[i]) return false;
  }
  const aKeys = Object.keys(a.segments);
  const bKeys = Object.keys(b.segments);
  if (aKeys.length !== bKeys.length) return false;
  for (const k of aKeys) {
    const id = Number(k);
    const av = a.segments[id];
    const bv = b.segments[id];
    if (bv === undefined || Math.round(av! * 10) !== Math.round(bv * 10)) return false;
  }
  return true;
}

function samePlax(a: AiPlaxSnapshot | null, b: AiPlaxSnapshot | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.studyKey === b.studyKey &&
    a.phaseTag === b.phaseTag &&
    a.ivsdMm === b.ivsdMm &&
    a.lveddMm === b.lveddMm &&
    a.lvpwdMm === b.lvpwdMm &&
    a.aoRootMm === b.aoRootMm &&
    a.lvotMm === b.lvotMm &&
    a.lvotPhaseTag === b.lvotPhaseTag
  );
}

function sameChambers(a: AiChamberSnapshot | null, b: AiChamberSnapshot | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.studyKey === b.studyKey &&
    a.viewLabel === b.viewLabel &&
    a.efPct === b.efPct &&
    a.efKind === b.efKind &&
    a.laviMlM2 === b.laviMlM2 &&
    a.facPct === b.facPct &&
    a.raAreaCm2 === b.raAreaCm2 &&
    a.rvAreaCm2 === b.rvAreaCm2
  );
}

export function publishLiveAiSnapshot(snap: AiReportSnapshot): void {
  if (snap.kind === 'strain') {
    if (sameStrain(current.strain, snap)) return;
    current = { ...current, strain: snap, version: current.version + 1 };
    notify();
  } else if (snap.kind === 'plax') {
    if (samePlax(current.plax, snap)) return;
    current = { ...current, plax: snap, version: current.version + 1 };
    notify();
  } else {
    if (sameChambers(current.chambers, snap)) return;
    current = { ...current, chambers: snap, version: current.version + 1 };
    notify();
  }
}

export function clearLiveAiSnapshot(kind?: 'strain' | 'plax' | 'chambers' | 'seg'): void {
  if (!kind) {
    if (!current.strain && !current.plax && !current.chambers) return;
    current = { strain: null, plax: null, chambers: null, version: current.version + 1 };
    notify();
    return;
  }
  if (kind === 'strain') {
    if (!current.strain) return;
    current = { ...current, strain: null, version: current.version + 1 };
    notify();
  } else if (kind === 'seg') {
    if (!current.plax && !current.chambers) return;
    current = { ...current, plax: null, chambers: null, version: current.version + 1 };
    notify();
  } else if (kind === 'plax') {
    if (!current.plax) return;
    current = { ...current, plax: null, version: current.version + 1 };
    notify();
  } else {
    if (!current.chambers) return;
    current = { ...current, chambers: null, version: current.version + 1 };
    notify();
  }
}

export function getLiveAiSnapshots(): LiveAiSnapshots {
  return current;
}

export function subscribeLiveAiSnapshots(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
