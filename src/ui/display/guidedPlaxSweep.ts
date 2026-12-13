import { useSimStore } from '@/app/store';
import { acquisitionSettingsKey, patientKey } from '@/simulator/core/acquisitionKeys';
import { sameCineProbePosition } from '@/simulator/measurements/acquisitionPose';
import type { AutoPlaxResult, AutoPlaxSuccess } from '@/simulator/measurements/autoPlax';
import { steerSectorInPlane, TILT_LIMIT_DEG } from '@/simulator/probe/pose';
import { widerLvotCut, type LvotCut } from '@/simulator/measurements/lvotSweep';
import { markAppViews, placeAppProbe } from './appProbe';

/**
 * Practice-mode fan. Exploratory cuts are read without freezing or saving any caliper. The planes it tilts to are the
 * app's: PLAX counts as reached with its preset, also when the learner was already on it and no preset ran.
 */
export async function acquireGuidedPlaxSweep(
  first: AutoPlaxSuccess,
  current: () => boolean,
  acquire: () => Promise<boolean>,
  preview: () => Promise<AutoPlaxResult>,
  emit: (message: string) => void,
): Promise<LvotCut[] | null> {
  const initial = useSimStore.getState(), base = initial.probe;
  let survey = first.lvotSweep;
  if (!survey || survey.status === 'compared' || initial.patient.respiration === 'free-breathing') return [];
  // the fan sets the tilt dial: one read again past its limit (`stepProbe`) has no plane 4° either side on the dial
  if (Math.abs(base.tiltDeg) > TILT_LIMIT_DEG) return [];

  const settings = acquisitionSettingsKey(initial.settings), patient = patientKey(initial.patient);
  let expected = base;
  const owned = () => {
    const s = useSimStore.getState();
    return current() && s.caseId === initial.caseId && s.anatomy === initial.anatomy && s.modality === initial.modality &&
      s.imageFormation === initial.imageFormation && s.quality === initial.quality && !s.frozen &&
      acquisitionSettingsKey(s.settings) === settings && patientKey(s.patient) === patient &&
      sameCineProbePosition(s.probe, expected, true);
  };
  const move = (tiltDeg: number) => {
    markAppViews(['plax']);
    useSimStore.getState().setProbe({tiltDeg});
    expected = useSimStore.getState().probe;
  };
  if (!owned()) return null;
  if (survey.cut.beats < 2) {
    emit('Repitiendo la medida del TSVI en el plano inicial…');
    if (!(await acquire()) || !owned()) return null;
    const repeated = await preview();
    if (!owned()) return null;
    if (!repeated.ok || !repeated.lvotSweep || repeated.lvotSweep.cut.beats < 2) return [];
    survey = repeated.lvotSweep;
  }

  const baseline = survey.cut, peers = [baseline];
  let best = survey.wider ?? baseline;
  if (survey.wider) peers.push(survey.wider);
  const sampleAt = async (tilt: number) => {
    if (!owned()) return false;
    // a plane past the dial limit is not sampled: clamped, it was a smaller step than the fan says
    if (Math.abs(tilt) > TILT_LIMIT_DEG) return true;
    emit('Comparando el TSVI en un plano vecino del barrido…');
    move(tilt);
    if (!(await acquire()) || !owned()) return false;
    const sample = await preview();
    if (!owned()) return false;
    const cut = sample.ok ? sample.lvotSweep?.cut : undefined;
    if (cut && sameCineProbePosition(cut.probe, expected, true)) {
      peers.push(cut);
      if (widerLvotCut(cut, best)) best = cut;
    }
    return true;
  };
  let finished = false;
  try {
    if (!survey.wider) {
      for (const angle of [-4, 4]) {
        if (!(await sampleAt(base.tiltDeg + angle))) return null;
      }
    }
    // If the wider lumen was at the outermost position, acquire the other side of that cut too.
    if (best !== baseline) {
      const sign = Math.sign(best.probe.tiltDeg - base.tiltDeg);
      if (!(await sampleAt(best.probe.tiltDeg + sign * 4))) return null;
    }
    if (!owned()) return null;
    emit(best === baseline ? 'Volviendo al plano inicial para medir en un latido nuevo…' :
      'Volviendo al plano con mayor luz reproducible del TSVI…');
    move(best.probe.tiltDeg);
    if (!(await acquire()) || !owned()) return null;
    finished = true;
    return peers;
  } finally {
    // A learner who changes the controls or the study owns the new pose.
    if (!finished && owned() && !sameCineProbePosition(expected, base, true)) move(base.tiltDeg);
  }
}

/** Recover a clipped sinus at maximum aperture by steering within the current slice. */
export async function recoverGuidedPlaxRoot(
  first: AutoPlaxSuccess,
  current: () => boolean,
  acquire: () => Promise<boolean>,
  preview: () => Promise<AutoPlaxResult>,
  emit: (message: string) => void,
): Promise<AutoPlaxResult | null> {
  const initial = useSimStore.getState();
  const side = first.aorticRootClipSide;
  if (!side || initial.settings.sectorDeg < 100 || initial.patient.respiration === 'free-breathing') {
    return first;
  }
  const base = initial.probe;
  const shifted = steerSectorInPlane(base, side * 14);
  const settings = acquisitionSettingsKey(initial.settings);
  const patient = patientKey(initial.patient);
  const owns = (probe: typeof base) => {
    const state = useSimStore.getState();
    return current() && state.caseId === initial.caseId && state.anatomy === initial.anatomy &&
      state.modality === initial.modality && state.quality === initial.quality &&
      state.imageFormation === initial.imageFormation && !state.frozen &&
      acquisitionSettingsKey(state.settings) === settings && patientKey(state.patient) === patient &&
      sameCineProbePosition(state.probe, probe, true);
  };
  if (!owns(base)) return null;
  emit('Centrando la raíz aórtica en el mismo plano…');
  placeAppProbe(shifted, ['plax']);
  if (await acquire() && owns(shifted)) {
    const sample = await preview();
    if (!owns(shifted)) return null;
    if (sample.ok) {
      const ids = new Set(sample.calipers.map((c) => c.measurementId));
      if (ids.has('aortic-root') && first.calipers.every((c) => ids.has(c.measurementId))) return sample;
    }
  }
  if (!owns(shifted)) return null;
  emit('Volviendo al encuadre inicial de PLAX…');
  placeAppProbe(base, ['plax']);
  if (!(await acquire()) || !owns(base)) return null;
  const restored = await preview();
  return owns(base) ? restored : null;
}
