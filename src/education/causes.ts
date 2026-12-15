// types only: the analysis module needs the anatomy engine, which the UI keeps out of its entry chunk (audit B7)
import type { ViewAnalysis } from '@/simulator/view-recognition/viewQuality';
import { DEFAULT_ACQUISITION, type AcquisitionSettings, type ImagingModality } from '@/simulator/renderer/types';
import type { PatientState } from '@/simulator/anatomy/thoraxModel';
// the modality table is a leaf (types only behind it) that the console UI already loads
import { isSpectralModality } from '@/simulator/renderer/modality';
// the view definitions are data the UI already loads (audit B7)
import { apexForeshortened, FORESHORTENING_REMEDY, SHADOW_CAUSE_FRACTION, VIEW_TARGETS } from '@/simulator/windows/viewDefinitions';

/**
 * Causal explanations (spec 91): every hint the tutor gives is tied to a physical cause and the effect
 * it has on the image or the measurement, so the learner understands *why*, not only *what to do*.
 */
export interface CausalExplanation {
  code: string;
  cause: string;
  effect: string;
  remedy: string;
}

/** A landmark's name as the analysis read it; its id on analyses from saved reports. */
export function landmarkName(v: Pick<ViewAnalysis, 'landmarkLabels'>, id: string): string {
  return v.landmarkLabels?.[id] ?? id;
}

/**
 * The causes behind an analysis. `settings`, `modality` and `patient` are those of the image analysed (the frozen
 * frame's while frozen): in PW, TDI and CW the 2D power is the slider «Potencia 2D», and the causes name it so, as the
 * hint does; the shadow between the ribs names the remedy the patient lacks, as the hint does.
 */
export function explainAnalysis(
  v: ViewAnalysis,
  settings: AcquisitionSettings,
  modality?: ImagingModality,
  patient?: PatientState,
): CausalExplanation[] {
  const out: CausalExplanation[] = [];
  const c = v.components;
  // with no view recognised there is no canonical plane nor recommended depth: the placeholder components read 0
  if (v.bestViewId && (c.plane < 0.7 || v.planeAngleDeg > 12)) {
    out.push({
      code: 'oblique-plane',
      cause: `El plano de corte está ${v.planeAngleDeg.toFixed(0)}° fuera del plano canónico de la vista.`,
      effect:
        'Las cavidades se ven ovaladas o acortadas y las paredes aparentan más grosor; los diámetros y volúmenes medidos no corresponden al eje real.',
      remedy:
        'Rota o abanica la sonda siguiendo la sugerencia hasta que las referencias de la vista queden en el plano.',
    });
  }
  if (apexForeshortened(v.window, v.foreshorteningDeg)) {
    out.push({
      code: 'foreshortening',
      cause: `El haz no atraviesa el ápex verdadero (acortamiento ${v.foreshorteningDeg.toFixed(0)}°).`,
      effect:
        'El VI se ve más corto y redondeado; Simpson subestima los volúmenes y el ápex parece hipercontráctil.',
      remedy: FORESHORTENING_REMEDY,
    });
  }
  if (c.landmarks < 0.6 && v.missingLandmarks.length) {
    const shownMissing = v.missingLandmarks.slice(0, 3);
    const sectorSet = new Set(v.sectorLimitedLandmarks ?? []);
    const recoverable = shownMissing.filter((id) => sectorSet.has(id));
    const remaining = shownMissing.filter((id) => !sectorSet.has(id));
    const remedy = !recoverable.length
      ? 'Ajusta la profundidad y el ángulo hasta incluir las referencias; comprueba que no queden bajo una sombra.'
      : remaining.length === 0
        ? 'Amplía el sector hasta incluirlas; estrecharlo solo sube el frame rate.'
        : `Amplía el sector para incluir ${recoverable.map((id) => landmarkName(v, id)).join(', ')}; para ${remaining.map((id) => landmarkName(v, id)).join(', ')}, ajusta la profundidad y el ángulo y comprueba que no ${remaining.length === 1 ? 'quede' : 'queden'} bajo una sombra.`;
    out.push({
      code: 'missing-landmarks',
      cause: `Faltan referencias de la vista: ${shownMissing.map((id) => landmarkName(v, id)).join(', ')}.`,
      effect:
        'Sin ellas la vista no es reconocible ni reproducible y las mediciones pierden su punto de referencia.',
      // a sector narrowed below the default that alone leaves recoverable landmarks out (`ViewAnalysis.sectorLimitedLandmarks`)
      remedy,
    });
  }
  // a diffuse loss between the ribs ends on «Penetración», which answers the dark myocardium as well: one remedy
  let penetrationCause = false;
  let shadow: CausalExplanation | null = null;
  // a light probe dims every line: the shadow and the dark myocardium are the contact's (`ViewAnalysis.poorContact`)
  if (v.poorContact) {
    out.push({
      code: 'poor-contact',
      cause: 'La sonda apoya con poca presión: el acoplamiento con la piel es parcial.',
      effect: 'Todas las líneas pierden eco: la imagen se oscurece y parece en sombra sin costilla ni pulmón delante.',
      remedy: 'Apoya la sonda con más presión (W) antes de tocar la ganancia.',
    });
  } else if (v.shadowFraction > SHADOW_CAUSE_FRACTION) {
    const diffuse = v.diffuseShadow === true && (v.window === 'parasternal' || v.window === 'apical');
    shadow = shadowCause(v.window, v.shadowFraction, settings.frequencyMHz <= PENETRATION_MHZ, patient, diffuse);
    if (shadow) out.push(shadow);
    penetrationCause = diffuse && shadow?.remedy === PENETRATION_REMEDY;
  }
  // the gain is judged on the lit heart under a named shadow: when even that is dark, the shadow's «no subas la
  // ganancia» would contradict the gain's «Sube la ganancia» beside it
  let raisesGain = false;
  if (c.gain < 0.7) {
    // what the image shows, as the hint reads it: with the power lowered a positive gain can still leave it dark.
    // Analyses from saved reports carry no flags; there the gain's sign decides, as it did
    const over = v.overgain ?? settings.gainDb > 0;
    const dark = v.darkMyocardium ?? !over;
    const noiseLimited = v.noiseLimitedPower === true;
    // the analysis records the power only where its echo loss is a meaningful part of the darkness
    // (`echoWeakeningPowerDb`): a trivial cut beside a low gain leaves the cause to the gain
    if ((dark || noiseLimited) && v.reducedPowerDb !== undefined) {
      const spectral = modality !== undefined && isSpectralModality(modality);
      const noisy = over || noiseLimited;
      out.push(reducedPowerCause(v.reducedPowerDb, noisy, settings.harmonics, spectral));
      raisesGain = !noisy;
    } else if (!(v.poorContact && !over) && !(penetrationCause && !over)) {
      // the console setting behind the greys, as viewQuality's `gainHint` names it: THI off, a frequency above the default,
      // or TGC bands lowered/raised over the LV in 2D
      const twoDConsole = modality === undefined || modality === '2d';
      const clutter = over && !settings.harmonics;
      const clutterAndGain = clutter && settings.gainDb > THI_CLEARS_GAIN_DB;
      const fundamentalClutter = !over && v.clutterLimitedFundamental === true && !settings.harmonics;
      const tgcHigh =
        over &&
        !clutter &&
        twoDConsole &&
        v.lvBloodTgcDb !== undefined &&
        v.lvBloodTgcDb >= TGC_HINT_MIN_CUT_DB &&
        v.lvBloodTgcDb >= settings.gainDb - DEFAULT_ACQUISITION.gainDb;
      const attenuated = !over && !fundamentalClutter && settings.frequencyMHz > DEFAULT_ACQUISITION.frequencyMHz;
      const tgcLow =
        !over &&
        !fundamentalClutter &&
        !attenuated &&
        twoDConsole &&
        v.lvTgcDb !== undefined &&
        v.lvTgcDb <= -TGC_HINT_MIN_CUT_DB &&
        -v.lvTgcDb >= DEFAULT_ACQUISITION.gainDb - settings.gainDb;
      raisesGain = !over && !fundamentalClutter && !attenuated && !tgcLow;
      out.push({
        code: over ? 'over-gain' : 'under-gain',
        cause: clutter
          ? 'Sin armónicos (THI apagado), el clutter y el eco de la sangre aclaran la cavidad.'
          : fundamentalClutter
            ? 'Sin armónicos (THI apagado), el clutter limita el contraste entre el miocardio oscuro y la cavidad.'
            : tgcHigh
              ? 'La TGC está subida a la profundidad de la cavidad: se amplifican los ecos débiles y el ruido en esa zona.'
              : over
                ? 'Ganancia global excesiva: se amplifica también el ruido electrónico.'
                : attenuated
                  ? `A ${frequencyText(settings.frequencyMHz)} el haz se atenúa más: los ecos del miocardio quedan bajo el umbral de la escala.`
                  : tgcLow
                    ? 'La TGC está bajada a la profundidad del miocardio: los ecos de esa zona quedan bajo el umbral de la escala.'
                    : 'Ganancia insuficiente: los ecos débiles del miocardio quedan bajo el umbral de la escala.',
        effect: over
          ? 'La sangre se aclara hacia el gris del miocardio y el borde endocárdico se pierde: las paredes parecen más gruesas y la cavidad más pequeña.'
          : fundamentalClutter
            ? 'Subir la ganancia aclara también el clutter intracavitario y no recupera la definición del borde endocárdico.'
            : tgcLow
              ? 'Las paredes se ven oscuras y discontinuas a esa profundidad; subir la ganancia global aclararía de más el resto del sector.'
              : 'Las paredes se ven oscuras y discontinuas; los bordes son difíciles de seguir.',
        remedy: clutter
          ? clutterAndGain
            ? 'Activa THI y baja la ganancia.'
            : 'Activa THI.'
          : fundamentalClutter
            ? 'Activa THI.'
            : tgcHigh
              ? 'Baja las bandas de TGC de la zona brillante o pulsa Reset en TGC.'
              : over
                ? 'Baja la ganancia hasta que la cavidad quede gris oscura, claramente más oscura que el miocardio, y ajusta la TGC por profundidad.'
                : attenuated
                  ? PENETRATION_REMEDY
                  : tgcLow
                    ? 'Sube las bandas de TGC de la zona oscura o pulsa Reset en TGC.'
                    : 'Sube la ganancia o la TGC en la zona oscura.',
      });
    }
  }
  if (raisesGain && shadow) shadow.remedy = shadow.remedy.replace(NO_MORE_GAIN, '');
  // too deep or too shallow for the recognised view's range, as the hint reads it: a fixed 18 cm told the PSAX apex
  // (10-14 cm) at 17 cm its depth was insufficient while the hint said too deep
  const target = v.bestViewId ? VIEW_TARGETS.find((t) => t.id === v.bestViewId) : undefined;
  if (target && c.depth < 0.7) {
    const deep = settings.depthCm > target.recommendedDepthRangeCm[1];
    out.push({
      code: 'depth',
      cause: deep ? 'Profundidad excesiva para la vista.' : 'Profundidad insuficiente para la vista.',
      effect:
        deep
          ? 'La imagen útil ocupa una fracción pequeña de la pantalla y el frame rate baja (más tiempo por línea).'
          : 'Las estructuras posteriores (aurícula, pericardio) quedan fuera del sector.',
      remedy:
        'Ajusta la profundidad para que la estructura más posterior de interés quede cerca del borde inferior.',
    });
  }
  return out;
}

/** The «Penetración» preset's transmit frequency: at or below it the advice to lower the frequency is spent. */
const PENETRATION_MHZ = 1.75;
const PENETRATION_REMEDY = 'Usa Penetración (frecuencia más baja).';
/** viewQuality's: above this gain (dB) THI alone does not clear a bright cavity (HFrEF A4C with THI on: 0.96 at +3 dB). */
const THI_CLEARS_GAIN_DB = 3;
/** viewQuality's: least TGC cut or boost (dB) over the LV that the tutor names instead of global gain. */
const TGC_HINT_MIN_CUT_DB = 3;

/** viewQuality's `frequencyText`, copied because this module may import only its types (see above). */
function frequencyText(mhz: number): string {
  return `${String(Math.round(mhz * 100) / 100).replace('.', ',')} MHz`;
}

/**
 * The shadow, as its window makes it. Between the ribs it is a rib, the lung or calcium, dodged from the next space or
 * in expiration. The subcostal and suprasternal windows have no rib in the path: there the shadow is diffuse loss
 * (depth and liver at 0.7 against 0.5 dB/cm/MHz; neck muscle, then mediastinal fat at 5-9 cm). At the presets of the
 * 10 cases, 1.75 MHz THI («Penetración») took the cause from 19/40 analyses to 0/40 in the subcostal four-chamber view
 * and from 28/40 to 5/40 at the cava; at the arch only from 17/40 to 12/40, so the contact comes first there.
 * Between the ribs the remedy follows the patient, as viewQuality's shadow hint does: a supine patient is turned to
 * DLI (the 6 parasternal/apical presets of the 10 cases, held: 27 → 93, where expiration gave 26), and expiration is
 * asked for only while the patient breathes in. Without the patient both moves are named, as they were.
 * A `diffuse` shadow between the ribs (`ViewAnalysis.diffuseShadow`) has no obstacle in its path: the depth and the
 * myocardium absorb the beam, as subcostally (HOCM A4C at the defaults: 27 % in shadow, 14 % at 1.75 MHz THI). Only in
 * DLI, as in viewQuality's shadow hint: supine, the posture comes first. The breath does not change it (HOCM A4C 25, 26
 * and 27 % in expiration, free breathing and inspiration, all diffuse). Without the patient the old wording stays.
 */
/** The end of a rib or lung shadow's remedy: gain does not bring back echo the obstacle stopped. */
const NO_MORE_GAIN = '; no subas la ganancia';

function shadowCause(
  window: ViewAnalysis['window'],
  fraction: number,
  penetrating: boolean,
  patient?: PatientState,
  diffuse = false,
): CausalExplanation | null {
  const share = `${(fraction * 100).toFixed(0)} % en sombra`;
  const faint =
    'Las estructuras lejanas devuelven poco eco: las paredes se ven discontinuas y los cálculos de área/volumen quedan incompletos.';
  // already at the penetration frequency the subcostal loss has no remedy left to give
  if (window === 'subcostal')
    return penetrating
      ? null
      : {
          code: 'shadowing',
          cause: `Aquí no hay costillas: la profundidad atenúa el haz (${share}).`,
          effect: faint,
          remedy: PENETRATION_REMEDY,
        };
  if (window === 'suprasternal')
    return {
      code: 'shadowing',
      cause: `El tejido del cuello y del mediastino o el pulmón atenúan el haz (${share}).`,
      effect: faint,
      remedy: penetrating ? 'Reajusta el apoyo en la escotadura.' : 'Reajusta el apoyo en la escotadura; prueba Penetración.',
    };
  const effect =
    'Detrás del obstáculo no hay eco: las paredes desaparecen y los cálculos de área/volumen quedan incompletos.';
  if (patient && patient.position !== 'left-lateral')
    return {
      code: 'shadowing',
      cause: `Una costilla, el esternón o el pulmón (más en supino) bloquea parte del sector (${share}).`,
      effect,
      remedy: `Gira al paciente a DLI o muévete al espacio intercostal vecino${NO_MORE_GAIN}.`,
    };
  const breathing = !patient || patient.respiration === 'inspiration' || patient.respiration === 'free-breathing';
  if (diffuse && patient)
    return penetrating
      ? null
      : {
          code: 'shadowing',
          cause: `La profundidad y el miocardio atenúan el haz (${share}).`,
          effect: faint,
          remedy: PENETRATION_REMEDY,
        };
  return {
    code: 'shadowing',
    cause: `Una costilla, el pulmón o una calcificación bloquea parte del sector (${share}).`,
    effect,
    remedy: `Muévete al espacio intercostal vecino${breathing ? ', pide espiración' : ''} o rota levemente para esquivar el obstáculo${NO_MORE_GAIN}.`,
  };
}

/**
 * A transmit power as the console prints it («−6 dB»), with the decimal comma of the prose: viewQuality's `powerDbText`,
 * copied because this module may import only its types (see above). The tests pin both to the same text.
 */
function powerDbText(db: number): string {
  const v = Math.round(Math.abs(db) * 10) / 10;
  return `${v === 0 ? '0' : `−${String(v).replace('.', ',')}`} dB`;
}

/**
 * A dark myocardium with the transmit power lowered (`ViewAnalysis.reducedPowerDb`): the echo is weaker against a
 * receiver noise that the gain amplifies alike. ALARA raises the gain first and the power only if the myocardium stays
 * near the noise; when the cavity is bright as well, the noise already fills it and only the power separates the walls
 * from it. In PW, TDI and CW (`spectral`) the power to raise is «Potencia 2D», not the Doppler beam's, as viewQuality's
 * `gainHint` says (this module may not import it: see above; the tests pin both wordings).
 */
function reducedPowerCause(
  powerDb: number,
  overgain: boolean,
  harmonics: boolean,
  spectral: boolean,
): CausalExplanation {
  const power = `${spectral ? 'Potencia 2D' : 'Potencia de transmisión'} reducida (${powerDbText(powerDb)})`;
  const control = spectral ? 'la potencia 2D' : 'la potencia';
  const thi = harmonics ? ' (con THI, el eco armónico cae el doble)' : '';
  return overgain
    ? {
        code: 'reduced-power',
        cause: `${power}: el eco del miocardio queda cerca del ruido electrónico${thi}.`,
        effect:
          'La ganancia amplifica eco y ruido por igual: el ruido aclara la cavidad hacia el gris del miocardio mientras las paredes siguen oscuras, y los bordes endocárdicos se pierden.',
        remedy: `Sube ${control} hasta que el miocardio se separe del ruido; luego baja la ganancia hasta que la cavidad quede gris oscura, claramente más oscura que el miocardio.`,
      }
    : {
        code: 'reduced-power',
        cause: `${power}: el pulso es más débil y el miocardio devuelve menos eco${thi}; la ganancia actual no lo compensa.`,
        effect:
          'Las paredes se ven oscuras y discontinuas. La ganancia amplifica eco y ruido por igual: devuelve el brillo mientras el miocardio supere el ruido, pero no la relación señal/ruido.',
        remedy: `Por ALARA, sube primero la ganancia o la TGC en la zona oscura; si el miocardio sigue cerca del ruido, sube ${control}.`,
      };
}

const SUBCOSTAL_VIEWS = new Set(['subcostal-4c', 'subcostal-ivc']);

/**
 * Non-intrusive posture coaching hint for subcostal windows: never overrides the learner's
 * patient position automatically, but explains why «Supino» with the probe on the subcostal window (supine with the
 * knees bent) improves the subcostal acoustic window when the patient is not yet in that position.
 */
export function subcostalPostureHint(
  targetViewId: string | null,
  bestViewId: string | null,
  position: PatientState['position'],
): string | null {
  if (position === 'subcostal-supine') return null;
  const activeSubcostal =
    (targetViewId !== null && SUBCOSTAL_VIEWS.has(targetViewId)) ||
    (bestViewId !== null && SUBCOSTAL_VIEWS.has(bestViewId));
  if (!activeSubcostal) return null;
  return 'Sugerencia de postura: con la sonda subcostal, pulsa «Supino» para relajar el abdomen y abrir mejor la ventana.';
}

/** Physical causes of each Doppler and console effect, used by the artifact lab. */
export const DOPPLER_CAUSES: Record<string, CausalExplanation> = {
  aliasing: {
    code: 'aliasing',
    cause:
      'La frecuencia de repetición de pulsos (PRF) es menor que el doble del desplazamiento Doppler: la fase entre pulsos se pliega.',
    effect:
      'La velocidad aparece con el signo opuesto (el pico se "envuelve" desde abajo); el color muestra mosaico.',
    remedy:
      'Sube la escala (PRF), desplaza la línea de base, usa una frecuencia más baja o cambia a Doppler continuo.',
  },
  angle: {
    code: 'angle',
    cause: 'El Doppler mide sólo la componente de la velocidad paralela al haz: v·cos θ.',
    effect:
      'Con 20° se pierde el 6 % y con 40° el 23 % de la velocidad real; los gradientes (4v²) se subestiman aún más.',
    remedy:
      'Alinea el haz con el flujo desde otra ventana o angulación; no uses corrección de ángulo en cardiología.',
  },
  blooming: {
    code: 'blooming',
    cause:
      'La ganancia de color amplifica también las señales débiles fuera del chorro y en el tejido.',
    effect: 'El color «rebosa» sobre las paredes y el chorro parece mayor de lo que es.',
    remedy:
      'Baja la ganancia de color hasta que el tejido quede sin color y el chorro conserve sus bordes.',
  },
};
