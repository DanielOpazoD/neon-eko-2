import type { Measurement } from '@/simulator/measurements/types';
import type { ImagingModality } from '@/simulator/renderer/types';

/**
 * Staged curriculum (proposal 7): modules → lessons → tasks with automatic completion checks
 * evaluated against a snapshot of the learner's state. Tasks never move the probe for the learner;
 * each states why it matters (the causal thread of spec 91). Task ids are stable (progress keys).
 */
export interface LearnerSnapshot {
  caseId: string;
  mode: 'sandbox' | 'guided' | 'exam';
  viewProgress: Record<string, number>;
  /** Best score of each view reached by moving the probe, without its preset (decision 174). */
  handViewProgress: Record<string, number>;
  bestView: { id: string; score: number } | null;
  modality: ImagingModality;
  colorScaleMps: number;
  colorGainDb: number;
  gateStructure: number | null;
  gateFlowAngleDeg: number | null;
  measurements: Measurement[];
  impressionScore: number | null;
  settings: { depthCm: number; gainDb: number; frequencyMHz: number; harmonics: boolean };
}

export interface Task {
  id: string;
  title: string;
  why: string;
  caseId?: string;
  /** The view the task is worked in: «Abrir tarea» sets it as the target view of the guided mode. */
  viewId?: string;
  /**
   * The views its check needs reached by hand (`viewAtLeast`). A view whose preset was used never counts by hand in that
   * session, so «Abrir tarea» frees them and puts the probe at the start pose. Measurement and Doppler tasks have none:
   * their view's preset is how the learner gets the image to measure.
   */
  handViews?: string[];
  /**
   * The tasks this one builds on (decision 260): it stays locked, and is not completed even when its check passes, until
   * they are done — the five-chamber view before the outflow-tract Doppler, the biplane volumes before grading the MR.
   */
  requires?: string[];
  check: (s: LearnerSnapshot) => boolean;
}

export interface Lesson {
  id: string;
  title: string;
  goal: string;
  tasks: Task[];
}

export interface Module {
  id: string;
  title: string;
  lessons: Lesson[];
}

/**
 * A view reached by hand (decision 174): a score reached with the view's preset does not complete a task, or pressing the
 * button would teach nothing; after using it the learner opens the task (`handViews`) or reloads the case to try again.
 */
const viewAtLeast = (viewId: string, score: number) => (s: LearnerSnapshot) =>
  (s.handViewProgress[viewId] ?? 0) >= score;
/** A measurement with adequate technique, in `viewId` when given (a Simpson trace on a PLAX image is no A4C trace). */
const measuredOk =
  (measurementId: string, minTechnique = 0.75, viewId?: string) =>
  (s: LearnerSnapshot) =>
    s.measurements.some(
      (m) =>
        m.measurementId === measurementId &&
        (!viewId || m.sourceViewId === viewId) &&
        (m.technique?.score ?? 0) >= minTechnique,
    );
/** A trace in both apical planes, each with adequate technique: what the biplane method of discs needs (decision 180). */
const measuredBiplane =
  (measurementId: string, minTechnique = 0.75) =>
  (s: LearnerSnapshot) =>
    ['a4c', 'a2c'].every((view) =>
      s.measurements.some(
        (m) =>
          m.measurementId === measurementId &&
          m.sourceViewId === view &&
          (m.technique?.score ?? 0) >= minTechnique,
      ),
    );

export const CURRICULUM: Module[] = [
  {
    id: 'fundamentals',
    title: '1 · Fundamentos: ventana, plano y referencias',
    lessons: [
      {
        id: 'parasternal',
        title: 'Ventana paraesternal',
        goal: 'Obtener PLAX y los tres niveles de PSAX moviendo la sonda, no con botones: una vista cuyo preajuste usaste no cuenta hasta que abras su tarea o recargues el caso, y el PLAX con que abre la práctica libre cuenta cuando lo pierdas y lo vuelvas a encontrar.',
        tasks: [
          {
            id: 'plax-70',
            title: 'PLAX con puntuación ≥ 70 (caso normal)',
            why: 'El eje largo es la referencia de todas las medidas lineales del VI y de la raíz aórtica; un plano oblicuo las sobreestima.',
            caseId: 'normal-excellent-window',
            viewId: 'plax',
            handViews: ['plax'],
            check: viewAtLeast('plax', 70),
          },
          {
            id: 'psax-mv-60',
            title: 'PSAX nivel mitral ≥ 60',
            why: 'Al rotar 90° sin desplazar la sonda se comprueba que el plano gira alrededor del mismo eje del haz.',
            caseId: 'normal-excellent-window',
            viewId: 'psax-mv',
            handViews: ['psax-mv'],
            requires: ['plax-70'],
            check: viewAtLeast('psax-mv', 60),
          },
          {
            id: 'psax-pm-60',
            title: 'PSAX nivel papilar ≥ 60',
            why: 'Es el nivel donde se evalúan los 6 segmentos medios y la simetría del VI (circular = plano perpendicular).',
            caseId: 'normal-excellent-window',
            viewId: 'psax-pm',
            handViews: ['psax-pm'],
            requires: ['plax-70'],
            check: viewAtLeast('psax-pm', 60),
          },
          {
            id: 'psax-av-55',
            title: 'PSAX nivel aórtico ≥ 55',
            why: 'Abanicar hacia la base muestra la válvula aórtica «de frente»: su eje está 30° inclinado respecto del VI.',
            caseId: 'normal-excellent-window',
            viewId: 'psax-av',
            handViews: ['psax-av'],
            requires: ['plax-70'],
            check: viewAtLeast('psax-av', 55),
          },
          {
            id: 'psax-apex-55',
            title: 'PSAX nivel apical ≥ 55',
            why: 'El eje corto del ápex muestra en un anillo pequeño los segmentos apicales que los cortes basales no ven; se llega abanicando hacia el ápex sin perder el corte circular.',
            caseId: 'normal-excellent-window',
            viewId: 'psax-apex',
            handViews: ['psax-apex'],
            requires: ['psax-pm-60'],
            check: viewAtLeast('psax-apex', 55),
          },
        ],
      },
      {
        id: 'apical',
        title: 'Ventana apical',
        goal: 'Encontrar el ápex verdadero y rotar 60° entre A4C, A2C y A3C.',
        tasks: [
          {
            id: 'a4c-70',
            title: 'A4C con puntuación ≥ 70',
            why: 'El acortamiento apical es el error más frecuente: Simpson subestima volúmenes y la FE parece mejor.',
            caseId: 'normal-excellent-window',
            viewId: 'a4c',
            handViews: ['a4c'],
            check: viewAtLeast('a4c', 70),
          },
          {
            id: 'a2c-55',
            title: 'A2C ≥ 55 rotando ~60° antihorario',
            why: 'Con 60° el VD desaparece y quedan las paredes anterior e inferior: la rotación correcta es geométrica, no estética.',
            caseId: 'normal-excellent-window',
            viewId: 'a2c',
            handViews: ['a2c'],
            requires: ['a4c-70'],
            check: viewAtLeast('a2c', 55),
          },
          {
            id: 'a5c-60',
            title: 'A5C ≥ 60 abanicando anterior',
            why: 'Abrir el TSVI desde el ápex es la única forma de alinear el Doppler con el flujo aórtico.',
            caseId: 'normal-excellent-window',
            viewId: 'a5c',
            handViews: ['a5c'],
            requires: ['a4c-70'],
            check: viewAtLeast('a5c', 60),
          },
          {
            id: 'a3c-60',
            title: 'A3C ≥ 60 rotando ~60° más desde el A2C',
            why: 'El eje largo apical muestra el TSVI, la raíz y las paredes anteroseptal e inferolateral: completa los segmentos que el A4C y el A2C no ven.',
            caseId: 'normal-excellent-window',
            viewId: 'a3c',
            handViews: ['a3c'],
            requires: ['a2c-55'],
            check: viewAtLeast('a3c', 60),
          },
          {
            id: 'apical-segments',
            title: 'Los tres apicales (A4C, A2C y A3C) ≥ 60',
            why: 'Juntos cubren los 17 segmentos del VI; una pared que no se ve en ninguno queda sin evaluar.',
            caseId: 'normal-excellent-window',
            viewId: 'a4c',
            handViews: ['a4c', 'a2c', 'a3c'],
            requires: ['a3c-60'],
            check: (s) => ['a4c', 'a2c', 'a3c'].every((v) => viewAtLeast(v, 60)(s)),
          },
          {
            id: 'rv-focused-55',
            title: 'Apical enfocada en VD ≥ 55',
            why: 'Desplazar la sonda hacia lateral centra el VD: su diámetro basal y su pared libre sólo se miden bien aquí.',
            caseId: 'normal-excellent-window',
            viewId: 'rv-focused',
            handViews: ['rv-focused'],
            requires: ['a4c-70'],
            check: viewAtLeast('rv-focused', 55),
          },
        ],
      },
      {
        id: 'subcostal',
        title: 'Ventana subcostal',
        goal: 'Bajo el xifoides: cuatro cámaras con el septo interauricular y la vena cava inferior.',
        tasks: [
          {
            id: 'subcostal-4c-60',
            title: 'Subcostal cuatro cámaras ≥ 60',
            why: 'Es la ventana de rescate cuando el tórax no deja ver, y la que pone el septo interauricular perpendicular al haz.',
            caseId: 'normal-excellent-window',
            viewId: 'subcostal-4c',
            handViews: ['subcostal-4c'],
            check: viewAtLeast('subcostal-4c', 60),
          },
          {
            id: 'subcostal-ivc-60',
            title: 'Vena cava inferior en su eje largo ≥ 60',
            why: 'Su calibre y su colapso inspiratorio estiman la presión de la aurícula derecha.',
            caseId: 'normal-excellent-window',
            viewId: 'subcostal-ivc',
            handViews: ['subcostal-ivc'],
            requires: ['subcostal-4c-60'],
            check: viewAtLeast('subcostal-ivc', 60),
          },
        ],
      },
    ],
  },
  {
    id: 'optimisation',
    title: '2 · Optimización de imagen y artefactos',
    lessons: [
      {
        id: 'image-optimisation',
        title: 'Profundidad, armónicos y frecuencia',
        goal: 'Ajustar armónicos (THI), profundidad y frecuencia para maximizar resolución o penetración según el caso.',
        tasks: [
          {
            id: 'opt-plax-thi',
            title: 'PLAX ≥ 65 con armónicos (THI) y profundidad 14–16 cm',
            why: 'Los armónicos reducen lóbulos laterales y clutter de campo cercano; ajustar la profundidad a 14–16 cm aprovecha la resolución de pantalla en PLAX.',
            caseId: 'normal-excellent-window',
            viewId: 'plax',
            handViews: ['plax'],
            requires: ['plax-70'],
            check: (s) =>
              s.caseId === 'normal-excellent-window' &&
              viewAtLeast('plax', 65)(s) &&
              s.settings.harmonics &&
              s.settings.depthCm >= 14 &&
              s.settings.depthCm <= 16,
          },
          {
            id: 'opt-a4c-penetration',
            title: 'A4C ≥ 60 con frecuencia ≤ 2,2 MHz en ICFEr (VI dilatado)',
            why: 'En un corazón dilatado con mayor profundidad, bajar la frecuencia mejora la penetración sin abusar de la ganancia.',
            caseId: 'hfref-severe-mr',
            viewId: 'a4c',
            handViews: ['a4c'],
            requires: ['a4c-70'],
            check: (s) =>
              s.caseId === 'hfref-severe-mr' &&
              viewAtLeast('a4c', 60)(s) &&
              s.settings.frequencyMHz <= 2.2,
          },
        ],
      },
      {
        id: 'artifacts',
        title: 'Artefactos y sombras acústicas',
        goal: 'Reconocer sombra acústica por calcificación valvular y mantener un corte limpio sin sobrecompensar con ganancia.',
        tasks: [
          {
            id: 'artifact-calcified-av',
            title: 'PSAX nivel aórtico ≥ 55 en estenosis aórtica calcificada',
            why: 'El calcio valvular proyecta sombra acústica posterior; alinear el plano ortogonal a la raíz evita confundir sombra con apertura real.',
            caseId: 'aortic-stenosis-severe',
            viewId: 'psax-av',
            handViews: ['psax-av'],
            requires: ['psax-av-55'],
            check: (s) =>
              s.caseId === 'aortic-stenosis-severe' && viewAtLeast('psax-av', 55)(s),
          },
        ],
      },
    ],
  },
  {
    id: 'doppler',
    title: '3 · Doppler: color, alineación y PRF',
    lessons: [
      {
        id: 'colour',
        title: 'Color y escala',
        goal: 'Localizar el flujo con color y entender aliasing y blooming.',
        tasks: [
          {
            id: 'colour-low-scale',
            title: 'Color activo con escala ≤ 0,35 m/s (aliasing visible)',
            why: 'Con PRF baja el flujo normal supera Nyquist y se pliega: el mosaico no es turbulencia.',
            viewId: 'a4c',
            check: (s) => s.modality === 'color' && s.colorScaleMps <= 0.35,
          },
          {
            id: 'colour-normal-scale',
            title: 'Color con escala ≥ 0,55 m/s y ganancia ≤ 3 dB',
            why: 'La escala fisiológica y la ganancia justa muestran el flujo sin plegado ni rebose sobre el tejido.',
            viewId: 'a4c',
            requires: ['colour-low-scale'],
            check: (s) => s.modality === 'color' && s.colorScaleMps >= 0.55 && s.colorGainDb <= 3,
          },
          {
            id: 'mr-vc-pisa',
            title: 'Cuantificar la IM severa: VC o PISA en color y Vmax por CW',
            why: 'Combinar la vena contracta o el radio PISA (desplazando la línea base hacia el chorro) con la velocidad máxima por CW permite calcular el ORE sin depender sólo del área del chorro.',
            caseId: 'mvp-primary-mr',
            viewId: 'a4c',
            requires: ['colour-normal-scale'],
            check: (s) =>
              s.caseId === 'mvp-primary-mr' &&
              (measuredOk('mr-vena-contracta')(s) || measuredOk('mr-pisa-radius')(s)) &&
              measuredOk('mr-vmax')(s),
          },
        ],
      },
      {
        id: 'alignment',
        title: 'Alineación del haz',
        goal: 'Colocar el volumen de muestra en el TSVI con un ángulo haz–flujo ≤ 20°.',
        tasks: [
          {
            id: 'pw-lvot-aligned',
            title: 'PW con gate en el TSVI y ángulo ≤ 20°',
            why: 'El Doppler mide v·cos θ: la alineación se consigue con la ventana y la angulación, no con un botón.',
            viewId: 'a5c',
            requires: ['a5c-60'],
            check: (s) =>
              s.modality === 'pw' &&
              s.gateStructure === 18 &&
              s.gateFlowAngleDeg !== null &&
              s.gateFlowAngleDeg <= 20,
          },
          {
            id: 'lvot-vti-ok',
            title: 'VTI del TSVI con técnica ≥ 0,75',
            why: 'El VTI es la base del volumen sistólico y de la ecuación de continuidad; su técnica se evalúa por vista, gate y ángulo.',
            viewId: 'a5c',
            requires: ['pw-lvot-aligned'],
            check: measuredOk('lvot-vti'),
          },
          {
            id: 'cw-as-vmax',
            title: 'Vmax aórtica por CW con técnica ≥ 0,75 en la estenosis severa',
            why: 'El chorro de una estenosis supera el límite del PW: sólo el continuo, alineado desde el ápex, mide su velocidad máxima y con ella el gradiente.',
            caseId: 'aortic-stenosis-severe',
            viewId: 'a5c',
            requires: ['lvot-vti-ok'],
            check: (s) =>
              s.caseId === 'aortic-stenosis-severe' &&
              s.measurements.some(
                (m) =>
                  m.measurementId === 'av-vmax' &&
                  m.modality === 'cw' &&
                  (m.technique?.score ?? 0) >= 0.75,
              ),
          },
        ],
      },
    ],
  },
  {
    id: 'measurements',
    title: '4 · Mediciones con técnica',
    lessons: [
      {
        id: 'linear',
        title: 'Medidas lineales',
        goal: 'Medir TSVI, DTDVI y grosores en el cuadro y el plano correctos.',
        tasks: [
          {
            id: 'lvot-diameter-ok',
            title: 'Diámetro del TSVI con técnica ≥ 0,75',
            why: 'Su error se eleva al cuadrado en el área: 1 mm de error son ~10 % del volumen sistólico.',
            viewId: 'plax',
            requires: ['plax-70'],
            check: measuredOk('lvot-diameter'),
          },
          {
            id: 'lv-edd-ok',
            title: 'DTDVI en telediástole con técnica ≥ 0,75',
            why: 'Medir en el cuadro equivocado (sístole) o sobre un plano oblicuo cambia el diámetro varios milímetros.',
            viewId: 'plax',
            requires: ['plax-70'],
            check: measuredOk('lv-edd'),
          },
        ],
      },
      {
        id: 'volumes',
        title: 'Volúmenes y función',
        goal: 'Simpson en A4C sin acortamiento; E/A y e′.',
        tasks: [
          {
            id: 'simpson-edv',
            title: 'VTD por Simpson trazado en A4C',
            why: 'El trazado del endocardio y la longitud del eje largo determinan el volumen; el acortamiento lo subestima.',
            viewId: 'a4c',
            requires: ['a4c-70'],
            check: measuredOk('lv-edv-simpson', 0.75, 'a4c'),
          },
          {
            id: 'simpson-esv',
            title: 'VTS por Simpson en telesístole',
            why: 'La FE deriva de dos trazados: el cuadro telesistólico es el de cavidad mínima antes de abrirse la mitral.',
            viewId: 'a4c',
            requires: ['simpson-edv'],
            check: measuredOk('lv-esv-simpson', 0.75, 'a4c'),
          },
          {
            id: 'simpson-biplane',
            title: 'VTD biplano: Simpson en A4C y en A2C con técnica ≥ 0,75',
            why: 'Un solo plano supone un VI circular en su eje corto; el segundo plano, a 60°, corrige esa forma y es el método recomendado.',
            viewId: 'a4c',
            requires: ['simpson-edv', 'a2c-55'],
            check: measuredBiplane('lv-edv-simpson'),
          },
          {
            id: 'la-volume-biplane',
            title: 'Volumen de la AI en A4C y A2C con técnica ≥ 0,75',
            why: 'El volumen indexado de la AI resume la presión de llenado crónica; una AI dilatada puede salirse del sector a 16 cm y hay que ganar profundidad.',
            viewId: 'a4c',
            requires: ['simpson-biplane'],
            check: measuredBiplane('la-volume'),
          },
          {
            id: 'mitral-e-ok',
            title: 'Onda E con el gate en las puntas mitrales',
            why: 'Un gate en el anillo o en la aurícula cambia la forma y la velocidad de la onda E.',
            viewId: 'a4c',
            requires: ['a4c-70'],
            check: measuredOk('mitral-e'),
          },
          {
            id: 'e-prime-septal-ok',
            title: 'e′ septal por Doppler tisular con técnica ≥ 0,75',
            why: 'La velocidad e′ anular informa sobre relajación; E/e′ contribuye a estimar presión de llenado junto con otros parámetros y el contexto clínico.',
            viewId: 'a4c',
            requires: ['mitral-e-ok'],
            check: measuredOk('e-prime-septal'),
          },
          {
            id: 'pv-flow-ok',
            title: 'Flujo venoso pulmonar: ondas S y D en A4C con técnica ≥ 0,75',
            why: 'La relación S/D venosa pulmonar desempata la presión auricular izquierda en el algoritmo ASE 2025 y detecta inversión sistólica en la insuficiencia mitral severa.',
            caseId: 'normal-excellent-window',
            viewId: 'a4c',
            requires: ['mitral-e-ok'],
            check: (s) => measuredOk('pv-s')(s) && measuredOk('pv-d')(s),
          },
          {
            id: 'tapse-ok',
            title: 'TAPSE en modo M con técnica ≥ 0,75',
            why: 'El desplazamiento del anillo tricuspídeo hacia el ápex es la medida más reproducible de la función del VD.',
            viewId: 'a4c',
            requires: ['rv-focused-55'],
            check: measuredOk('tapse'),
          },
        ],
      },
      {
        id: 'pressures',
        title: 'Presiones del corazón derecho',
        goal: 'Estimar la presión de la aurícula derecha por la cava en un corazón derecho sobrecargado.',
        tasks: [
          {
            id: 'ivc-collapse',
            title: 'Colapso de la cava: diámetro en espiración y en inspiración con técnica ≥ 0,75',
            why: 'El calibre de la cava y cuánto colapsa al inspirar estiman la presión de la aurícula derecha, la que se suma al gradiente de la insuficiencia tricuspídea.',
            caseId: 'pulmonary-hypertension-rv',
            viewId: 'subcostal-ivc',
            requires: ['subcostal-ivc-60'],
            check: (s) =>
              s.caseId === 'pulmonary-hypertension-rv' &&
              measuredOk('ivc-diameter')(s) &&
              measuredOk('ivc-diameter-inspiration')(s),
          },
        ],
      },
    ],
  },
  {
    id: 'cases',
    title: '5 · Casos integradores',
    lessons: [
      {
        id: 'pathology',
        title: 'Reconocer la patología y redactar la impresión',
        goal: 'Completar la impresión estructurada con puntuación ≥ 70 en cada caso.',
        tasks: [
          {
            id: 'impression-as',
            title: 'Impresión ≥ 70 en la estenosis aórtica severa',
            why: 'Vmax, gradiente medio y AVA deben integrarse en un solo juicio de severidad.',
            caseId: 'aortic-stenosis-severe',
            requires: ['cw-as-vmax'],
            check: (s) => s.caseId === 'aortic-stenosis-severe' && (s.impressionScore ?? 0) >= 70,
          },
          {
            id: 'impression-hfref',
            title: 'Impresión ≥ 70 en la ICFEr',
            why: 'Distinguir disfunción severa con IM funcional y presiones de llenado elevadas.',
            caseId: 'hfref-severe-mr',
            requires: ['simpson-biplane'],
            check: (s) => s.caseId === 'hfref-severe-mr' && (s.impressionScore ?? 0) >= 70,
          },
          {
            id: 'impression-ph',
            title: 'Impresión ≥ 70 en la hipertensión pulmonar',
            why: 'El corazón derecho se juzga por tamaño, función, septo y PSVD, no por un solo número.',
            caseId: 'pulmonary-hypertension-rv',
            requires: ['ivc-collapse'],
            check: (s) =>
              s.caseId === 'pulmonary-hypertension-rv' && (s.impressionScore ?? 0) >= 70,
          },
          {
            id: 'impression-tamponade',
            title: 'Impresión ≥ 70 en el taponamiento',
            why: 'Reconocer colapsos y corazón oscilante convierte un derrame en una emergencia.',
            caseId: 'pericardial-effusion-tamponade',
            requires: ['subcostal-4c-60'],
            check: (s) =>
              s.caseId === 'pericardial-effusion-tamponade' && (s.impressionScore ?? 0) >= 70,
          },
          {
            id: 'rwma-inferior',
            title: 'Motilidad segmentaria: A2C ≥ 60 e impresión ≥ 70 en el infarto inferior',
            why: 'La pared inferior se juzga en el A2C y en los ejes cortos: la alteración segmentaria se reconoce pared por pared, no por la FEVI global.',
            caseId: 'inferior-rwma',
            viewId: 'a2c',
            handViews: ['a2c'],
            requires: ['apical-segments'],
            check: (s) =>
              s.caseId === 'inferior-rwma' &&
              viewAtLeast('a2c', 60)(s) &&
              (s.impressionScore ?? 0) >= 70,
          },
          {
            id: 'mr-grading',
            title: 'Graduar la IM del prolapso: volumen de la AI biplano e impresión ≥ 70',
            why: 'La severidad de la IM se integra con el chorro en color, el tamaño de la AI y del VI y el mecanismo; un solo signo no la gradúa.',
            caseId: 'mvp-primary-mr',
            viewId: 'a4c',
            requires: ['la-volume-biplane', 'colour-normal-scale'],
            check: (s) =>
              s.caseId === 'mvp-primary-mr' &&
              measuredBiplane('la-volume')(s) &&
              (s.impressionScore ?? 0) >= 70,
          },
          {
            id: 'impression-ar',
            title: 'Insuficiencia aórtica severa: PHT o Vmax por CW e impresión ≥ 70',
            why: 'Un PHT corto (< 200 ms) refleja rápida igualación de presiones aorto-ventriculares; se integra con el chorro en color, la dilatación del VI y la inversión en aorta descendente.',
            caseId: 'aortic-regurgitation-severe',
            viewId: 'a5c',
            requires: ['cw-as-vmax'],
            check: (s) =>
              s.caseId === 'aortic-regurgitation-severe' &&
              (measuredOk('ar-pht')(s) || measuredOk('ar-vmax')(s)) &&
              (s.impressionScore ?? 0) >= 70,
          },
          {
            id: 'impression-ms',
            title: 'Estenosis mitral severa: PHT mitral e impresión ≥ 70',
            why: 'La pendiente lenta del flujo transmitral (PHT prolongado, AVM = 220 / PHT) cuantifica la severidad junto con la dilatación de la AI y la hipertensión pulmonar secundaria.',
            caseId: 'mitral-stenosis-severe',
            viewId: 'a4c',
            requires: ['mitral-e-ok'],
            check: (s) =>
              s.caseId === 'mitral-stenosis-severe' &&
              measuredOk('mitral-pht')(s) &&
              (s.impressionScore ?? 0) >= 70,
          },
          {
            id: 'impression-hocm',
            title: 'MCHO con SAM: impresión ≥ 70',
            why: 'Integrar hipertrofia septal asimétrica, SAM y envolvente en daga de pico tardío permite distinguir la obstrucción dinámica del TSVI de una estenosis aórtica valvular.',
            caseId: 'hocm-sam',
            viewId: 'plax',
            requires: ['cw-as-vmax'],
            check: (s) => s.caseId === 'hocm-sam' && (s.impressionScore ?? 0) >= 70,
          },
        ],
      },
    ],
  },
];

export function allTasks(): Task[] {
  return CURRICULUM.flatMap((m) => m.lessons.flatMap((l) => l.tasks));
}

/** Whether a task's prerequisites are all among the completed ones. */
export function isUnlocked(t: Task, completed: Readonly<Record<string, unknown>>): boolean {
  return (t.requires ?? []).every((id) => Boolean(completed[id]));
}

/** The first task after `currentId` in curriculum order that is pending and unlocked, wrapping round; null when none is. */
export function nextTask(
  tasks: readonly Task[],
  completed: Readonly<Record<string, unknown>>,
  currentId: string,
): Task | null {
  const i = tasks.findIndex((t) => t.id === currentId);
  const ring = [...tasks.slice(i + 1), ...tasks.slice(0, Math.max(0, i))];
  return ring.find((t) => !completed[t.id] && isUnlocked(t, completed)) ?? null;
}

/**
 * The view guide's line for the task opened from the curriculum: null until that task is done, then the task to open
 * next (null once none is left). A completion changed only `progress`, which nothing on the simulator screen reads, and
 * the guide's target line hides at the moment of success, so a done task went unnoticed (a view task completes at 55-70
 * while the ring turns green only at 75), and the next one was ☰ → Currículo → scroll → «Abrir tarea» away.
 */
export function openedTaskLine(
  openedTaskId: string | null,
  completed: Readonly<Record<string, number>>,
  current?: { openedAt: number; targetViewId: string | null },
): { next: Task | null } | null {
  if (!openedTaskId || !completed[openedTaskId]) return null;
  if (current) {
    // only while it speaks of the target on screen, and of a completion since the task was opened: a preset pressed
    // after it, or a done task opened again to practise, hid the «Objetivo» line for the rest of the session
    const task = allTasks().find((t) => t.id === openedTaskId);
    if ((task?.viewId ?? null) !== current.targetViewId || completed[openedTaskId]! < current.openedAt) return null;
  }
  return { next: nextTask(allTasks(), completed, openedTaskId) };
}

/**
 * Ids of the tasks whose check passes for this snapshot and whose prerequisites are done, the ones already completed or
 * completed in this same pass (decision 260): a task does not complete before the ones it builds on.
 */
export function evaluateTasks(
  s: LearnerSnapshot,
  completed: Readonly<Record<string, unknown>> = {},
): string[] {
  const passed = allTasks().filter((t) => t.check(s));
  const done: Record<string, true> = Object.fromEntries(
    Object.keys(completed)
      .filter((id) => completed[id])
      .map((id) => [id, true]),
  );
  const out: string[] = [];
  for (let changed = true; changed;) {
    changed = false;
    for (const t of passed)
      if (!done[t.id] && isUnlocked(t, done)) {
        done[t.id] = true;
        out.push(t.id);
        changed = true;
      }
  }
  return out;
}
