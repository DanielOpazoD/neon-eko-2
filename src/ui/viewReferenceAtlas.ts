export type ReferenceEchoId =
  | 'plax'
  | 'psax-pm'
  | 'a4c'
  | 'a2c'
  | 'a3c'
  | 'subcostal-ivc';

export interface ReferenceEchoLegendItem {
  code: string;
  label: string;
}

export interface ReferenceEchoItem {
  id: ReferenceEchoId;
  shortLabel: string;
  title: string;
  windowLabel: string;
  src: string;
  caption: string;
  legend: readonly ReferenceEchoLegendItem[];
  checklist: readonly string[];
}

export interface ResolvedViewReference {
  item: ReferenceEchoItem;
  exactMatch: boolean;
  sourceViewId: string;
}

/**
 * Static clinical reference echocardiograms bundled with the simulator (zero runtime API cost).
 * Used inside «Guía de la vista» (Libre/Guiado only; hidden in Examen) and «Referencias clínicas».
 */
export const VIEW_REFERENCE_GALLERY: readonly ReferenceEchoItem[] = [
  {
    id: 'plax',
    shortLabel: 'PLAX',
    title: 'Paraesternal eje largo (PLAX)',
    windowLabel: '3.º–4.º EIC paraesternal izq. · marca hacia hombro der.',
    src: '/src/assets/images/echo_ref_plax_1796788039283.jpg',
    caption: 'VI longitudinal sin ápex, septo y pared inferolateral paralelos, VM y VA abiertas en plano.',
    legend: [
      { code: 'RV', label: 'Ventrículo derecho (anterior)' },
      { code: 'LV', label: 'Ventrículo izquierdo' },
      { code: 'Ao / AV', label: 'Raíz y válvula aórtica' },
      { code: 'MV', label: 'Válvula mitral' },
      { code: 'LA', label: 'Aurícula izquierda' },
    ],
    checklist: [
      'Septo interventricular y pared posterior en eje horizontal, sin ver el ápex del VI.',
      'Continuidad mitro-aórtica nítida con valvas finas y raíz aórtica a la derecha.',
      'Aorta torácica descendente visible detrás del surco auriculoventricular.',
    ],
  },
  {
    id: 'psax-pm',
    shortLabel: 'PSAX pap.',
    title: 'Paraesternal eje corto (nivel papilares)',
    windowLabel: 'Rotar 90° horario desde PLAX · marca hacia hombro izq.',
    src: '/src/assets/images/echo_ref_psax_1796788040928.jpg',
    caption: 'VI circular centrado con ambos músculos papilares simétricos y VD en semiluna arriba-izquierda.',
    legend: [
      { code: 'VI', label: 'Anillo circular centrado' },
      { code: 'PM / AL', label: 'Papilares a las 4 y 8 horas' },
      { code: 'VD', label: 'Semiluna anterior izquierda' },
    ],
    checklist: [
      'Sección del VI completamente circular (no ovalada por corte oblicuo).',
      'Ambos músculos papilares visibles a las ~4 y ~8 horas proyectados hacia la cavidad.',
      'Espesor parietal uniforme y arco pericárdico brillante posterior.',
    ],
  },
  {
    id: 'a4c',
    shortLabel: 'A4C',
    title: 'Apical 4 cámaras (A4C)',
    windowLabel: 'Choque de punta (5.º EIC LMC) · marca hacia las 3 h',
    src: '/src/assets/images/echo_ref_a4c_1796788042863.jpg',
    caption: 'Ápex arriba, septo vertical en el centro, VI a la derecha y VD triangular a la izquierda.',
    legend: [
      { code: 'LV', label: 'Ventrículo izquierdo (derecha)' },
      { code: 'RV', label: 'Ventrículo derecho (izquierda)' },
      { code: 'LA', label: 'Aurícula izquierda' },
      { code: 'RA', label: 'Aurícula derecha' },
    ],
    checklist: [
      'Ápex del VI en la cima del sector sin acortamiento (geometría en bala, no redondeada).',
      'Septo interventricular recto y vertical sin inclusión de raíz aórtica.',
      'Inserción tricuspídea ligeramente más apical que la mitral en la cruz cardíaca.',
    ],
  },
  {
    id: 'a2c',
    shortLabel: 'A2C',
    title: 'Apical 2 cámaras (A2C)',
    windowLabel: 'Rotar ~60° antihorario desde A4C · sin VD ni aorta',
    src: '/src/assets/images/echo_ref_a2c_1796788043676.jpg',
    caption: 'Solo VI (pared inferior a izquierda, anterior a derecha) y AI unidos por la válvula mitral.',
    legend: [
      { code: 'LV', label: 'Ventrículo izquierdo (inferior izq. / anterior der.)' },
      { code: 'LA', label: 'Aurícula izquierda' },
    ],
    checklist: [
      'Ausencia completa de VD, válvula tricúspide y tracto de salida aórtico.',
      'Pared inferior a la izquierda y pared anterior a la derecha en eje largo real.',
      'Orejuela auricular izquierda insinuada en el borde lateral derecho de la AI.',
    ],
  },
  {
    id: 'a3c',
    shortLabel: 'A3C',
    title: 'Apical 3 cámaras / Eje largo apical (A3C)',
    windowLabel: 'Rotar otros ~60° antihorario desde A2C · marca hacia hombro der.',
    src: '/src/assets/images/echo_ref_a3c_1796788046015.jpg',
    caption: 'VI vertical con TSVI y raíz aórtica hacia abajo-derecha y AI con mitral hacia abajo-izquierda.',
    legend: [
      { code: 'LV', label: 'Ventrículo izquierdo (inferolateral izq. / anteroseptal der.)' },
      { code: 'MV / LA', label: 'Válvula mitral y aurícula izquierda' },
      { code: 'LVOT / AV / Ao', label: 'TSVI, válvula y raíz aórtica' },
    ],
    checklist: [
      'Alineación paralela del TSVI y la válvula aórtica ideal para Doppler espectral.',
      'Pared inferolateral a la izquierda y anteroseptal a la derecha.',
      'Continuidad fibrosa entre valva mitral anterior y raíz aórtica.',
    ],
  },
  {
    id: 'subcostal-ivc',
    shortLabel: 'VCI',
    title: 'Subcostal Vena Cava Inferior (VCI)',
    windowLabel: 'Subxifoidea en supino · marca hacia cefálico (12 h)',
    src: '/src/assets/images/echo_ref_ivc_1796788045196.jpg',
    caption: 'Parénquima hepático arriba y VCI tubular oscura desembocando en la aurícula derecha.',
    legend: [
      { code: 'RA', label: 'Aurícula derecha' },
      { code: 'VCI', label: 'Tubo anecoico inferior hacia AD' },
      { code: 'Hígado', label: 'Ventana acústica anterior homogénea' },
    ],
    checklist: [
      'Unión cavo-auricular derecha visible con claridad y vena suprahepática afluente.',
      'Paredes anterior y posterior de la VCI nítidas a 1–2 cm de la entrada en AD.',
      'Útil para medir diámetro basal y colapso inspiratorio (estimación de PAD).',
    ],
  },
];

const BY_ID: Readonly<Record<ReferenceEchoId, ReferenceEchoItem>> = Object.fromEntries(
  VIEW_REFERENCE_GALLERY.map((item) => [item.id, item]),
) as Record<ReferenceEchoId, ReferenceEchoItem>;

const VIEW_FALLBACK_MAP: Readonly<Record<string, ReferenceEchoId>> = {
  plax: 'plax',
  'psax-pm': 'psax-pm',
  'psax-mv': 'psax-pm',
  'psax-av': 'psax-pm',
  'psax-apex': 'psax-pm',
  a4c: 'a4c',
  a5c: 'a4c',
  'rv-focused': 'a4c',
  a2c: 'a2c',
  a3c: 'a3c',
  'subcostal-ivc': 'subcostal-ivc',
};

/**
 * Resolves the best matching clinical reference echocardiogram for the active target or recognized view.
 * Prioritizes `targetViewId` when the learner selected a goal view, falling back to `bestViewId`.
 */
export function resolveViewReference(
  targetViewId: string | null | undefined,
  bestViewId: string | null | undefined,
): ResolvedViewReference | null {
  const candidates = [targetViewId, bestViewId];
  for (const viewId of candidates) {
    if (!viewId) continue;
    const refId = VIEW_FALLBACK_MAP[viewId];
    if (refId) {
      return {
        item: BY_ID[refId],
        exactMatch: refId === viewId,
        sourceViewId: viewId,
      };
    }
  }
  return null;
}
