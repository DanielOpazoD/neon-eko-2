import { AUTO_MEASURE_SPECS, type AutoMeasureActionId } from '../display/autoMeasureOrchestrator';

const ALIASES: Partial<Record<AutoMeasureActionId, string>> = {
  'plax-all': 'diámetro telesistólico telediastólico VI septo pared posterior aorta',
  'lv-a4c': 'Simpson biplano fracción de eyección ventrículo izquierdo FEVI cuatro cámaras',
  'lv-a2c': 'Simpson biplano fracción de eyección ventrículo izquierdo FEVI dos cámaras',
  'la-a4c': 'LAVI tamaño aurícula izquierda máxima fin de sístole',
  'la-a2c': 'LAVI tamaño aurícula izquierda máxima fin de sístole',
  'ra-area': 'tamaño aurícula derecha volumen auricular',
  'lvot-vti': 'integral velocidad tiempo tracto de salida ventrículo izquierdo doppler pulsado',
  'av-vti': 'válvula aórtica estenosis gradiente medio continuo',
  'ar-pht': 'insuficiencia regurgitación aórtica IAo IA hemipresión PHT Vmáx continuo diastólico',
  'mitral-mean-gradient': 'estenosis mitral presión gradiente hemipresión área valvular AVM',
  'mitral-ea': 'llenado mitral onda E onda A relación E/A',
  'tdi-septal': 'e primo e prima e′ tisular septal',
  'tdi-lateral': 'e primo e prima e′ tisular lateral',
  'rv-2d': 'FAC CAF VD cambio fraccional de área del ventrículo derecho área diastólica sistólica',
  tapse: 'excursión sistólica del anillo tricuspídeo',
  'rv-s-prime': 's primo s prima s′ tisular tricuspídeo',
  'tr-vmax': 'presión pulmonar PSAP PSVD insuficiencia regurgitación tricuspídea',
  'rvot-at': 'tiempo de aceleración pulmonar tracto de salida ventrículo derecho TSVD',
  'ivc-full': 'vena cava inferior presión auricular derecha colapso',
};

function normalize(text: string): string {
  return text.toLowerCase().normalize('NFD').replace(/\p{Diacritic}/gu, '').replace(/['’‘`]/g, '′');
}

const index = Object.values(AUTO_MEASURE_SPECS).map((spec) => ({
  id: spec.id,
  text: normalize([spec.label, spec.shortLabel, spec.modalityBadge, spec.tip, ALIASES[spec.id]].join(' ')),
}));

export function matchingAutoMeasurements(query: string): AutoMeasureActionId[] {
  const terms = normalize(query).trim().split(/\s+/);
  return index.filter(({ text }) => terms.every((term) => text.includes(term))).map(({ id }) => id);
}
