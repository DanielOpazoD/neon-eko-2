export const statuses = ['Interpretable', 'No interpretable', 'No obtenida'];
export const choices = ['A', 'B', 'Sin diferencia apreciable', 'No valorable'];
export const caseFields = ['apertura', 'segundos_exploracion', 'adquisicion_pw', 'pw_vmax_m_s', 'pw_vti_cm',
  'adquisicion_cw', 'cw_vmax_m_s', 'cw_vti_cm', 'cw_gradiente_medio_mmHg', 'interpretacion',
  'realismo_envolvente_1_a_5', 'realismo_fondo_1_a_5', 'realismo_desalineacion_1_a_5', 'comentario'];
export const pairFields = ['preferencia', 'comentario'];
export const columns = ['edicion', 'lector', 'bloque', 'orden', 'codigo', 'modalidad', 'estado',
  ...caseFields, 'preferencia'];

export function csv(rows) {
  const cell = (value) => {
    let s = String(value ?? '');
    if (/^[\s]*[=+@-]/.test(s) || /^[\t\r]/.test(s)) s = "'" + s;
    return '"' + s.replaceAll('"', '""') + '"';
  };
  return '\uFEFF' + rows.map((r) => r.map(cell).join(',')).join('\r\n') + '\r\n';
}

export function responseSheet(study, answers = {}) {
  const rows = [columns];
  for (const [block, items] of [['exploracion', study.cases], ['comparacion', study.pairs]]) {
    items.forEach((item, index) => {
      const answer = answers[item.code] || {};
      const record = { edicion: study.edition, lector: study.reader, bloque: block, orden: index + 1,
        codigo: item.code, modalidad: item.mode?.toUpperCase() || 'PW y CW',
        estado: answer.complete ? 'Completada' : 'Pendiente' };
      for (const field of block === 'exploracion' ? caseFields : pairFields) record[field] = answer[field] ?? '';
      rows.push(columns.map((column) => record[column]));
    });
  }
  return csv(rows);
}
