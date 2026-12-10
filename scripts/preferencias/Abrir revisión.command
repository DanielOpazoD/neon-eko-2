#!/bin/zsh
set -eu
carpeta=${0:A:h}
raiz=${carpeta:h:h}
datos="$raiz/.eko-revision-visual"
url=http://127.0.0.1:43724
if [[ ! -s "$datos/preferencias.sqlite3" ]]; then
  echo "Esta copia aún no tiene una ronda sellada."
  exit 1
fi
disponible() {
  curl --noproxy '*' -fsS "$url/api/ronda" 2>/dev/null | python3 -c 'import json,sys; a=json.load(sys.stdin); assert len(a["sello"]) == 64' 2>/dev/null
}
if ! disponible; then
  nohup env PYTHONDONTWRITEBYTECODE=1 python3 "$carpeta/revision.py" --datos "$datos" servir >"$datos/servidor.log" 2>&1 </dev/null &!
  for i in {1..45}; do
    if disponible; then break; fi
    sleep 0.2
  done
fi
if ! disponible; then
  echo "No se pudo iniciar la revisión. Consulta $datos/servidor.log"
  exit 1
fi
open "$url/"
