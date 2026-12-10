"""Decode a completed blind receipt only after confirming its model, prompt and image hashes."""

import hashlib
import json
import math
import sys
from pathlib import Path

root = (
    Path(sys.argv[2]).resolve()
    if len(sys.argv) > 2
    else Path(__file__).resolve().parent
)
reader = sys.argv[1]
model = {"fable": "claude-fable-5-2", "opus": "claude-opus-5-5"}[reader]
receipt = json.loads((root / (reader + "-visual.json")).read_text())
assert (
    not receipt["error"]
    and receipt["modelos_respuesta"] == [model]
    and receipt["esfuerzo"] == "xhigh"
)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


assert sha(root / "visual-pregunta.txt") == receipt["entrada_sha256"]
hashes = {f.name: sha(f) for f in (root / "ciego/visual").glob("*.jpg")}
assert hashes == receipt["imagenes_sha256"] and len(hashes) == 10
payload = receipt["lectura"].strip()
if payload.startswith(chr(96) * 3):
    payload = payload.split("\n", 1)[1].rsplit(chr(96) * 3, 1)[0].strip()
votes = json.loads(payload)
key = {
    r["codigo"]: r
    for r in json.loads((root / "ciego/registro-privado.json").read_text())
}
assert len(votes) == len(key) and {v["codigo"] for v in votes} == set(key)
out = []
for v in votes:
    row = key[v["codigo"]]
    preferred = v["preferencia_realismo"].strip().lower()
    assert preferred in ("a", "b", "equivalentes", "no valorable")
    pts = []
    for i, side in enumerate("AB"):
        pt = v["localizacion" + side]
        if pt is None:
            pts.append(None)
            continue
        assert len(pt) == 2 and all(
            isinstance(n, (int, float)) and 0 <= n <= 100 for n in pt
        )
        pts.append(min((math.dist(pt, q) for q in row["objetivos"][i]), default=None))
    out.append(
        dict(
            **v,
            control=row["control"],
            caso=row["caso"],
            anatomia=row["anatomia"],
            vista=row["vista"],
            orden=row["orden"],
            distancia_porcentaje_del_recuadro=pts,
        )
    )
(root / (reader + "-lectura-descodificada.json")).write_text(
    json.dumps(out, indent=2, ensure_ascii=False) + "\n"
)
print(
    "Se guardaron diez respuestas con la distancia de las marcas y la clave de orden."
)
