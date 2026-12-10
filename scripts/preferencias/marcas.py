"""Marks use coordinates within a single image or blind column, in drawing order."""
import hashlib
import json
import math
import re
import struct

from registro import LETTERS, now, packed, unpack

COLORS = ("rojo", "azul", "verde", "amarillo")
MAX_PNG = 16 * 1024 * 1024
MARK_ID = re.compile(r"[a-f0-9-]{36}")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def public_round(db, rid):
    return unpack(db.execute("SELECT * FROM rounds WHERE id=?", (rid,)).fetchone())["publica"]


def list_marks(db, rid):
    public_round(db, rid)
    photos = db.execute("SELECT uid,name AS nombre FROM still_images WHERE round_id=? ORDER BY rowid", (rid,))
    rows = db.execute("SELECT * FROM marks WHERE round_id=? ORDER BY rowid", (rid,))
    return {
        "imagenes": [dict(row) for row in photos],
        "marcas": [{**json.loads(row["drawing"]), "uid": row["uid"], "comentario": row["comment"],
                    "creada": row["created"]} for row in rows],
    }


def store_image(db, rid, name, png):
    public_round(db, rid)
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 200:
        raise ValueError("Nombre de imagen inválido")
    if len(png) > MAX_PNG or len(png) < 45 or not png.startswith(PNG_MAGIC + b"\x00\x00\x00\rIHDR"):
        raise ValueError("La captura debe ser un PNG de hasta 16 MiB")
    width, height = struct.unpack(">II", png[16:24])
    if not 1 <= width <= 8192 or not 1 <= height <= 8192 or width * height > 16_000_000:
        raise ValueError("Dimensiones de imagen fuera del límite")
    uid = hashlib.sha256(png).hexdigest()
    with db:
        db.execute("INSERT OR IGNORE INTO still_images VALUES(?,?,?,?)", (rid, uid, name.strip(), png))
    return dict(db.execute("SELECT uid,name AS nombre FROM still_images WHERE round_id=? AND uid=?", (rid, uid)).fetchone())


def image_data(db, rid, uid):
    row = db.execute("SELECT png FROM still_images WHERE round_id=? AND uid=?", (rid, uid)).fetchone()
    if not row:
        raise LookupError("Imagen desconocida")
    return row[0]


def source_context(db, rid, entry):
    public = public_round(db, rid)
    if entry.get("vista") == "imagen":
        uid = entry.get("imagen")
        if not isinstance(uid, str) or not db.execute(
            "SELECT 1 FROM still_images WHERE round_id=? AND uid=?", (rid, uid)
        ).fetchone():
            raise ValueError("Imagen desconocida en esta ronda")
        return {"vista": "imagen", "imagen": uid, "variante": "imagen"}
    track = next((t for t in public["tracks"] if (t["caso"], t["modelo"]) ==
                  (entry.get("caso"), entry.get("modelo"))), None)
    mode, column = entry.get("vista"), entry.get("variante")
    if not track or mode not in ("detalle", "forma", "sector", "original") or not track.get(mode):
        raise ValueError("Encuadre desconocido")
    if column not in (("original",) if mode == "original" else LETTERS):
        raise ValueError("Columna ajena al encuadre")
    stage, frame = entry.get("etapa"), entry.get("cuadro")
    stages = track.get("etapas", [])
    if type(stage) is not int or not 0 <= stage < len(stages):
        raise ValueError("Posición de sonda inválida")
    beat = stages[stage]
    if type(frame) is not int or not 1 <= frame <= beat["frames"]:
        raise ValueError("Cuadro fuera del latido")
    ids = beat.get("ids")
    return {"caso": track["caso"], "modelo": track["modelo"], "etapa": stage, "cuadro": frame,
            "vista": mode, "variante": column, "archivo": track[mode],
            "cuadroFuente": ids[frame - 1] if ids else None,
            "cuadroCine": sum(s["frames"] for s in stages[:stage]) + frame}


def change_mark(db, rid, data):
    uid, action = data.get("uid"), data.get("accion")
    if not isinstance(uid, str) or not MARK_ID.fullmatch(uid):
        raise ValueError("Identificador de trazo inválido")
    with db:
        db.execute("BEGIN IMMEDIATE")
        if action == "trazar":
            context = source_context(db, rid, data)
            color, points = data.get("color"), data.get("puntos")
            if color not in COLORS or not isinstance(points, list) or not 1 <= len(points) <= 2048:
                raise ValueError("Trazo inválido")
            if not all(isinstance(p, list) and len(p) == 2 and all(
                type(v) in (float, int) and 0 <= v <= 1 and math.isfinite(v) for v in p
            ) for p in points):
                raise ValueError("Coordenadas fuera de la imagen")
            drawing = packed({**context, "color": color, "puntos": points})
            existing = db.execute("SELECT drawing FROM marks WHERE round_id=? AND uid=?", (rid, uid)).fetchone()
            if existing and existing[0] != drawing:
                raise FileExistsError("Este identificador pertenece a otro trazo")
            if not existing:
                db.execute("INSERT INTO marks(round_id,uid,drawing,created) VALUES(?,?,?,?)", (rid, uid, drawing, now()))
            return {**context, "uid": uid}
        public_round(db, rid)
        if action == "borrar":
            db.execute("DELETE FROM marks WHERE round_id=? AND uid=?", (rid, uid))
        elif action == "comentar":
            note = data.get("comentario")
            if not isinstance(note, str) or len(note) > 1200:
                raise ValueError("El comentario admite hasta 1.200 caracteres")
            if not db.execute("UPDATE marks SET comment=? WHERE round_id=? AND uid=?", (note, rid, uid)).rowcount:
                raise LookupError("Trazo desconocido")
        else:
            raise ValueError("Acción de dibujo desconocida")
        return {"uid": uid}
