"""Local, append-only record of blinded predictions and first preferences."""

import hashlib
import json
import os
from datetime import datetime, timezone
import re
import secrets
import sqlite3
import tempfile

LETTERS = ("A", "B", "C")
CHOICES = (*LETTERS, "empate", "ninguna")
IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
FILE = re.compile(r"[a-z0-9][a-z0-9-]{0,119}\.mp4")
SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS rounds(
 id TEXT PRIMARY KEY, payload TEXT NOT NULL, digest TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS votes(
 round_id TEXT PRIMARY KEY REFERENCES rounds(id), choice TEXT NOT NULL
 CHECK(choice IN ('A','B','C','empate','ninguna')),
 reason TEXT NOT NULL, context TEXT NOT NULL, recorded TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS still_images(
 round_id TEXT NOT NULL REFERENCES rounds(id), uid TEXT NOT NULL, name TEXT NOT NULL,
 png BLOB NOT NULL, PRIMARY KEY(round_id,uid));
CREATE TABLE IF NOT EXISTS marks(
 round_id TEXT NOT NULL REFERENCES rounds(id), uid TEXT NOT NULL, drawing TEXT NOT NULL,
 comment TEXT NOT NULL DEFAULT '', created TEXT NOT NULL, PRIMARY KEY(round_id,uid));
CREATE TRIGGER IF NOT EXISTS keep_round BEFORE UPDATE ON rounds BEGIN SELECT RAISE(ABORT,'ronda sellada'); END;
CREATE TRIGGER IF NOT EXISTS keep_round_delete BEFORE DELETE ON rounds BEGIN SELECT RAISE(ABORT,'ronda sellada'); END;
CREATE TRIGGER IF NOT EXISTS keep_vote BEFORE UPDATE ON votes BEGIN SELECT RAISE(ABORT,'primo voto registrado'); END;
CREATE TRIGGER IF NOT EXISTS keep_vote_delete BEFORE DELETE ON votes BEGIN SELECT RAISE(ABORT,'voto registrado'); END;
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def packed(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def connect(home):
    home.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(home / "preferencias.sqlite3", timeout=15)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


def unpack(row):
    if row is None:
        raise LookupError("Ronda desconocida")
    raw = row["payload"]
    if digest(raw.encode()) != row["digest"]:
        raise ValueError("El contenido no coincide con el sello")
    return json.loads(raw)


def register(db, home, public, private):
    rid = public["id"]
    if not IDENTIFIER.fullmatch(rid) or set(private["opciones"]) != set(LETTERS):
        raise ValueError("Identificador u opciones inválidas")
    mechanisms = [private["opciones"][key]["mecanismo"] for key in LETTERS]
    if len(set(mechanisms)) != 3 or private["prediccion"]["letra"] not in LETTERS:
        raise ValueError("Faltan tres mecanismos distintos o la apuesta previa")
    tracks = public["tracks"]
    names = [
        t[k]
        for t in tracks
        for k in ("detalle", "sector", "forma", "original")
        if k in t
    ]
    if (
        not tracks
        or len(set((t["caso"], t["modelo"]) for t in tracks)) != len(tracks)
        or len(set(names)) != len(names)
        or set(names) != set(private["medios"])
    ):
        raise ValueError("Manifiesto de cines incompleto")
    for name in names:
        if (
            not FILE.fullmatch(name)
            or digest((home / "medios" / rid / name).read_bytes())
            != private["medios"][name]
        ):
            raise ValueError("El cine no corresponde al manifiesto")
    with db:
        db.execute("BEGIN IMMEDIATE")
        parent = public.get("continua")
        if parent is not None:
            latest = db.execute("SELECT id FROM rounds ORDER BY rowid DESC LIMIT 1").fetchone()
            if latest is None or latest["id"] != parent:
                raise ValueError("La continuación debe identificar la última ronda registrada")
        elif db.execute(
            "SELECT 1 FROM rounds LEFT JOIN votes ON votes.round_id=rounds.id WHERE votes.round_id IS NULL"
        ).fetchone():
            raise ValueError("Hay una elección pendiente")
        payload = packed(
            {
                "publica": public,
                "privada": private,
                "sal": secrets.token_hex(32),
                "sellada": now(),
            }
        )
        commitment = digest(payload.encode())
        db.execute("INSERT INTO rounds VALUES(?,?,?)", (rid, payload, commitment))
    return commitment


def history(db):
    return db.execute("""SELECT r.*, v.choice, v.reason, v.context, v.recorded
                         FROM rounds r LEFT JOIN votes v ON r.id=v.round_id ORDER BY r.rowid""").fetchall()


def score(rows):
    decided = [r for r in rows if r["choice"] is not None]
    hits = sum(
        r["choice"] == unpack(r)["privada"]["prediccion"]["letra"] for r in decided
    )
    with_letter = sum(r["choice"] in LETTERS for r in decided)
    return {
        "aciertos": hits,
        "votadas": len(decided),
        "con_letra": with_letter,
        "empates": sum(r["choice"] == "empate" for r in decided),
        "ninguna": sum(r["choice"] == "ninguna" for r in decided),
        "pendientes": len(rows) - len(decided),
    }


def view(db, rid=None):
    rows = history(db)
    if not rows:
        raise LookupError("Todavía no hay rondas")
    row = rows[-1] if rid is None else next((r for r in rows if r["id"] == rid), None)
    data = unpack(row)
    result = {
        **data["publica"],
        "sello": row["digest"],
        "sellada": data["sellada"],
        "marcador": score(rows),
        "resultado": None,
    }
    if row["choice"] is not None:
        private = data["privada"]
        result["resultado"] = {
            "eleccion": row["choice"],
            "motivo": row["reason"],
            "contexto": json.loads(row["context"]),
            "prediccion": private["prediccion"],
            "opciones": private["opciones"],
            "lector": private.get("lector"),
        }
    return result


def receipt(db, rid):
    row = db.execute(
        """SELECT r.* FROM rounds r JOIN votes v ON v.round_id=r.id WHERE r.id=?""",
        (rid,),
    ).fetchone()
    unpack(row)
    return row["payload"].encode()


def vote(db, rid, choice, reason, context=None):
    if choice not in CHOICES or not isinstance(reason, str) or len(reason) > 1200:
        raise ValueError(
            "Elige A, B, C, empate o ninguna y un motivo de hasta 1.200 caracteres"
        )
    reason = reason.strip()
    with db:
        db.execute("BEGIN IMMEDIATE")
        public = unpack(
            db.execute("SELECT * FROM rounds WHERE id=?", (rid,)).fetchone()
        )["publica"]
        if context is not None:
            known = any(
                t["caso"] == context.get("caso")
                and t["modelo"] == context.get("modelo")
                for t in public["tracks"]
            )
            if (
                not known
                or context.get("etapa") not in (0, 1, 2, 3)
                or context.get("vista")
                not in ("detalle", "sector", "forma", "original")
            ):
                raise ValueError("Contexto de lectura desconocido")
        previous = db.execute("SELECT * FROM votes WHERE round_id=?", (rid,)).fetchone()
        if previous:
            if (previous["choice"], previous["reason"]) == (choice, reason):
                return
            raise FileExistsError("Esta ronda ya tiene una elección registrada")
        db.execute(
            "INSERT INTO votes VALUES(?,?,?,?,?)",
            (rid, choice, reason, packed(context), now()),
        )


def export_memory(db, home):
    # Serialize concurrent readers writing the snapshot. SQLite is the source of truth.
    with db:
        db.execute("BEGIN IMMEDIATE")
        rows = history(db)
        totals = score(rows)
        lines = [
            "# Memoria de preferencias visuales de EKO-OPENAI",
            "",
            f"Aciertos: {totals['aciertos']} de {totals['votadas']} rondas votadas. Pendientes: {totals['pendientes']}.",
            "",
            "## Observaciones previas a las rondas",
            "",
        ]
        previous = home / "antecedentes.md"
        lines.append(
            previous.read_text().strip()
            if previous.exists()
            else "Sin observaciones previas registradas."
        )
        lines.extend(["", "## Elecciones prospectivas", ""])
        for row in rows:
            data = unpack(row)
            private = data["privada"]
            lines.extend([f"### {row['id']} · {data['publica']['titulo']}", ""])
            if row["choice"] is None:
                lines.extend(["Elección pendiente. Sello SHA-256 " + row["digest"], ""])
                continue
            prediction = private["prediccion"]["letra"]
            choice = row["choice"]
            lines.extend(
                [
                    f"Elección: {choice}. Pronóstico: {prediction}. Fecha UTC: {row['recorded']}.",
                    f"Contexto registrado: {row['context']}.",
                    f"Motivo del revisor: {row['reason'] or 'No indicado.'}",
                ]
            )
            if choice in LETTERS:
                option = private["opciones"][choice]
                lines.append(
                    "Hipótesis para otra ronda de esta estructura: "
                    + option["mecanismo"]
                    + ". "
                    + option["descripcion"]
                )
            else:
                lines.append(
                    "Esta ronda no aporta una regla de preferencia direccional."
                )
            lines.append("")
        with tempfile.NamedTemporaryFile(
            mode="w", dir=home, delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write("\n".join(lines) + "\n")
        os.replace(tmp.name, home / "memoria.md")
