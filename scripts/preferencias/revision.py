#!/usr/bin/env python3
"""Servidor local y registro de elecciones de EKO-OPENAI. Solo usa la biblioteca estándar."""

import argparse
from contextlib import closing
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import parse_qs, urlsplit

from marcas import MAX_PNG, change_mark, image_data, list_marks, store_image
from registro import (
    CHOICES,
    FILE,
    IDENTIFIER,
    connect,
    export_memory,
    packed,
    receipt,
    register,
    view,
    vote,
)

HERE = Path(__file__).resolve().parent
DEFAULT_HOME = HERE.parents[1] / ".eko-revision-visual"


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, mime="application/json; charset=utf-8", headers=None):
        if not isinstance(body, bytes):
            body = packed(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob:; object-src 'none'; frame-ancestors 'none'",
        )
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def valid_host(self):
        if self.headers.get("Host") != self.server.authority:
            self.send(403, {"error": "Origen local requerido"})
            return False
        return True

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self.valid_host():
            return
        request = urlsplit(self.path)
        files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/revision.js": ("revision.js", "text/javascript; charset=utf-8"),
            "/marcas.js": ("marcas.js", "text/javascript; charset=utf-8"),
            "/revision.css": ("revision.css", "text/css; charset=utf-8"),
        }
        try:
            if request.path in files:
                name, mime = files[request.path]
                self.send(200, (HERE / name).read_bytes(), mime)
                return
            with closing(connect(self.server.home)) as db:
                if request.path in ("/api/marcas", "/api/imagen"):
                    query = parse_qs(request.query)
                    rid = query.get("id", [None])[0]
                    if request.path == "/api/marcas":
                        self.send(200, list_marks(db, rid))
                    else:
                        self.send(200, image_data(db, rid, query.get("uid", [None])[0]), "image/png")
                    return
                if request.path == "/api/ronda":
                    self.send(
                        200, view(db, parse_qs(request.query).get("id", [None])[0])
                    )
                    return
                parts = request.path.strip("/").split("/")
                if (
                    len(parts) == 3
                    and parts[:2] == ["api", "recibo"]
                    and IDENTIFIER.fullmatch(parts[2])
                ):
                    self.send(
                        200,
                        receipt(db, parts[2]),
                        headers={
                            "Content-Disposition": "attachment; filename=recibo.json"
                        },
                    )
                    return
                if (
                    len(parts) == 3
                    and parts[0] == "medios"
                    and IDENTIFIER.fullmatch(parts[1])
                    and FILE.fullmatch(parts[2])
                ):
                    track_data = view(db, parts[1])
                    if any(
                        parts[2]
                        in (
                            t["sector"],
                            t["detalle"],
                            t.get("forma"),
                            t.get("original"),
                        )
                        for t in track_data["tracks"]
                    ):
                        self.video(self.server.home.joinpath(*parts))
                        return
            self.send(404, {"error": "Recurso desconocido"})
        except (LookupError, FileNotFoundError):
            self.send(404, {"error": "Recurso no disponible"})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def video(self, path):
        with path.open("rb") as file:
            size = path.stat().st_size
            first, last, code = 0, size - 1, HTTPStatus.OK
            requested = self.headers.get("Range")
            if requested:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                if match and any(match.groups()):
                    start, end = match.groups()
                    if start:
                        first = int(start)
                        last = min(int(end), last) if end else last
                    else:
                        first = max(0, size - int(end))
                if not match or not any(match.groups()) or first > last:
                    self.send(416, b"", headers={"Content-Range": f"bytes */{size}"})
                    return
                code = HTTPStatus.PARTIAL_CONTENT
            self.send_response(code)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(last - first + 1))
            if requested:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            file.seek(first)
            remaining = last - first + 1
            while remaining:
                chunk = file.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_POST(self):
        if not self.valid_host():
            return
        request = urlsplit(self.path)
        if request.path not in ("/api/eleccion", "/api/marcas", "/api/imagen"):
            self.send(404, {"error": "Acción desconocida"})
            return
        if (
            self.headers.get("Origin") != "http://" + self.server.authority
            or self.headers.get_content_type() != ("image/png" if request.path == "/api/imagen" else "application/json")
        ):
            self.send(403, {"error": "Guarda los cambios desde el visor local"})
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            limit = {"/api/imagen": MAX_PNG, "/api/marcas": 131072, "/api/eleccion": 8192}[request.path]
            if not 0 < size <= limit:
                raise ValueError("Formulario de tamaño inválido")
            if request.path == "/api/imagen":
                query = parse_qs(request.query)
                with closing(connect(self.server.home)) as db:
                    result = store_image(db, query.get("id", [None])[0], query.get("nombre", [None])[0], self.rfile.read(size))
                self.send(200, result)
                return
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict) or not isinstance(data.get("id"), str):
                raise ValueError("Formulario incompleto")
            ctx = data.get("contexto")
            if ctx is not None and not isinstance(ctx, dict):
                raise ValueError("Contexto inválido")
            with closing(connect(self.server.home)) as db:
                if request.path == "/api/marcas":
                    self.send(200, change_mark(db, data["id"], data))
                    return
                vote(db, data["id"], data.get("eleccion"), data.get("motivo", ""), ctx)
                export_memory(db, self.server.home)
                self.send(200, view(db, data["id"]))
        except FileExistsError as err:
            self.send(409, {"error": str(err)})
        except (ValueError, TypeError, KeyError, LookupError) as err:
            self.send(400, {"error": str(err)})
        except sqlite3.OperationalError:
            self.send(
                503, {"error": "Registro ocupado. Vuelve a intentar guardar."}
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=DEFAULT_HOME)
    sub = parser.add_subparsers(dest="accion", required=True)
    serve = sub.add_parser("servir")
    serve.add_argument("--puerto", type=int, default=43724)
    seal = sub.add_parser("sellar")
    seal.add_argument("publica", type=Path)
    seal.add_argument("privada", type=Path)
    choose = sub.add_parser("elegir")
    choose.add_argument("ronda")
    choose.add_argument("eleccion", choices=CHOICES)
    choose.add_argument("--motivo", default="")
    sub.add_parser("memoria")
    marks = sub.add_parser("marcas", help="Lee los trazos y comentarios de una ronda")
    marks.add_argument("ronda")
    args = parser.parse_args()
    home = args.datos.resolve()
    with closing(connect(home)) as db:
        if args.accion == "marcas":
            print(json.dumps(list_marks(db, args.ronda), ensure_ascii=False, indent=2))
            return
        if args.accion == "sellar":
            print(
                register(
                    db,
                    home,
                    json.loads(args.publica.read_text()),
                    json.loads(args.privada.read_text()),
                )
            )
        if args.accion == "elegir":
            vote(db, args.ronda, args.eleccion, args.motivo)
        export_memory(db, home)
        if args.accion == "memoria":
            print((home / "memoria.md").read_text())
    if args.accion == "servir":
        server = ThreadingHTTPServer(("127.0.0.1", args.puerto), Handler)
        server.home = home
        server.authority = "127.0.0.1:" + str(server.server_port)
        print("http://" + server.authority + "/", flush=True)
        try:
            server.serve_forever()
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
