import concurrent.futures
from contextlib import closing
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from registro import connect, digest, export_memory, receipt, register, view, vote


class BlindRoundTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.db = connect(self.home)
        self.addCleanup(self.db.close)

    def new(self, rid="r001", predicted="B", parent=None):
        path = self.home / "medios" / rid
        path.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name in ["ejemplo-detalle.mp4", "ejemplo-sector.mp4"]:
            data = (rid + "/" + name).encode()
            (path / name).write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        public = {
            "id": rid,
            "titulo": "Pared",
            "tracks": [
                {
                    "caso": "sano",
                    "modelo": "analytic",
                    "detalle": "ejemplo-detalle.mp4",
                    "sector": "ejemplo-sector.mp4",
                }
            ],
        }
        if parent is not None:
            public["continua"] = parent
        private = {
            "opciones": {
                x: {"mecanismo": x + "-interno", "descripcion": "algoritmo"}
                for x in "ABC"
            },
            "prediccion": {"letra": predicted, "motivo": "Secreto previo"},
            "medios": hashes,
        }
        return register(self.db, self.home, public, private)

    def test_pending_has_no_key_and_reveals_the_exact_original_after_vote(self):
        stamp = self.new()
        data = view(self.db)
        self.assertEqual(data["marcador"]["votadas"], 0)
        self.assertIsNone(data["resultado"])
        self.assertNotIn("interno", json.dumps(data))
        self.assertNotIn("Secreto previo", json.dumps(data))
        with self.assertRaises(LookupError):
            receipt(self.db, "r001")
        with self.assertRaises(ValueError):
            self.new("r002")
        vote(self.db, "r001", "B", "borde lateral")
        vote(self.db, "r001", "B", "borde lateral")
        with self.assertRaises(FileExistsError):
            vote(self.db, "r001", "A", "otro voto")
        self.assertEqual(digest(receipt(self.db, "r001")), stamp)
        export_memory(self.db, self.home)
        with closing(connect(self.home)) as fresh:
            self.assertEqual(view(fresh)["marcador"]["aciertos"], 1)
        self.assertIn("borde lateral", (self.home / "memoria.md").read_text())

    def test_follow_up_preserves_two_blind_ballots_and_scores_only_real_votes(self):
        first = self.new()
        with self.assertRaises(ValueError):
            self.new("r002", parent="desconocida")
        second = self.new("r002", parent="r001")
        with self.assertRaises(ValueError):
            self.new("r003", parent="r001")
        for rid in ("r001", "r002"):
            self.assertIsNone(view(self.db, rid)["resultado"])
            with self.assertRaises(LookupError):
                receipt(self.db, rid)
        self.assertEqual(view(self.db)["marcador"]["pendientes"], 2)
        vote(self.db, "r002", "B", "curva continua")
        self.assertIsNone(view(self.db, "r001")["resultado"])
        vote(self.db, "r001", "A", "")
        self.assertEqual(view(self.db)["marcador"]["aciertos"], 1)
        self.assertEqual(view(self.db)["marcador"]["votadas"], 2)
        self.assertEqual(digest(receipt(self.db, "r001")), first)
        self.assertEqual(digest(receipt(self.db, "r002")), second)

    def test_score_includes_ties_and_rejections_once_and_excludes_pending(self):
        for n, choice in enumerate(["B", "A", "empate", "ninguna", None], 1):
            rid = f"r{n:03d}"
            self.new(rid)
            if choice:
                vote(self.db, rid, choice, "")
        self.assertEqual(
            view(self.db)["marcador"],
            dict(
                aciertos=1, votadas=4, con_letra=2, empates=1, ninguna=1, pendientes=1
            ),
        )

    def test_two_tabs_cannot_score_twice(self):
        self.new()

        def try_vote(choice):
            with closing(connect(self.home)) as db:
                try:
                    vote(db, "r001", choice, "")
                    return True
                except FileExistsError:
                    return False

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            self.assertEqual(sum(pool.map(try_vote, ["A", "B"])), 1)
        self.assertEqual(view(self.db)["marcador"]["votadas"], 1)

    def test_invalid_camera_context_cannot_be_recorded(self):
        self.new()
        with self.assertRaises(ValueError):
            vote(self.db, "r001", "A", "", {"caso": "inexistente"})
        self.assertIsNone(view(self.db)["resultado"])


if __name__ == "__main__":
    unittest.main()
