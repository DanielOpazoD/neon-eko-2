"""Round marks must survive reloads without changing a blind vote or its seal."""
import base64
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from marcas import change_mark, image_data, list_marks, store_image
from registro import connect, register, view, vote


class ReviewMarksTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.db = connect(self.home)
        self.addCleanup(self.db.close)
        track = {"caso": "sano", "modelo": "rodero", "detalle": "detalle.mp4", "original": "original.mp4",
                 "etapas": [{"frames": 2, "ids": [35, 36]}, {"frames": 2, "ids": [75, 76]}]}
        media = self.home / "medios" / "r1"
        media.mkdir(parents=True)
        names = [track["detalle"], track["original"]]
        for name in names:
            (media / name).write_bytes(b"cine")
        self.seal = register(self.db, self.home, {"id": "r1", "tracks": [track]}, {
            "opciones": {k: {"mecanismo": "privado-" + k} for k in "ABC"}, "prediccion": {"letra": "A"},
            "medios": {name: hashlib.sha256(b"cine").hexdigest() for name in names}})
        self.stroke = dict(accion="trazar", uid=str(uuid4()), caso="sano", modelo="rodero", vista="detalle",
                           etapa=1, cuadro=2, variante="B", color="azul", puntos=[[0,.2],[1,1]])

    def test_retry_and_reopen_at_exact_native_frame_without_voting(self):
        change_mark(self.db, "r1", self.stroke)
        change_mark(self.db, "r1", self.stroke)
        with self.assertRaises(FileExistsError):
            change_mark(self.db, "r1", {**self.stroke, "color": "rojo"})
        response = change_mark(self.db, "r1", {"accion":"comentar","uid":self.stroke["uid"],"comentario":"Borde esperado"})
        self.assertEqual(response["uid"], self.stroke["uid"])
        fresh = connect(self.home)
        self.addCleanup(fresh.close)
        marks = list_marks(fresh, "r1")["marcas"]
        self.assertEqual(len(marks), 1)
        self.assertEqual((marks[0]["cuadroFuente"],marks[0]["cuadroCine"],marks[0]["variante"]), (76,4,"B"))
        self.assertEqual(marks[0]["comentario"], "Borde esperado")
        self.assertNotIn("privado-", json.dumps(marks))
        self.assertIsNone(view(fresh, "r1")["resultado"])
        self.assertEqual(view(fresh, "r1")["sello"], self.seal)
        vote(fresh, "r1", "B", "")
        change_mark(fresh, "r1", {"uid": self.stroke["uid"], "accion": "borrar"})
        change_mark(fresh, "r1", {"uid": self.stroke["uid"], "accion": "borrar"})
        self.assertEqual(list_marks(fresh, "r1")["marcas"], [])
        self.assertEqual(view(fresh, "r1")["resultado"]["eleccion"], "B")

    def test_unknown_frame_column_and_nonfinite_points_are_rejected(self):
        for changes in ({"cuadro":0},{"cuadro":3},{"etapa":True},{"vista":"sector"},
                        {"variante":"todas"},{"vista":"original"},{"puntos":[[float("nan"),0]]},
                        {"puntos":[[1.1,0]]},{"puntos":[]},{"color":"inexistente"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                change_mark(self.db, "r1", {**self.stroke, **changes})
        change_mark(self.db, "r1", {**self.stroke,"vista":"original","variante":"original"})

    def test_uploaded_image_keeps_its_own_coordinates_and_identity(self):
        png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jh1sAAAAASUVORK5CYII=")
        im = store_image(self.db, "r1", "captura.png", png)
        self.assertEqual(im, store_image(self.db, "r1", "captura.png", png))
        self.assertEqual(image_data(self.db, "r1", im["uid"]), png)
        change_mark(self.db, "r1", {**self.stroke,"vista":"imagen","imagen":im["uid"]})
        mark = list_marks(self.db, "r1")["marcas"][0]
        self.assertEqual(mark["variante"], "imagen")
        self.assertNotIn("cuadro", mark)
        with self.assertRaises(ValueError):
            change_mark(self.db, "r1", {**self.stroke,"vista":"imagen","imagen":"otra"})
