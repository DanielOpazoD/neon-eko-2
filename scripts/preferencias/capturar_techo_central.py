"""Replay the elected reference and the three trial septal-roof volumes on the clinical console."""

import argparse
import json
import os
from pathlib import Path
import shutil

from capturar_ai import execute
from capturar_esquina import HERE, ROOT, TABLE, RECIPE as PREVIOUS
from consolas_esquina import build
from esquina_septal import generate as previous_round
from techo_central import FORMS, generate

REVISION = "85ec36a5fee7181d2717eac56d6d20b823c46623"
RECIPE = ROOT / "docs/validacion/preferencias-visuales/techo-centrado"


def capture(out, native, order=None):
    out.mkdir(parents=True, exist_ok=False)
    src = out / "consola"
    execute(["git", "worktree", "add", "--detach", str(src), REVISION], ROOT)
    (src / "node_modules").symlink_to(ROOT / "node_modules", target_is_directory=True)
    controls = json.loads((PREVIOUS / "sondas.json").read_text())
    for case, models in controls.items():
        for model, probe in models.items():
            folder = out / "sondas" / case / model / "a4c"
            folder.mkdir(parents=True)
            (folder / "captura.json").write_text(json.dumps({"ctrl": probe}))
    env = dict(
        os.environ,
        EKO_REPLAY_CINE=str(out / "sondas"),
        EKO_CINE_CONSOLE_PRESET="1",
        EKO_CINE_DEPTH_CM="20",
        EKO_CINE_GAIN_DB="0",
        EKO_CINE_QUALITY="high",
    )

    def record(name):
        execute(
            [
                "node",
                "scripts/captureAtrialMorphology.mjs",
                str(out / "cines" / name),
                str(src),
                ",".join(controls),
                "rodero,analytic",
                "rv-wall",
                "a4c",
            ],
            src,
            env,
        )

    if native is None:
        record("clinica")
        native = out / "nativos"
        table = (src / TABLE).read_bytes()
        (src / TABLE).write_text("{}\n")
        try:
            execute(
                [
                    "node",
                    "--import",
                    str(src / "node_modules/tsx/dist/loader.mjs"),
                    str(HERE / "exportar_ai.mjs"),
                    str(src),
                    str(out / "cines/clinica"),
                    str(native),
                ],
                src,
                {**env, "TSX_TSCONFIG_PATH": str(src / "tsconfig.json")},
            )
        finally:
            (src / TABLE).write_bytes(table)
    previous_round(native, src / TABLE, out / "referencia")
    selected = out / "referencia/codo.json"
    shutil.copyfile(selected, src / TABLE)
    execute(["git", "apply", str(PREVIOUS / "material-comun.patch")], src)
    record("original")
    generate(native, selected, out / "superficies")
    execute(["git", "apply", str(RECIPE / "manga-y-material.patch")], src)
    for name in FORMS:
        shutil.copyfile(out / "superficies" / (name + ".json"), src / TABLE)
        record(name)
    if order:
        build(
            src,
            out / "cines/original",
            out / "superficies",
            json.loads(order.read_text()),
            out / "interactivo",
            "/techo-auricular-centro/consola",
            frame_id=19,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("salida", type=Path)
    cli.add_argument("--volumenes", type=Path)
    cli.add_argument(
        "--orden",
        type=Path,
        help="Clave local para construir las tres consolas interactivas",
    )
    args = cli.parse_args()
    capture(
        args.salida.resolve(),
        args.volumenes.resolve() if args.volumenes else None,
        args.orden,
    )
