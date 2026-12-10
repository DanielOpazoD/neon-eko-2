"""Capture three posterior LA volumes and an independently rendered analytic control."""

import argparse
import json
import os
import secrets
import shutil
from pathlib import Path

from capturar_ai import RECIPES, analytic_recipe, checkout, execute
from techo_posterior import SHAPES, generate

REVISION = "5b584a578ef33ab86c2b3ba1144d6ae61a1fea63"


def acquire(args):
    previous, volumes, table, output = (
        getattr(args, k).resolve() for k in ("base", "volumenes", "seleccion", "salida")
    )
    cases = sorted(
        d.name for d in previous.iterdir() if (d / "rodero/a4c/captura.json").is_file()
    )
    if len(cases) != 10 or not all(
        (previous / c / "analytic/a4c/sectores.gz").is_file() for c in cases
    ):
        raise ValueError("Faltan las adquisiciones de la ronda de origen")
    output.mkdir(parents=True, exist_ok=False)
    tables = output / "superficies"
    generate(volumes, table, tables, cases)
    env = {
        **os.environ,
        "EKO_REPLAY_CINE": str(previous),
        "EKO_CINE_CONSOLE_PRESET": "1",
        "EKO_CINE_QUALITY": "high",
        "EKO_CINE_DEPTH_CM": "20",
        "EKO_CINE_GAIN_DB": "0",
    }
    captures = output / "capturas"

    def record(source, destination, model):
        execute(
            [
                "node",
                "scripts/captureAtrialMorphology.mjs",
                str(destination),
                str(source),
                ",".join(cases),
                model,
                "rv-wall",
                "a4c",
            ],
            source,
            env,
        )

    analytic = checkout(output, "control-analitico", REVISION)
    execute(["git", "apply", str(analytic_recipe(output, "hombro"))], analytic)
    record(analytic, output / "control", "analytic")
    for name in SHAPES:
        source = checkout(output, name, REVISION)
        execute(["git", "apply", str(RECIPES / "superficie-rodero.patch")], source)
        shutil.copyfile(
            tables / (name + ".json"),
            source / "src/simulator/anatomy/atrialWallReview.json",
        )
        record(source, captures / name, "rodero")
        for case in cases:
            (captures / name / case / "analytic").symlink_to(
                output / "control" / case / "analytic", target_is_directory=True
            )
    choices = list(SHAPES)
    secrets.SystemRandom().shuffle(choices)
    (output / "orden-privado.json").write_text(
        json.dumps(dict(zip("ABC", choices)), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "volumenes", "seleccion", "salida"):
        parser.add_argument("--" + field, type=Path, required=True)
    acquire(parser.parse_args())
