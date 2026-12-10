"""Produce three blinded atrial shapes from native EKO fields and synchronized hardware cines."""

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RECIPES = ROOT / "docs/validacion/preferencias-visuales/ronda-001"
REVISION = "004f5edb0d6d7e5b1cd9608085a4e4948c18f854"
NAMES = ("envolvente", "hombro", "ovoide")


def execute(args, path, env=None):
    subprocess.run(args, cwd=path, env=env, check=True)


def checkout(output, name, revision=REVISION):
    path = output / ("fuente-" + name)
    execute(["git", "worktree", "add", "--detach", str(path), revision], ROOT)
    (path / "node_modules").symlink_to(ROOT / "node_modules", target_is_directory=True)
    execute(["git", "apply", str(RECIPES / "captura-consola.patch")], path)
    return path


def analytic_recipe(output, name):
    # Dimensionless lateral reach, roof displacement, depth of the shoulder and its span.
    profiles = {
        "ovoide": (-0.19, 0.23, 0.58, 0.36),
        "envolvente": (0.09, 0.09, 0.49, 0.33),
        "hombro": (0.29, -0.15, 0.58, 0.32),
    }
    data = (RECIPES / "superficie-analitica.patch.in").read_text()
    for tag, value in zip(("SIDE", "CROWN", "LEVEL", "HALF"), profiles[name]):
        data = data.replace("@" + tag + "@", f"{value:.3f}")
    patch = output / (name + "-analitica.patch")
    patch.write_text(data)
    return patch


def run(output):
    if output.exists():
        raise SystemExit("La generación necesita una carpeta de salida nueva.")
    if not (ROOT / "node_modules/vite").is_dir():
        raise SystemExit("Instala con npm ci las dependencias locales de EKO.")
    output.mkdir(parents=True)
    env = {
        **os.environ,
        "EKO_CINE_CONSOLE_PRESET": "1",
        "EKO_CINE_QUALITY": "high",
        "EKO_CINE_DEPTH_CM": "20",
        "EKO_CINE_GAIN_DB": "0",
    }
    env.pop("EKO_REPLAY_CINE", None)
    original = checkout(output, "original")
    baseline = output / "capturas" / "original"

    def capture(root, dest, models):
        execute(
            [
                "node",
                "scripts/captureAtrialMorphology.mjs",
                str(dest),
                str(root),
                "",
                models,
                "rv-wall",
                "a4c",
            ],
            root,
            env,
        )

    capture(original, baseline, "analytic,rodero")
    volumes = output / "volumenes"
    surfaces = output / "superficies"
    loader = ROOT / "node_modules/tsx/dist/loader.mjs"
    execute(
        [
            "node",
            "--import",
            str(loader),
            str(HERE / "exportar_ai.mjs"),
            str(original),
            str(baseline),
            str(volumes),
        ],
        original,
        {**env, "TSX_TSCONFIG_PATH": str(original / "tsconfig.json")},
    )
    execute(
        [sys.executable, str(HERE / "superficies_ai.py"), str(volumes), str(surfaces)],
        ROOT,
    )
    env["EKO_REPLAY_CINE"] = str(baseline)
    for name in NAMES:
        for model, recipe in [
            ("analytic", analytic_recipe(output, name)),
            ("rodero", RECIPES / "superficie-rodero.patch"),
        ]:
            src = checkout(output, name + "-" + model)
            execute(["git", "apply", str(recipe)], src)
            if model == "rodero":
                shutil.copyfile(
                    surfaces / (name + ".json"),
                    src / "src/simulator/anatomy/atrialWallReview.json",
                )
            capture(src, output / "capturas" / name, model)
    order = list(NAMES)
    secrets.SystemRandom().shuffle(order)
    (output / "orden-privado.json").write_text(
        json.dumps(dict(zip("ABC", order)), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("salida", type=Path)
    run(parser.parse_args().salida.resolve())
