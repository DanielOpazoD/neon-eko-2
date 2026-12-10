"""Replay the chosen posterior wall with three registered septal volumes on hardware WebGL2."""

import argparse
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from capturar_ai import RECIPES, analytic_recipe, checkout, execute
from capturar_posterior import REVISION
from union_septal import SHAPES


def link_controls(output):
    for control in sorted((output / "analitica").glob("*/analytic/a4c/captura.json")):
        case = control.parents[2].name
        for name in SHAPES:
            study = output / name / case
            if (study / "rodero/a4c/captura.json").is_file():
                link = study / "analytic"
                target = control.parents[1]
                if not link.exists():
                    link.symlink_to(os.path.relpath(target, study), target_is_directory=True)
                elif link.resolve() != target.resolve():
                    raise ValueError("El control analítico apunta a otra adquisición")


def prepare(root, name):
    source = root / ("fuente-" + name)
    material = RECIPES.parent / "union-septal/material-compartido.patch"
    recipe = analytic_recipe(root, "hombro") if name == "analitica" else material
    if source.exists():
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
        if revision != REVISION:
            raise ValueError(f"La revisión de {source.name} no es la del cine basal")
        for patch in (RECIPES / "captura-consola.patch", recipe):
            execute(["git", "apply", "--reverse", "--check", str(patch)], source)
        return source
    source = checkout(root, name, REVISION)
    if name == "analitica":
        execute(["git", "apply", str(recipe)], source)
        return source
    execute(["git", "apply", str(RECIPES / "superficie-rodero.patch")], source)
    execute(["git", "apply", str(recipe)], source)
    return source


def record(baseline, surfaces, workspace, output, cases, names, depth):
    workspace.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "EKO_REPLAY_CINE": str(baseline), "EKO_CINE_CONSOLE_PRESET": "1",
           "EKO_CINE_QUALITY": "high", "EKO_CINE_DEPTH_CM": "20", "EKO_CINE_GAIN_DB": "0"}
    # Worktree setup uses a shared Git administration directory.
    sources = {name: prepare(workspace, name) for name in names}

    def acquire(name):
        source = sources[name]
        model = "analytic" if name == "analitica" else "rodero"
        if model == "rodero":
            shutil.copyfile(surfaces / "septalFrames.json", source / "src/simulator/anatomy/septalFrames.json")
            shutil.copyfile(surfaces / (name + ".json"), source / "src/simulator/anatomy/atrialWallReview.json")
        driver = source / "scripts/captureAtrialMorphology.mjs"
        if depth != 20:
            # The operator changes depth after the console restores its view preset.
            content = driver.read_text()
            preset = "input.settings = selected.settings;"
            if content.count(preset) != 1:
                raise ValueError("No se ha localizado el ajuste de profundidad tras el preset")
            driver = source / "scripts/capturaUnionProfundidad.mjs"
            driver.write_text(content.replace(preset, "input.settings = { ...selected.settings, depthCm: depthOverride };"))
        execute(["node", str(driver), str(output / name), str(source), ",".join(cases), model, "rv-wall", "a4c"],
                source, {**env, "EKO_CINE_DEPTH_CM": str(depth)})

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(acquire, names))
    link_controls(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("referencia", "superficies", "fuentes", "salida"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--casos", nargs="+", default=[])
    parser.add_argument("--formas", nargs="+", choices=(*SHAPES, "analitica"), default=[*SHAPES, "analitica"])
    parser.add_argument("--profundidad", type=int, choices=range(6, 31), default=20)
    args = parser.parse_args()
    record(*(getattr(args, f).resolve() for f in ("referencia", "superficies", "fuentes", "salida")),
           args.casos, args.formas, args.profundidad)
