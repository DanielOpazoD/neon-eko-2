"""Replay the marked clinical A4C acquisition and the three trial surfaces."""

import argparse
import json
import os
from pathlib import Path
import shutil

from capturar_ai import execute
from esquina_septal import FORMS, generate

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RECIPE = ROOT / "docs/validacion/preferencias-visuales/esquina-113"
REVISION = "37951fe98332fa0892599e8c35aba2ba193e688f"
TABLE = Path("src/simulator/anatomy/volume/ctLeftAtrialShoulder.json")


def capture(output, supplied_volumes=None):
    output.mkdir(parents=True, exist_ok=False)
    src = output / "consola"
    execute(["git", "worktree", "add", "--detach", str(src), REVISION], ROOT)
    (src / "node_modules").symlink_to(ROOT / "node_modules", target_is_directory=True)
    poses = json.loads((RECIPE / "sondas.json").read_text())
    for case, models in poses.items():
        for model, control in models.items():
            folder = output / "sondas" / case / model / "a4c"
            folder.mkdir(parents=True)
            (folder / "captura.json").write_text(json.dumps({"ctrl": control}))
    env = {**os.environ, "EKO_REPLAY_CINE": str(output / "sondas"),
           "EKO_CINE_CONSOLE_PRESET": "1", "EKO_CINE_DEPTH_CM": "20",
           "EKO_CINE_QUALITY": "high", "EKO_CINE_GAIN_DB": "0"}

    def record(name):
        execute(["node", "scripts/captureAtrialMorphology.mjs", str(output / "cines" / name),
                 str(src), ",".join(poses), "rodero,analytic", "rv-wall", "a4c"], src, env)

    record("original")
    clinical = output / "clinica.json"
    shutil.copyfile(src / TABLE, clinical)
    volumes = supplied_volumes or output / "nativos"
    if not supplied_volumes:
        # Export the fitted CT immediately before the surface lookup. An empty
        # lookup is the normal identity path in fitCtLeftAtrialShoulder.
        (src / TABLE).write_text("{}\n")
        try:
            execute(["node", "--import", str(ROOT / "node_modules/tsx/dist/loader.mjs"),
                     str(HERE / "exportar_ai.mjs"), str(src), str(output / "cines/original"),
                     str(volumes)], src, {**env, "TSX_TSCONFIG_PATH": str(src / "tsconfig.json")})
        finally:
            shutil.copyfile(clinical, src / TABLE)
    tables = output / "tablas"
    generate(volumes, clinical, tables)
    execute(["git", "apply", str(RECIPE / "material-comun.patch")], src)
    for name in FORMS:
        shutil.copyfile(tables / (name + ".json"), src / TABLE)
        record(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("salida", type=Path)
    parser.add_argument("--volumenes", type=Path, help="Campos nativos ya exportados antes del ajuste superficial")
    args = parser.parse_args()
    capture(args.salida.resolve(), args.volumenes.resolve() if args.volumenes else None)
