"""Build three interactive clinical consoles from the sealed research acquisition."""

import argparse
import json
from pathlib import Path
import shutil

from capturar_ai import execute
from capturar_esquina import RECIPE, REVISION, ROOT, TABLE


def build(source, captures, tables, order, destination, prefix, frame_id=113):
    entry = source / "src/main.tsx"
    source_text = entry.read_text()
    insertion = "createRoot(document.getElementById('root')!).render("
    if source_text.count(insertion) != 1:
        raise ValueError("No se reconoce la entrada de la consola")
    case = "aortic-regurgitation-severe"
    capture = json.loads((captures / case / "rodero/a4c/captura.json").read_text())
    target = next(f for f in capture["frames"] if f["id"] == frame_id)
    # Study builds start in the exact pose. Later interaction uses the normal
    # store, controls and workers, including native 3D and live measurements.
    setup = f"""
const session = useSimStore.getState();
session.loadCase({json.dumps(case)});
session.setAnatomy('rodero');
session.setQuality('high');
session.setBackend('webgl2');
session.setImageFormation('lattice');
session.setSettings({json.dumps(capture["settings"])});
session.setPatient({json.dumps(capture["patient"])});
useSimStore.setState({{ probe: {json.dumps(target["probe"])} }});
session.setUi({{ imageAnatomyLabels: false, imageSegments: false, guidanceOpen: false,
  consoleTab: 'adquirir' }});

"""
    if sorted(order) != ["A", "B", "C"] or len(set(order.values())) != 3:
        raise ValueError("El orden debe contener las tres formas")
    entry.write_text(source_text.replace(insertion, setup + insertion))
    for letter, name in order.items():
        shutil.copyfile(tables / (name + ".json"), source / TABLE)
        base = prefix.rstrip("/") + "/" + letter.lower() + "/"
        execute(["npm", "run", "build", "--", "--base", base], source)
        shutil.copytree(source / "dist", destination / letter.lower())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "tablas", "orden", "salida"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--prefijo", default="/esquina-auricular-113/consola")
    args = cli.parse_args()
    dest = args.salida.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    source = dest.parent / "fuente-interactiva"
    execute(["git", "worktree", "add", "--detach", str(source), REVISION], ROOT)
    (source / "node_modules").symlink_to(ROOT / "node_modules", target_is_directory=True)
    execute(["git", "apply", str(RECIPE / "material-comun.patch")], source)
    build(source, args.original.resolve(), args.tablas.resolve(),
          json.loads(args.orden.read_text()), dest, args.prefijo)
