"""Measure the radial fat gap between posterior LV pericardium and lung in matched PLAX."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from atrialCapture import Track
from auditPleuralPlax import MATCHED, image
from auditRvFreeWall import beat_indices

PERICARDIUM, LUNG, FAT, EPICARDIAL_FAT = 21, 28, 57, 45
LV, LV_WALL = 1, (3, 4, 5, 6)
KEY = Path("pulmonary-hypertension-rv/analytic/plax")
FRAME = 13
ROI = (150, 190, 331, 297)
PROTECTED = (1, 2, 3, 4, 5, 6, 8, 9, 10, 13, 14, 15, 17, 18, 21, 22, 23, 32, 33, 38, 40, 44, 47, 48, 53)


def fat_gap(ray, start, max_steps):
    """Consecutive pericardial fat ending in lung along the same line; skip organs and fluid."""
    end = start
    while end < min(len(ray), start + max_steps) and ray[end] == FAT:
        end += 1
    return int(end - start) if end < len(ray) and ray[end] == LUNG else None


def sample_pairs(before, after, i, grid, dr):
    a, b = before.polar[i], after.polar[i]
    # Anchor to the outer surface of a sac immediately beyond the scanned LV wall.
    rays, ends = np.nonzero((a[:, :-1] == PERICARDIUM) & (a[:, 1:] != PERICARDIUM))
    x, y = grid[rays, ends].T
    x0, y0, x1, y1 = ROI
    selected = (x > x0) & (x < x1) & (y > y0) & (y < y1)
    max_gap = int(round(2.45 / dr))
    lookback = int(round(0.95 / dr))
    rows = []
    for line, end in zip(rays[selected], ends[selected]):
        aray, bray = a[line], b[line]
        prior = aray[max(0, end - lookback):end]
        # Behind the inferolateral LV, not the LA, a descending vessel or a fluid collection.
        wall = np.nonzero(np.isin(prior, LV_WALL))[0]
        if not len(wall) or not np.isin(prior[wall[-1] + 1:], (PERICARDIUM, EPICARDIAL_FAT)).all():
            continue
        inner = int(end - len(prior) + wall[0])
        if not np.any(aray[max(0, inner - int(round(4 / dr))):inner] == LV):
            continue
        start = end + 1
        old = fat_gap(aray, start, max_gap)
        if old is None:
            continue
        new = fat_gap(bray, start, max_gap) if bray[end] == PERICARDIUM else None
        # A change in sac extent is reported separately and is never treated as direct contact.
        if new is None:
            status = "pericardio_cambio" if bray[end] != PERICARDIUM or bray[start] == PERICARDIUM else "interfaz_cambio"
        else:
            status = "medible"
        rows.append((float(grid[line, end, 0]), old * dr, new * dr if new is not None else None, status))
    return rows


def summarize(rows):
    paired = [(old, new) for _, old, new, _ in rows if new is not None]
    old_gap = [old for _, old, _, _ in rows if old > 0.075]
    new_gap = [new for old, new in paired if old > 0.075]
    cv = Counter(status for _, _, _, status in rows)
    return dict(rayos_base=len(rows), rayos_pareados=len(paired),
                directos_antes=sum(old <= 0.075 for _, old, _, _ in rows),
                directos_despues=sum(new <= 0.075 for _, new in paired),
                banda_antes=len(old_gap), banda_a_contacto=sum(new <= .075 for new in new_gap),
                banda_a_contacto_estricto=sum(new == 0 for new in new_gap),
                banda_mediana_antes_cm=round(float(np.median(old_gap)), 3) if old_gap else None,
                banda_mediana_despues_cm=round(float(np.median(new_gap)), 3) if new_gap else None,
                banda_p95_despues_cm=round(float(np.percentile(new_gap, 95)), 3) if new_gap else None,
                cambio_pericardio=cv["pericardio_cambio"], otras_interfaz=cv["interfaz_cambio"])


def audit(before, after, out, smoke):
    out.mkdir(parents=True, exist_ok=True)
    keys = [KEY] if smoke else sorted(f.parent.relative_to(before) for f in before.glob("*/*/plax/captura.json"))
    if not smoke:
        assert len(keys) == 20 and set(keys) == {f.parent.relative_to(after) for f in after.glob("*/*/plax/captura.json")}
    detail, full, by_angle = [], [], [[], [], [], []]
    transitions = Counter()
    tracks, frames, results_changed, example = 0, 0, 0, None
    for key in keys:
        a, b = (Track(root / key) for root in (before, after))
        for field in MATCHED:
            assert a.d[field] == b.d[field], (key, field)
        assert "Metal" in a.d["device"] and a.d["frames"][0]["beam"] == a.d["frames"][-1]["beam"]
        dr = a.d["polar"]["depthCm"] / a.n
        grid = a.points.reshape(a.l, a.n, 2)
        assert [s["degrees"] for s in a.d["viewStages"]] == [0, 4, -4, 0]
        station = {}
        for leg, (sa, sb) in enumerate(zip(a.d["viewStages"], b.d["viewStages"], strict=True)):
            assert all(sa[k] == sb[k] for k in ("first", "last", "degrees")), (key, leg)
            for index in beat_indices(a.d, sa):
                station[index] = leg
            results_changed += int(sa["result"] != sb["result"])
        tracks += 1
        idx = [FRAME - 1] if smoke else sorted(station)
        frames += len(idx)
        for i in idx:
            legs = station.get(i, 0)
            samples = sample_pairs(a, b, i, grid, dr)
            f = a.d["frames"][i]
            row = dict(caso=key.parts[0], anatomia=key.parts[1], estacion=legs,
                       grados=f["tilt"], cuadro=f["id"], fase=f["phase"], **summarize(samples))
            detail.append(row)
            by_angle[legs].extend(samples)
            full.extend(samples)
            if key == KEY and f["id"] == FRAME:
                example = dict(**row, centro=summarize([r for r in samples if 205 <= r[0] <= 275]))
                image(a, b, i, out / "mismo-cuadro-contacto.jpg")
        # Always deliver the user's exact reference frame, even if it is outside the stable beat.
        if key == KEY and example is None:
            i = next(i for i, f in enumerate(a.d["frames"]) if f["id"] == FRAME)
            samples = sample_pairs(a, b, i, grid, dr)
            example = dict(**summarize(samples), centro=summarize([r for r in samples if 205 <= r[0] <= 275]))
            image(a, b, i, out / "mismo-cuadro-contacto.jpg")
        changed = a.polar != b.polar
        protect = changed & (np.isin(a.polar, PROTECTED) | np.isin(b.polar, PROTECTED))
        transitions.update((int(old), int(new)) for old, new in zip(a.polar[protect], b.polar[protect]))
    summary = dict(cines=tracks, cuadros_auditados=frames, resultados_consola_cambiados=results_changed,
                   transiciones_protegidas={f"{old}→{new}": n for (old, new), n in sorted(transitions.items())},
                   todos=summarize(full), por_estacion=[summarize(r) for r in by_angle], cuadro_13=example)
    with (out / "contacto-por-cuadro.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    serialized = json.dumps(summary, ensure_ascii=False, indent=2)
    (out / "contacto.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("antes", "despues", "salida"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--solo-cuadro-13", action="store_true")
    opts = parser.parse_args()
    audit(opts.antes, opts.despues, opts.salida, opts.solo_cuadro_13)
