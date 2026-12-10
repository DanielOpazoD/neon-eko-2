"""Paired anatomy, caliper and image audit. Usage: python scripts/auditValveFidelity.py ROOT OUTPUT"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from atrialCapture import Track, roof_width

root, out = map(Path, sys.argv[1:3])
out.mkdir(parents=True, exist_ok=True)


def save(name, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(p):
    return json.loads(p.read_text())


def clinical(d):
    if not d.get("ok"):
        return {}
    if "calipers" in d:
        return {v["measurementId"]: v["valueCm"] for v in d["calipers"]}
    return {
        k: d[k]
        for k in [
            "facPct",
            "edAreaCm2",
            "esAreaCm2",
            "edvMl",
            "esvMl",
            "areaCm2",
            "volumeMl",
        ]
        if k in d
    }


morph, measure, image, vol = [], [], [], []
for entry in sorted((root / "despues").glob("*/*/*/captura.json")):
    rel = entry.parent.relative_to(root / "despues")
    case, model, view = rel.parts
    old = read(root / "antes" / rel / "captura.json")
    new = read(entry)
    assert old["frames"] == new["frames"] and old["ctrl"] == new["ctrl"]
    assert "Metal" in new["device"] and len(new["viewStages"]) == 4
    common = {"caso": case, "anatomia": model, "vista": view}
    for a, b in zip(old["viewStages"], new["viewStages"]):
        assert a["degrees"] == b["degrees"]
        for k, v in a["result"].items():
            v2 = b["result"][k]
            left, right = clinical(v), clinical(v2)
            for field in sorted(set(left) | set(right)) or ["estado"]:
                x, y = left.get(field), right.get(field)
                measure.append(
                    dict(
                        **common,
                        estacion=a["first"],
                        tilt=a["degrees"],
                        herramienta=k,
                        campo=field,
                        antes=x,
                        despues=y,
                        delta=round(y - x, 6)
                        if x is not None and y is not None
                        else None,
                        antes_ok=v["ok"],
                        despues_ok=v2["ok"],
                    )
                )
    if view in ["a4c", "a2c"]:
        for version in ["antes", "despues"]:
            tr = Track(root / (version + "-ai") / rel)
            l = tr.labels[tr.mark("es")]
            m = tr.clinical_metrics()
            morph.append(
                dict(
                    **common,
                    version=version,
                    techo=round(roof_width(l == 9, l == 1), 4),
                    **m,
                )
            )
    if view in ["plax", "a3c", "rv-focused", "psax-pm"]:
        a, b = Track(root / "antes" / rel), Track(root / "despues" / rel)
        for j, stage in enumerate(new["viewStages"]):
            ids = range(stage["first"], stage["last"] + 1)
            vals = {s: [] for s in [2, 13, 15, 7]}
            for i in ids:
                for sid, samples in vals.items():
                    ma, mb = a.labels[i] == sid, b.labels[i] == sid
                    area = ma | mb
                    if not area.any():
                        continue
                    # Intersection isolates brightness from labelled area changes.
                    both = ma & mb
                    if not both.any():
                        continue
                    changed = np.mean(
                        np.abs(
                            a.gray[i][both].astype(float)
                            - b.gray[i][both].astype(float)
                        )
                    )
                    samples.append((both.sum() / area.sum(), changed))
            for sid, rows in vals.items():
                if rows:
                    image.append(
                        dict(
                            **common,
                            estacion=j,
                            tilt=stage["degrees"],
                            estructura=sid,
                            cuadros=len(rows),
                            iou_mediana=round(np.median([r[0] for r in rows]), 5),
                            cambio_gris_mediano=round(
                                np.median([r[1] for r in rows]), 3
                            ),
                        )
                    )
    if view == "a4c":
        for mark in ["ed", "es"]:
            pair = [
                read(root / (v + "-ai") / case / "3d" / (model + "-" + mark + ".json"))
                for v in ["antes", "despues"]
            ]
            x, y = pair
            vol.append(
                dict(
                    **common,
                    fase=mark,
                    antes_ml=round(x["ml"], 2),
                    despues_ml=round(y["ml"], 2),
                    objetivo_max_ml=y["target"],
                )
            )
save("mediciones", measure)
save("imagen", image)
save("auricula", morph)
save("volumen-3d", vol)
print(
    "Cines",
    len(list((root / "despues").glob("*/*/*/captura.json"))),
    "mediciones",
    len(measure),
)
for model in ["analytic", "rodero"]:
    for view in ["a4c", "a2c"]:
        print(
            model,
            view,
            "techo",
            [
                round(
                    np.median(
                        [
                            r["techo"]
                            for r in morph
                            if r["anatomia"] == model
                            and r["vista"] == view
                            and r["version"] == v
                        ]
                    ),
                    3,
                )
                for v in ["antes", "despues"]
            ],
        )
print(
    "AI es error ml",
    max(abs(r["despues_ml"] - r["objetivo_max_ml"]) for r in vol if r["fase"] == "es"),
)
for typ, field in [
    ("vi", "edvMl"),
    ("vd", "facPct"),
    ("ad", "areaCm2"),
    ("ai", "areaCm2"),
    ("plax", "lvot-diameter"),
]:
    z = [
        abs(r["delta"])
        for r in measure
        if r["herramienta"] == typ and r["campo"] == field and r["delta"] is not None
    ]
    print(typ, field, len(z), max(z, default=None))
