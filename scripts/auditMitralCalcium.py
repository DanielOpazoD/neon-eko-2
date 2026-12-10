"""Compare WebGL2 cines of the degenerative mitral calcium change."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from atrialCapture import Track

DEGENERATIVE = "aortic-stenosis-severe"
MATCHED = ("backend", "ctrl", "device", "display", "frames", "polar", "quality", "sector", "settings", "viewStages")


def enclosed_openings(track):
    """Area of complete blood islands within the sampled mitral leaflets."""
    openings = {}
    for i, frame in enumerate(track.d["frames"]):
        if frame["tilt"] != 0 or not 0.65 <= frame["phase"] <= 0.90:
            continue
        labels = track.labels[i]
        leaflet_y, leaflet_x = np.where(np.isin(labels, (13, 14)))
        if len(leaflet_x) < 20:
            continue
        regions, _ = ndimage.label(labels == 1)
        region = regions[round(np.median(leaflet_y)), round(np.median(leaflet_x))]
        if region == 0:
            continue
        y, x = np.where(regions == region)
        if (x.min() < leaflet_x.min() or x.max() > leaflet_x.max()
                or y.min() < leaflet_y.min() or y.max() > leaflet_y.max()):
            continue
        openings[frame["id"]] = len(x) / track.s["pxPerCm"] ** 2
    return openings


def audit(baseline, candidate):
    rows = []
    baseline_paths = {path.relative_to(baseline) for path in baseline.glob("*/*/*/captura.json")}
    candidate_paths = {path.relative_to(candidate) for path in candidate.glob("*/*/*/captura.json")}
    assert candidate_paths and baseline_paths == candidate_paths, "Las adquisiciones antes y después deben coincidir"
    for path in sorted(candidate_paths):
        case, anatomy, view, _ = path.parts
        before, after = (Track(root / path.parent) for root in (baseline, candidate))
        for field in MATCHED:
            assert before.d[field] == after.d[field], (path, field)
        assert "Metal" in before.d["device"], path
        assert [stage["degrees"] for stage in before.d["viewStages"]] == [0, 4, -4, 0], path
        assert np.array_equal(before.polar, after.polar), path
        delta = np.abs(before.gray.astype(np.int16) - after.gray.astype(np.int16))
        max_delta = int(delta.max())
        if case != DEGENERATIVE:
            assert max_delta <= 1, (path, max_delta)
        else:
            assert max_delta > 1, (path, "El cambio acústico debe aparecer en modo B")
        openings = None
        if view == "psax-mv":
            openings = enclosed_openings(before)
            assert openings == enclosed_openings(after), path
        rows.append({"caso": case, "anatomía": anatomy, "vista": view, "cuadros": len(before.gray),
                     "píxeles_cambiados": int(np.count_nonzero(delta)), "máximo_delta_gris": max_delta,
                     "secciones_cerradas_cm2": openings})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("antes", type=Path)
    parser.add_argument("despues", type=Path)
    options = parser.parse_args()
    rows = audit(options.antes, options.despues)
    print(json.dumps({"cines": len(rows), "cuadros": sum(row["cuadros"] for row in rows), "filas": rows},
                     indent=2, ensure_ascii=False))
