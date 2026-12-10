"""Project both boxes on each independent wide-sector image and count distinct native acquisitions."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def measured_rate(frames):
    times = [row["framing"]["colorTime"] for row in frames]
    assert len(set(times)) == len(times) and times == sorted(times)
    return round((len(times) - 1) / (times[-1] - times[0]), 2)


def summarize(original, fitted, wide):
    rows = []
    for path in sorted(fitted.glob("*/*/*/serie.json")):
        rel = path.relative_to(fitted)
        if not (original/rel).is_file() or not (wide/rel).is_file():
            raise ValueError(f"Missing paired acquisition for {rel}")
        studies = [read(d / rel) for d in (original, fitted, wide)]
        for key in ("id", "anatomy", "probes", "settings", "dt"):
            assert all(s[key] == studies[0][key] for s in studies)
        for key in ("scaleMps", "gainDb", "persistence", "wallFilterMps", "boxRMinCm", "boxRMaxCm"):
            assert all(s["color"][key] == studies[0]["color"][key] for s in studies)
        for station, angle in enumerate((0, 4, -4, 0)):
            groups = [[r for r in s["frames"] if r["station"] == station] for s in studies]
            historical, updated, reference = groups
            row = dict(case=studies[0]["id"], anatomy=studies[0]["anatomy"], view=studies[0]["view"],
                       station=station, angle=angle)
            for label, frames in zip(("antes", "despues", "referencia"), groups):
                row["cuadros_"+label] = len(frames)
                row["hz_"+label] = measured_rate(frames)
            row["cuadros_simultaneos"] = len({round(r["time"], 7) for r in historical} &
                                              {round(r["time"], 7) for r in updated})
            for role in ("jet", "all"):
                active = [r for r in reference if role == "all" or r["q"] > 1]
                bins = [(i / 1000, n) for r in active for i, n in r["framing"][role]]
                count = sum(n for _, n in bins)
                row[role+"_pixeles"] = count
                for label, frames in (("antes", historical), ("despues", updated)):
                    bounds = {(r["framing"]["lo"], r["framing"]["hi"]) for r in frames}
                    assert len(bounds) == 1
                    lo, hi = bounds.pop()
                    row["min_rad_"+label], row["max_rad_"+label] = round(lo, 5), round(hi, 5)
                    covered = sum(n for theta, n in bins if lo <= theta <= hi)
                    row[role+"_dentro_"+label] = covered
                    row[role+"_pct_"+label] = round(100 * covered / count, 2) if count else None
            row["cuadros_con_senal_atribuible"] = sum(bool(r["framing"]["jet"]) for r in updated)
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "fitted", "wide", "csv"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = summarize(args.original, args.fitted, args.wide)
    with args.csv.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
