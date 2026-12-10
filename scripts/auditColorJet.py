"""Pair acquired frames, then measure visibility and bracket each transition on the presentation clock."""
import csv
import gzip
import json
import sys
from pathlib import Path
from statistics import median

NECK_CM = 0.5


def write_csv(path, rows):
    if not rows:
        return
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def acquisitions(root):
    return {p.relative_to(root): json.loads(p.read_text()) for p in sorted(root.glob("*/*/*/serie.json"))}


def visible(frame, exclusive=False):
    gap = frame.get("exclusiveGap" if exclusive else "gap")
    return gap is not None and gap <= NECK_CM


def timing_events(series):
    rows = []
    for station in range(4):
        frames = [f for f in series["frames"] if f["station"] == station]
        beats = {f["beat"]: f for f in frames if f["timing"]}
        for beat, f in beats.items():
            origin = f["time"] - f["phase"] * f["rr"]
            for event, threshold in f["timing"].items():
                t = origin + threshold
                # Use contiguous, same-pose acquisitions on either side. A cut through the
                # off-axis jet or the end of a recording cannot measure the duration of a neck.
                before = [p for p in frames if p["time"] < t]
                after = [p for p in frames if p["time"] >= t]
                if not before or not after:
                    continue
                is_start = event == "start"
                previous = before[-1]
                if is_start and visible(previous) or not is_start and not visible(previous):
                    continue
                opposite = f["timing"]["stop" if is_start else "start"]
                duration = (opposite - threshold) % f["rr"]
                following = [p for p in after if p["time"] < t + duration]
                if not following:
                    continue
                # For a residual require chroma on a pixel that is gray in the ablated twin.
                # For an onset either sign of attributable color can mark the moving neck.
                exclusive = not is_start and "exclusiveGap" in following[0]
                changed = next((p for p in following if visible(p, exclusive) == is_start), None)
                prior = [p for p in following if (changed is None or p["time"] < changed["time"])]
                rows.append(dict(case=series["id"], anatomy=series["anatomy"], valve=series["valve"],
                                 station=station, angle=f["angle"], beat=beat, event=event,
                                 persistence=series["color"]["persistence"], time_s=t,
                                 last_ms=round(1000*(prior[-1]["time"]-t),1) if prior else 0.,
                                 first_changed_ms=round(1000*(changed["time"]-t),1) if changed else None,
                                 censored=changed is None, exclusive=exclusive))
    return rows


def compare(root_a, root_b, output):
    base, current = acquisitions(root_a), acquisitions(root_b)
    assert base and base.keys() == current.keys(), "Distintas adquisiciones"
    rows, summary, events = [], [], []
    for key, a in base.items():
        b = current[key]
        for field in ("id","anatomy","valve","view","settings","color","probes","device"):
            assert a[field] == b[field], (key,field)
        assert len(a["frames"]) == len(b["frames"])
        for old, new in zip(a["frames"], b["frames"]):
            for field in ("frame","time","phase","beat","rr","station","angle","geometry","valveOpen","timing"):
                assert old[field] == new[field], (key, field)
            rows.append(dict(case=b["id"], anatomy=b["anatomy"],valve=b["valve"],station=new["station"],
                             angle=new["angle"],frame=new["frame"],beat=new["beat"],time_s=new["time"],
                             phase=new["phase"],line_offset_ms=1000*new["lineOffset"],flow_ml_s=new["q"],
                             opening=new["valveOpen"],off_plane_mm=10*new["geometry"]["off"],
                             local_before_m_s=old["localSpeed"],local_after_m_s=new["localSpeed"],
                             color_before_px=old["count"],color_after_px=new["count"],
                             distance_before_mm=None if old["gap"] is None else 10*old["gap"],
                             distance_after_mm=None if new["gap"] is None else 10*new["gap"]))
        for station in range(4):
            aa=[f for f in a["frames"] if f["station"]==station]
            bb=[f for f in b["frames"] if f["station"]==station]
            active=[f for f in bb if f["q"]>1]
            gaps=[10*f["gap"] for f in active if f["gap"] is not None]
            summary.append(dict(case=b["id"], anatomy=b["anatomy"],valve=b["valve"],station=station,
                                angle=bb[0]["angle"],frames=len(bb),active=len(active),
                                neck_before=sum(visible(f) for f in aa if f["q"]>1),
                                neck_after=sum(visible(f) for f in active),
                                any_after=sum(f["count"]>0 for f in active),
                                median_distance_mm=round(median(gaps),2) if gaps else None,
                                median_offplane_mm=round(median(abs(f["geometry"]["off"])*10 for f in bb),2),
                                frame_ms=round(1000*median(y["time"]-x["time"] for x,y in zip(bb,bb[1:])),1)))
        events.extend(timing_events(b))
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/"cuadros.csv.gz",rows)
    write_csv(output/"casos.csv",summary)
    write_csv(output/"eventos.csv",events)
    return rows,summary


if __name__ == "__main__":
    _, a, b, output = sys.argv
    rows, summary = compare(Path(a), Path(b), Path(output))
    print(f"{len(rows)} cuadros emparejados en {len(summary)} estaciones")
