"""Measure and show the RV-facing septal interface at the recorded automatic contour."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from analyzeRvFac import font, sectors, write_csv
from PIL import Image, ImageDraw
from prepareBlindRvSeptum import trace_file
from scipy import ndimage

DEPTH_MM = np.arange(-6, 6.01, 0.5)
LEVELS = np.linspace(0.30, 0.75, 19)


def profile(gray, polygon, ppc, acquisition=None):
    if not polygon:
        return None
    xy = np.asarray(polygon, dtype=float)
    a, b = sorted((xy[0], xy[-1]), key=lambda p: p[0])
    if np.linalg.norm(b - a) < 1:
        return None
    u = (b - a) / np.linalg.norm(b - a)
    v = np.array([u[1], -u[0]])
    mid = (a + b) / 2
    local = (xy - mid) @ np.stack((u, v)).T
    heights = local[:, 1].max() * LEVELS[:, None]
    x0, y0 = local.T
    x1, y1 = np.roll(local, -1, axis=0).T
    hits = (np.minimum(y0, y1) <= heights) & (heights < np.maximum(y0, y1))
    locations = x0 + (heights - y0) * (x1 - x0) / np.where(y0 == y1, 1, y1 - y0)
    right = np.max(np.where(hits, locations, -np.inf), axis=1)
    use = np.isfinite(right) & (np.sum(hits, axis=1) >= 2)
    if np.count_nonzero(use) < 10:
        return None
    points = mid + u * right[use, None] + v * heights[use]
    coords = points[:, None, :] + u * (DEPTH_MM * ppc / 10)[:, None]
    values = ndimage.map_coordinates(
        gray, [coords[:, :, 1], coords[:, :, 0]], order=1, output=float
    )
    wall = values[:, (DEPTH_MM >= 1.5) & (DEPTH_MM <= 3.5)]
    cavity = values[:, (DEPTH_MM >= -3.5) & (DEPTH_MM <= -1.5)]
    contrast = float(np.mean(wall) - np.mean(cavity))
    derivative = np.gradient(
        ndimage.gaussian_filter1d(values.mean(axis=0), 2), DEPTH_MM
    )
    result = {
        "contrast": contrast,
        "wall": float(wall.mean()),
        "blood": float(cavity.mean()),
        "edgeMm": float(DEPTH_MM[2:-2][derivative[2:-2].argmax()]),
        "samples": int(wall.size),
    }
    if acquisition is not None:
        labels, spec, sector = acquisition
        x = (coords[:, :, 0] - sector["apexX"]) / ppc
        if sector.get("invertLR"):
            x = -x
        y = (coords[:, :, 1] - sector["apexY"]) / ppc
        line = np.floor((np.arctan2(x, y) / spec["sectorRad"] + 0.5) * spec["lines"]).astype(int)
        sample = np.floor(np.hypot(x, y) * spec["samples"] / spec["depthCm"]).astype(int)
        inside = (line >= 0) & (line < spec["lines"]) & (sample >= 0) & (sample < spec["samples"])
        tissue = np.zeros(line.shape, dtype=np.uint8)
        tissue[inside] = labels[line[inside] * spec["samples"] + sample[inside]]
        # The near face can be classified as RV wall or compact septal myocardium.
        b = (tissue == 7) & (DEPTH_MM >= -3.5) & (DEPTH_MM <= -1.5)
        w = np.isin(tissue, [2, 8]) & (DEPTH_MM >= 1.5) & (DEPTH_MM <= 3.5)
        n_b, n_w = b.sum(axis=1), w.sum(axis=1)
        paired = (n_b >= 2) & (n_w >= 2)
        result["matchedRows"] = int(paired.sum())
        if paired.any():
            blood = ((b * values).sum(axis=1)[paired] / n_b[paired]).mean()
            wall_gray = ((w * values).sum(axis=1)[paired] / n_w[paired]).mean()
            result.update(matchedBlood=float(blood), matchedWall=float(wall_gray),
                          matchedContrast=float(wall_gray - blood))
    return result


def both_cavities(labels, spec):
    """Share of middle radial sections with RV blood, intervening septum and LV blood."""
    grid = labels.reshape(spec["lines"], spec["samples"])
    rv, lv = grid == 7, grid == 1
    occupied = np.flatnonzero(rv.any(axis=0))
    if len(occupied) < 2:
        return 0.0
    width = occupied[-1] - occupied[0]
    section = np.arange(int(np.ceil(occupied[0] + .17 * width)), int(np.floor(occupied[0] + .81 * width)) + 1)
    if not len(section):
        return 0.0
    rv, lv = rv[:, section], lv[:, section]
    last_rv, first_lv = spec["lines"] - 1 - rv[::-1].argmax(axis=0), lv.argmax(axis=0)
    lines = np.arange(spec["lines"])[:, None]
    septum = ((grid[:, section] == 2) & (lines > last_rv) & (lines < first_lv)).any(axis=0)
    pitch = ((section + .5) * spec["depthCm"] / spec["samples"]) * spec["sectorRad"] / spec["lines"]
    eligible = septum & (rv.sum(axis=0) * pitch > .35) & (lv.sum(axis=0) * pitch > .40)
    return float(eligible.mean())


def grid_checks(data, fixed, gray, labels, fixed_gray, fixed_labels):
    assert [f["t"] for f in data["frames"]] == [f["t"] for f in fixed["frames"]]
    assert [s["degrees"] for s in data["facStages"]] == [0, 4, -4, 0]
    assert all(f["tilt"] == 0 for f in fixed["frames"])
    assert data["ctrl"] == fixed["ctrl"]
    return {
        "grayEqualLast8": bool(np.array_equal(gray[-8:], fixed_gray[-8:])),
        "labelsEqualLast8": bool(np.array_equal(labels[-8:], fixed_labels[-8:])),
    }


def movie(root, case, anatomy, data, grays, tracks):
    folder = root / "galeria" / case / anatomy
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "cine.mp4"
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "1024x720",
            "-framerate",
            "15",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    header = font(19)
    small = font(15)
    clip = (96, 35, 346, 270)
    for i, f in enumerate(data["frames"]):
        target = Image.new("RGB", (1024, 720), "#111a24")
        draw = ImageDraw.Draw(target)
        draw.text(
            (14, 7),
            data["title"]
            + "   ·   "
            + ("Analítica" if anatomy == "analytic" else "Rodero"),
            font=header,
            fill="white",
        )
        draw.text((14, 39), "Antes", font=small, fill="white")
        draw.text((526, 39), "Ajustado", font=small, fill="white")
        draw.text(
            (760, 39),
            f"Inclinación {f['tilt']:+g}°    Fase {f['phase']:.2f}",
            font=small,
            fill="white",
        )
        for k in [0, 1]:
            image = Image.fromarray(grays[k][i])
            target.paste(image, (k * 512, 62))
            detail = image.convert("RGB")
            trace = tracks[k][i]
            if trace:
                points = [tuple(p) for p in trace]
                ImageDraw.Draw(detail).line(
                    points + [points[0]], fill="#55e6d1", width=1
                )
            zoom = detail.crop(clip)
            target.paste(zoom, (k * 512 + 2, 485))
            draw.text(
                (k * 512 + 266, 521),
                "Borde automático" if trace else "Contorno incompleto",
                font=small,
                fill="#62edcf",
            )
            draw.text(
                (k * 512 + 266, 551),
                f"Cuadro {i + 1}/{len(data['frames'])}",
                font=small,
                fill="white",
            )
        process.stdin.write(target.tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError("Error al codificar " + str(path))


def summaries(root, create_movies, view="rv-focused"):
    measurements, frames, quality = [], [], []
    for path in sorted((root / "final").glob(f"*/*/{view}/captura.json")):
        case, anatomy = path.parts[-4:-2]
        folders = [
            root / s / case / anatomy / view for s in ("antes", "final", "fijo")
        ]
        baseline, old, oldlabs = sectors(folders[0])
        final, new, newlabs = sectors(folders[1])
        fixed, fgray, flabs = sectors(folders[2])
        assert [(f["t"], f["phase"], f["tilt"]) for f in baseline["frames"]] == [
            (f["t"], f["phase"], f["tilt"]) for f in final["frames"]
        ]
        tracks = [trace_file(d) for d in folders[:2]]
        assert len(tracks[0]) == len(tracks[1]) == len(old) == len(new)
        result = grid_checks(final, fixed, new, newlabs, fgray, flabs)
        quality.append(
            dict(
                case=case,
                anatomy=anatomy,
                device=final["device"],
                frames=len(new),
                **result,
                identicalPixels=bool(np.array_equal(old, new)),
                identicalLabels=bool(np.array_equal(oldlabs, newlabs)),
                identicalFrameContours=tracks[0] == tracks[1],
                samePose=baseline["ctrl"] == final["ctrl"],
                depthRejected=not final["controles"]["profundidad"]["ok"],
                zoomRejected=not final["controles"]["zoom"]["ok"],
                p50Before=baseline["frameP50Ms"],
                p95Before=baseline["frameP95Ms"],
                p50After=final["frameP50Ms"],
                p95After=final["frameP95Ms"],
            )
        )
        for version, d, gray, labels, traces in zip(
            ["antes", "final"],
            [baseline, final],
            [old, new],
            [oldlabs, newlabs],
            tracks,
        ):
            ppc = d["sector"]["pxPerCm"]
            polar = d["polar"]
            dr = polar["depthCm"] / polar["samples"]
            dtheta = polar["sectorRad"] / polar["lines"]
            cell_areas = np.tile(
                (np.arange(polar["samples"]) + 0.5) * dr**2 * dtheta, polar["lines"]
            )
            phase_marks = final["frames"][0].get("phaseMarks") or next(
                s["result"]["es"]["acquisition"]["phaseMarks"]
                for s in d["facStages"]
                if s["result"]["ok"]
            )
            stages = {
                f: j
                for j, s in enumerate(d["facStages"], 1)
                for f in range(s["first"], s["last"] + 1)
            }
            profiles = []
            for i, (f, trace) in enumerate(zip(d["frames"], traces)):
                metric = profile(gray[i], trace, ppc, (labels[i], polar, d["sector"]))
                profiles.append(metric)
                marks = final["frames"][i].get("phaseMarks", phase_marks)
                frames.append(
                    dict(
                        case=case,
                        anatomy=anatomy,
                        version=version,
                        frame=i,
                        stage=stages.get(i, 0),
                        tilt=f["tilt"],
                        phase=f["phase"],
                        systole=marks["ejectionStart"]
                        <= f["phase"]
                        <= marks["ejectionEnd"],
                        septumBetweenCavities=both_cavities(labels[i], polar),
                        measurable=bool(metric),
                        **(metric or {}),
                    )
                )
            for j, s in enumerate(d["facStages"], 1):
                res = s["result"]
                row = {
                    "case": case,
                    "anatomy": anatomy,
                    "version": version,
                    "stage": j,
                    "tilt": s["degrees"],
                    "fac": res.get("facPct"),
                    "valid": res["ok"],
                    "reason": res.get("reason"),
                }
                if res["ok"]:
                    for key in ("ed", "es"):
                        snap = res[key]
                        frame = next(
                            f["i"] for f in d["frames"] if f["id"] == snap["frameId"]
                        )
                        metric = profiles[frame]
                        anatomy_areas = np.bincount(
                            labels[frame], weights=cell_areas, minlength=19
                        )
                        row.update(
                            {
                                key + "Frame": frame,
                                key + "View": snap["viewId"],
                                key + "ViewScore": snap["viewScore"],
                                key + "AorticValveCm2": anatomy_areas[15],
                                key + "AorticRootCm2": anatomy_areas[17],
                                key + "LvotCm2": anatomy_areas[18],
                                key + "Area": snap["areaCm2"],
                                key + "Axis": snap["longAxisCm"],
                                key + "Contrast": metric["contrast"]
                                if metric
                                else None,
                                key + "EdgeMm": metric["edgeMm"] if metric else None,
                            }
                        )
                measurements.append(row)
        if create_movies:
            movie(root, case, anatomy, final, [old, new], tracks)
        print(case, anatomy, flush=True)
    write_csv(root / "posiciones.csv", measurements)
    write_csv(root / "cuadros.csv", frames)
    write_csv(root / "controles.csv", quality)


def check_isolated(root, release_folder):
    out = []
    view_rows = []
    for p in sorted((root / "final").glob("*/*/rv-focused/captura.json")):
        sub = p.parent.relative_to(root / "final")
        baseline, old, oldl = sectors(root / "antes" / sub)
        acoustic, agg, al = sectors(root / "acustica-mismo-plano" / sub)
        final, new, fl = sectors(p.parent)
        deliver, release, rl = sectors(root / release_folder / sub)
        assert np.array_equal(oldl, al) and baseline["ctrl"] == acoustic["ctrl"]
        assert (
            np.array_equal(new, release)
            and np.array_equal(fl, rl)
            and final["ctrl"] == deliver["ctrl"]
        )
        assert [(f["id"], f["phase"], f["t"], f["probe"]) for f in final["frames"]] == [
            (f["id"], f["phase"], f["t"], f["probe"]) for f in deliver["frames"]
        ]
        for j, (reviewed, shipped) in enumerate(
            zip(final["facStages"], deliver["facStages"], strict=True), 1
        ):
            for phase in ("ed", "es"):
                pair = [s["result"].get(phase, {}).copy() for s in (reviewed, shipped)]
                views = [
                    (s.pop("viewId", None), s.pop("viewScore", None)) for s in pair
                ]
                assert pair[0] == pair[1], (sub, j, phase)
                view_rows.append(
                    {
                        "case": final["id"],
                        "anatomy": final["anatomy"],
                        "stage": j,
                        "tilt": shipped["degrees"],
                        "phase": phase,
                        "reviewedView": views[0][0],
                        "reviewedScore": views[0][1],
                        "releaseView": views[1][0],
                        "releaseScore": views[1][1],
                    }
                )
            other = [
                {
                    **s,
                    "result": {
                        k: v for k, v in s["result"].items() if k not in ("ed", "es")
                    },
                }
                for s in (reviewed, shipped)
            ]
            assert other[0] == other[1], (sub, j)
        # The display gain score is allowed to change with echogenicity. Compare the actual contours,
        # phases, areas and charted FAC independently.
        entries = []
        for ao, an in zip(baseline["facStages"], acoustic["facStages"]):
            before, after = ao["result"], an["result"]
            assert before["ok"] == after["ok"]
            if not before["ok"]:
                continue
            assert before["facPct"] == after["facPct"]
            pos = {}
            for k in ["ed", "es"]:
                pt, qa = before[k], after[k]
                for name in ["frameId", "contourPx", "areaCm2", "longAxisCm", "phase"]:
                    assert pt[name] == qa[name]
                ix = next(
                    f["i"] for f in baseline["frames"] if f["id"] == pt["frameId"]
                )
                points = [[v["x"], v["y"]] for v in pt["contourPx"]]
                pos[k + "Before"] = profile(
                    old[ix], points, baseline["sector"]["pxPerCm"]
                )["contrast"]
                pos[k + "Acoustic"] = profile(
                    agg[ix], points, baseline["sector"]["pxPerCm"]
                )["contrast"]
            entries.append(pos)
        out.append(
            {
                "case": final["id"],
                "anatomy": final["anatomy"],
                "frames": len(new),
                "acousticPolarIdentical": True,
                "finalReleaseIdentical": True,
                "acceptedAtSamePose": len(entries),
                "profiles": entries,
            }
        )
    (root / "aislamiento.json").write_text(json.dumps(out, indent=2) + "\n")
    write_csv(root / "vistas-medidas.csv", view_rows)


def verify_release(root, view, release):
    """Compare reader inputs with the delivered code, and acoustics at identical probe poses."""
    rows = []
    for path in sorted((root / "final").glob(f"*/*/{view}/captura.json")):
        sub = path.parent.relative_to(root / "final")
        base, _, labels = sectors(root / "antes" / sub)
        candidate, gray, labs = sectors(path.parent)
        delivered, latest, final_labels = sectors(root / release / sub)
        assert np.array_equal(gray, latest) and np.array_equal(labs, final_labels), sub
        assert candidate["frames"] == delivered["frames"], sub
        changed_view_labels = 0
        for trial, shipped in zip(candidate["facStages"], delivered["facStages"], strict=True):
            for phase in ("ed", "es"):
                old_snap, new_snap = trial["result"].get(phase), shipped["result"].get(phase)
                if old_snap is None or new_snap is None:
                    assert old_snap is new_snap, (sub, phase)
                    continue
                changed_view_labels += old_snap.get("viewId") != new_snap.get("viewId")
                for key in ("viewId", "viewScore"):
                    old_snap.pop(key, None)
                    new_snap.pop(key, None)
            assert trial == shipped, sub
        isolated = root / "acustica-mismo-plano" / sub
        if isolated.exists():
            acoustic, _, acoustic_labels = sectors(isolated)
        else:
            acoustic, acoustic_labels = delivered, final_labels
        assert base["ctrl"] == acoustic["ctrl"] and np.array_equal(labels, acoustic_labels), sub
        for old, new in zip(base["facStages"], acoustic["facStages"], strict=True):
            a, b = old["result"], new["result"]
            assert a["ok"] == b["ok"] and a.get("reason") == b.get("reason"), sub
            if a["ok"]:
                assert a["facPct"] == b["facPct"], sub
                for phase in ("ed", "es"):
                    for field in ("frameId", "contourPx", "areaCm2", "longAxisCm", "phase"):
                        assert a[phase][field] == b[phase][field], (sub, phase, field)
        rows.append(dict(case=base["id"], anatomy=base["anatomy"], view=view,
                         frames=len(gray), identicalReaderPixels=True, identicalReaderMeasures=True,
                         samePoseBloodAndTissue=True, samePoseFACSystolicAndDiastolicContours=True,
                         presetChanged=base["ctrl"] != delivered["ctrl"],
                         updatedViewLabels=changed_view_labels))
    assert len(rows) == 20
    write_csv(root / "entrega-verificada.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--movies", action="store_true")
    parser.add_argument("--view", choices=("a4c", "rv-focused"), default="rv-focused")
    parser.add_argument("--verify-release", action="store_true")
    parser.add_argument(
        "--release",
        default="entrega",
        help="Folder containing the shipped-source recapture",
    )
    parser.add_argument(
        "--isolate",
        action="store_true",
        help="Verify the acoustic-only acquisition and the final shipped code",
    )
    args = parser.parse_args()
    if args.verify_release:
        verify_release(args.root, args.view, args.release)
    elif args.isolate:
        check_isolated(args.root, args.release)
    else:
        summaries(args.root, args.movies, args.view)
