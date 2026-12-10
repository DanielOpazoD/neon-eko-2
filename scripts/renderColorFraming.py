"""Synchronize native Doppler cines by acquisition time. Each panel holds its last acquisition."""
import argparse
import bisect
import json
import math
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw
from renderColorJet import font


def render(first, second, output, still_ms=None, detail=False, reference=None, before_label=None):
    folders = [reference, first, second] if reference else [first, second]
    names = (("Referencia elegida", before_label or "Versión de cola azul", "Actual") if reference
             else (before_label or "Antes", "Después"))
    studies = [json.loads((directory / "serie.json").read_text()) for directory in folders]
    before = studies[-2]
    for study in studies:
        assert all(before[key] == study[key] for key in ("id", "anatomy", "probes", "settings", "dt"))
        assert {k: v for k, v in before["originalColor"].items() if k != "parallelReceive"} == {
            k: v for k, v in study["originalColor"].items() if k != "parallelReceive"}
    w, h = before["width"], before["height"]
    nyquist = f'{before["originalColor"]["scaleMps"]:.2f}'.replace(".", ",")
    gain = f'{before["originalColor"]["gainDb"]:g}'.replace(".", ",")
    output.parent.mkdir(parents=True, exist_ok=True)
    if detail:
        # Freeze the crop for the whole sweep, including tilt and return. A moving
        # crop would disguise changes in tip location as the valve moves.
        pts = []
        for row in before["frames"]:
            g = row["geometry"]
            for along in (0, 5.5):
                pts.append((g["x"] + along*g["ux"]*g["px"], g["y"] + along*g["uy"]*g["px"]))
        pad = 1.5 * before["frames"][0]["geometry"]["px"]
        xs, ys = zip(*pts)
        cx, cy = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
        scale = max((max(xs)-min(xs)+2*pad)/w, (max(ys)-min(ys)+2*pad)/h)
        fixed_crop = tuple(round(v) for v in (cx-scale*w/2, cy-scale*h/2, cx+scale*w/2, cy+scale*h/2))

    def compose(rows, zoom=False):
        canvas = Image.new("RGB", (len(folders) * (w + 4) - 4, h + 80), "#101820")
        draw = ImageDraw.Draw(canvas)
        for side, (row, folder, label) in enumerate(zip(rows, folders, names)):
            pic = Image.open(folder / row["file"]).convert("RGB")
            # Outline only the acquired angular edges. Both have the same scan-conversion mapping.
            scene = row["geometry"]
            apex = (w / 2, 14)
            pen = ImageDraw.Draw(pic)
            for angle in (() if detail else (row["framing"]["lo"], row["framing"]["hi"])):
                for tenth in range(math.ceil(before["color"]["boxRMinCm"] * 10), int(before["color"]["boxRMaxCm"] * 10), 4):
                    pts = [(apex[0]+r*scene["px"]*math.sin(angle), apex[1]+r*scene["px"]*math.cos(angle))
                           for r in (tenth / 10, tenth / 10 + 0.17)]
                    pen.line(pts, fill="#9ea8af", width=1)
            if detail:
                pic = pic.crop(fixed_crop).resize((w,h),Image.Resampling.BICUBIC)
            elif zoom:
                g = rows[0]["geometry"]
                x, y = round(g["x"]), round(g["y"])
                pic = pic.crop((x-128,y-64,x+72,y+96)).resize((w,h),Image.Resampling.BICUBIC)
            x = side * (w+4)
            canvas.paste(pic,(x,38))
            draw.text((x+12,9), f'{label}  ·  {1000*row["phase"]*row["rr"]:.0f} ms', font=font(19),fill="white")
        maneuver = ("Centro", "+4°", "−4°", "Regreso al centro")[rows[0]["station"]]
        note = "Ampliación fija del mismo sector" if detail else "Los trazos indican los bordes de cada caja"
        draw.text((12,h+49),f"{maneuver}   ·   Nyquist ±{nyquist} m/s   ·   Ganancia {gain} dB   ·   {note}",font=font(17),fill="white")
        return canvas

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        listing = ["ffconcat version 1.0"]
        best = None
        fallback = None
        index = 0
        for station in range(4):
            frames = [[r for r in s["frames"] if r["station"] == station] for s in studies]
            times = [[round(r["time"], 8) for r in group] for group in frames]
            start, stop = max(t[0] for t in times), min(t[-1] for t in times)
            union = sorted({t for clock in times for t in clock if start <= t <= stop})
            for i, t in enumerate(union):
                rows = [group[bisect.bisect_right(clock,t)-1] for group,clock in zip(frames,times)]
                name=f"{index:05d}.png"
                compose(rows).save(tmp/name)
                if station in (0,3) and all(abs(r["time"]-t)<1e-7 for r in rows):
                    if fallback is None:
                        fallback = rows
                    elapsed = 1000 * rows[0]["phase"] * rows[0]["rr"]
                    if still_ms is not None or min(r["q"] for r in rows) > 1:
                        score = -abs(elapsed - still_ms) if still_ms is not None else rows[-1]["framing"]["distal"] - rows[-2]["framing"]["distal"]
                        if best is None or score > best[0]:
                            best = (score, rows)
                delay=union[i+1]-t if i+1<len(union) else before["dt"]
                listing.extend((f"file {name}","option framerate 120",f"duration {delay:.8f}"))
                index+=1
        if best or fallback:
            compose(best[1] if best else fallback, zoom=bool(best)).save(output.with_suffix(".jpg"),quality=95)
        listing.extend((f"file {name}","option framerate 120"))
        manifest=tmp/"frames.txt";manifest.write_text("\n".join(listing)+"\n")
        subprocess.run(["ffmpeg","-loglevel","error","-y","-safe","0","-f","concat","-i",str(manifest),"-vf","fps=60","-an","-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(output)],check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("before","after","out"): parser.add_argument(name,type=Path)
    parser.add_argument("--still-ms", type=float, help="Select the simultaneous native pair nearest this beat time in the central plane")
    parser.add_argument("--detail", action="store_true", help="Show the receiving side of the jet in the same fixed crop throughout the cine")
    parser.add_argument("--reference", type=Path, help="Add the selected historical acquisition as the left panel")
    parser.add_argument("--before-label", help="Label for the acquisition immediately before the change")
    args=parser.parse_args()
    render(args.before,args.after,args.out,args.still_ms,args.detail,args.reference,args.before_label)
