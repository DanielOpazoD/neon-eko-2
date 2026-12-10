"""Unmarked, matched B-mode movies and independent gray-level readings in the atrial wall."""
import argparse
import csv
import html
import json
import subprocess
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from atrialCapture import Track

args = argparse.ArgumentParser()
for key in ("before_apical", "before_plax", "after", "out"):
    args.add_argument(key, type=Path)
args.add_argument("--detail-case", default="normal-excellent-window")
paths = args.parse_args()
out = paths.out
font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 16)
small = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 13)
rows = []
fixed_lv = []
links = []


def chamber_run(row, label, minimum):
    positions = np.flatnonzero(row == label)
    if len(positions) < minimum:
        return None
    spans = np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1)
    region = max(spans, key=len)
    return (region[0], region[-1]) if len(region) >= minimum else None


def wall_rows(t, i):
    """For each resolvable row of both reservoirs, compare septal tissue with adjacent blood."""
    lab, gray = t.labels[i], t.gray[i]
    p = t.s["pxPerCm"]
    levels = {}
    for y in np.flatnonzero((lab == 9).any(1) & (lab == 11).any(1)):
        la = chamber_run(lab[y], 9, int(np.ceil(0.45 * p)))
        ra = chamber_run(lab[y], 11, int(np.ceil(0.45 * p)))
        if not la or not ra:
            continue
        left, right = sorted([la, ra])
        l, r = left[1], right[0]
        if not 1 < r - l <= 2 * p:
            continue
        labels = lab[y, l + 1:r]
        tissue = np.isin(labels, (10, 12, 31))
        if not tissue.any():
            continue
        near = max(1, round(0.12 * p))
        far = max(near + 1, round(0.45 * p))
        blood = np.r_[gray[y, max(left[0], l - far):l - near + 1],
                      gray[y, r + near:min(right[1] + 1, r + far + 1)]]
        if len(blood):
            levels[int(y)] = float(np.percentile(gray[y, l + 1:r][tissue], 75) - np.median(blood))
    return levels


def fixed_diameters(a, b):
    """Reuse each previous ventricular caliper line in both acquired polar sectors."""
    for stage, station in enumerate(a.d["viewStages"]):
        for m in station["result"]["plax"].get("calipers", []):
            if m["measurementId"] not in ("lv-edd", "lv-esd"):
                continue
            index = next(i for i, f in enumerate(a.d["frames"]) if f["id"] == m["frameId"])
            start, end = (np.array([pt["x"], pt["y"]]) for pt in (m["aPx"], m["bPx"]))
            unit = (end - start) / np.linalg.norm(end - start)
            px = a.s["pxPerCm"]
            sample = np.arange(-0.6, np.linalg.norm(end - start) / px + 0.6, 0.01)
            x, y = ((start + sample[:, None] * px * unit - [a.s["apexX"], a.s["apexY"]]) / px).T
            if a.s["invertLR"]:
                x = -x
            p = a.d["polar"]
            line = np.floor((np.arctan2(x, y) / p["sectorRad"] + 0.5) * a.l).astype(int).clip(0, a.l - 1)
            depth = np.floor(np.hypot(x, y) / p["depthCm"] * a.n).astype(int).clip(0, a.n - 1)
            diameters = []
            for track in (a, b):
                # Same ventricular blood, papillary and chordal labels as the clinical transect.
                cells = np.flatnonzero(np.isin(track.polar[index, line, depth], [1, 20, 35]))
                spans = np.split(cells, np.flatnonzero(np.diff(cells) != 1) + 1)
                diameters.append(round(0.01 * max(map(len, spans)), 2) if len(cells) else None)
            yield dict(caso=a.d["id"], anatomia=a.d["anatomy"], etapa=stage, grados=station["degrees"],
                       cuadro=m["frameId"], medida=m["measurementId"], antes=diameters[0], despues=diameters[1])


def show_pair(a, b, i, doc, detail):
    f = a.d["frames"][i]
    width = a.s["width"]
    height = min(a.s["height"], 2 * int(np.ceil((a.s["apexY"] + a.s["depthCm"] * a.s["pxPerCm"] + 2) / 2)))
    zoom_h = 244 if detail else 0
    canvas = Image.new("RGB", (width * 2, height + 68 + zoom_h), "#131b24")
    d = ImageDraw.Draw(canvas)
    d.text((12, 6), "ANTES", font=font, fill="#f1f3f4")
    d.text((width + 12, 6), "DESPUÉS", font=font, fill="#f1f3f4")
    for k, t in enumerate([a, b]):
        source = Image.fromarray(t.gray[i])
        canvas.paste(source.crop((0, 0, width, height)), (k * width, 31))
        if detail:
            # Same detector coordinates and interpolation in both columns, at every instant.
            region = source.crop((153, 176, 305, 287)).resize((304, 222), Image.Resampling.BILINEAR)
            canvas.paste(region, (k * width + (width - region.width) // 2, height + 53))
            d.text((k * width + 12, height + 33), "Detalle auricular ×2", font=small, fill="#d7dfe5")
    d.text((12, height + 42 + zoom_h),
           f"{doc}    {f['tilt']:+g}°    Ciclo {100 * f['phase']:.0f} %    Cuadro {f['id']}",
           font=small, fill="#edf1f5")
    return canvas


def cine(target, a, b, title, detail=False):
    target.parent.mkdir(parents=True, exist_ok=True)
    first = show_pair(a, b, 0, title, detail)
    with subprocess.Popen([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
        f"{first.width}x{first.height}", "-framerate", "15", "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target),
    ], stdin=subprocess.PIPE) as proc:
        for i in range(len(a.gray)):
            proc.stdin.write(show_pair(a, b, i, title, detail).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(str(target))


for record in json.loads((out / "latidos.json").read_text()):
    case, anatomy, view = (record[k] for k in ("id", "anatomy", "view"))
    key = Path(case, anatomy, view)
    a = Track((paths.before_plax if view == "plax" else paths.before_apical) / key)
    b = Track(paths.after / key)
    title = f"{'PLAX' if view == 'plax' else 'A4C'}   ·   {a.d['title']}   ·   {anatomy}"
    target = Path("cines", case, anatomy, view + ".mp4")
    detail = case == paths.detail_case and anatomy == "rodero" and view == "a4c"
    cine(out / target, a, b, title, detail)
    links.append((a.d["title"], anatomy, view, str(target)))
    if detail:
        centre = record["stages"][0]
        show_pair(a, b, centre["es"], title, True).save(out / "apical-telesistole.jpg", quality=96)
    if view == "plax":
        fixed_lv.extend(fixed_diameters(a, b))
        continue
    for stage in record["stages"]:
        for i in stage["beat"]:
            before, after = wall_rows(a, i), wall_rows(b, i)
            shared = sorted(before.keys() & after.keys())
            # Trim the AV insertions and the atrial roof using the same detector rows in each version.
            if shared:
                low, high = np.quantile(shared, [0.2, 0.8])
                shared = [y for y in shared if low <= y <= high]
            valid = len(shared) >= max(4, round(0.3 * a.s["pxPerCm"]))
            rows.append(dict(caso=case, anatomia=anatomy, etapa=stage["stage"], grados=stage["tilt"],
                             cuadro=a.d["frames"][i]["id"], fase=a.d["frames"][i]["phase"],
                             instante="TD" if i == stage["ed"] else "TS" if i == stage["es"] else "",
                             filas=len(shared), contrasteAntes=round(np.median([before[y] for y in shared]), 2) if valid else "",
                             contrasteDespues=round(np.median([after[y] for y in shared]), 2) if valid else ""))

for name, readings in [("contraste.csv", rows), ("diametro-vi-misma-linea.csv", fixed_lv)]:
    with (out / name).open("w") as fh:
        writer = csv.DictWriter(fh, fieldnames=readings[0])
        writer.writeheader()
        writer.writerows(readings)
body = []
for title in dict.fromkeys(v[0] for v in links):
    body.append(f'<tr><th scope="row">{html.escape(title)}</th>')
    for _, anatomy, view, href in [item for item in links if item[0] == title]:
        body.append(f'<td><a href="{href}">{html.escape(anatomy)} · {view.upper()}</a></td>')
    body.append('</tr>')
(out / "index.html").write_text("""<!doctype html><html lang="es"><meta charset="utf-8"><title>Cines emparejados</title>
<style>body{font:17px system-ui;margin:3%;color:#202932}td,th{text-align:left;padding:.6em;border-bottom:1px solid #bcc6cc}a{color:#075a8a}</style>
<h1>Latido antes y después de la corrección</h1><p>Modo B sin guías. Las dos columnas comparten sonda, fase e imagen a 15 cuadros/s.
El barrido pasa por 0°, +4°, −4° y vuelve al centro.</p><table><thead><tr><th>Caso</th><th colspan="2">Anatomía analítica</th>
<th colspan="2">Anatomía Rodero</th></tr></thead><tbody>""" + "".join(body) + "</tbody></table></html>")


def render_ct():
    import gzip

    base = out / "tc-antes.grid.json"
    if not base.exists():
        return
    data = json.loads(base.read_text())
    h = data["h"]
    shape = tuple(reversed(h["dims"]))
    def grid(name):
        return np.frombuffer(gzip.decompress((out / name).read_bytes()), np.uint8).reshape(shape)
    native = grid("tc-antes.native.gz")
    before = grid("tc-antes.fitted.gz")
    after = grid("tc-despues.fitted.gz")
    contact = np.array(np.unravel_index(data["contact"], shape)).T[:, ::-1]
    center = contact.mean(axis=0)
    def centroid(label):
        return np.array(np.nonzero(native == label)).mean(axis=1)[::-1]
    horizontal = centroid(33) - centroid(34)
    horizontal /= np.linalg.norm(horizontal)
    apical = np.array(h["landmarks"]["apex"]) - np.asarray(h["landmarks"]["mitral"])
    vertical = -(apical - horizontal * np.dot(apical, horizontal))
    vertical /= np.linalg.norm(vertical)
    yy, xx = np.indices((250, 280))
    xyz = np.rint(center + ((xx - 140) / 4 / h["voxelMm"])[:, :, None] * horizontal
                  + ((yy - 125) / 4 / h["voxelMm"])[:, :, None] * vertical).astype(int)
    x, y, z = np.moveaxis(xyz, 2, 0)
    valid = (x >= 0) & (x < shape[2]) & (y >= 0) & (y < shape[1]) & (z >= 0) & (z < shape[0])
    result = Image.new("RGB", (840, 324), "#17212b")
    draw = ImageDraw.Draw(result)
    for col, (vol, title) in enumerate([(native, "TC antes de ajustar tamaños"), (before, "Ajuste anterior"), (after, "Ajuste corregido")]):
        labels = np.zeros(x.shape, np.uint8)
        labels[valid] = vol[z[valid], y[valid], x[valid]]
        rgb = np.zeros(labels.shape + (3,), np.uint8)
        rgb[labels != 0] = [67, 79, 90]
        for lab, color in [(33, [145, 71, 94]), (34, [45, 120, 159]), (3, [230, 210, 177]), (4, [230, 210, 177])]:
            rgb[labels == lab] = color
        result.paste(Image.fromarray(rgb), (280 * col, 36))
        draw.text((280 * col + 10, 10), title, font=small, fill="white")
    draw.text((12, 297), "Mismo corte 3D · Azul: AD   Rosa: AI   Marfil: pared auricular   Negro: exterior", font=small, fill="white")
    result.save(out / "corte-tomografico.png")


render_ct()
