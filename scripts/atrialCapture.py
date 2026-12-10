"""Recorded B-mode pixels, co-acquired polar labels and projected clinical contours."""

import gzip
import json
import numpy as np
from matplotlib.path import Path as Polygon
from PIL import Image, ImageDraw
from scipy import ndimage as nd

cyan, gold = (88, 244, 212), (255, 203, 102)


def rounded(v):
    return round(float(v), 4)


def largest(mask):
    ids, n = nd.label(mask)
    if n <= 1:
        return mask
    return ids == np.argmax(np.bincount(ids.ravel())[1:]) + 1


class Track:
    def __init__(self, folder, side="la"):
        self.body = 11 if side == "ra" else 9
        self.accessories = [24, 42, 39, 52] if side == "ra" else [37, 38]
        self.d = json.loads((folder / "captura.json").read_text())
        p = self.d["polar"]
        self.s = s = self.d["sector"]
        h, w = s["height"], s["width"]
        l, n = p["lines"], p["samples"]
        self.l = l
        self.n = n
        a = np.frombuffer(
            gzip.decompress((folder / "sectores.gz").read_bytes()), np.uint8
        ).reshape(-1, h * w + l * n)
        self.gray = a[:, : w * h].reshape(-1, h, w)
        self.polar = a[:, w * h :].reshape(-1, l, n)
        yy, xx = np.indices((h, w))
        x = (xx - s["apexX"]) / s["pxPerCm"] * (-1 if s["invertLR"] else 1)
        y = (yy - s["apexY"]) / s["pxPerCm"]
        li = np.floor((np.arctan2(x, y) / p["sectorRad"] + 0.5) * l).astype(int)
        ri = np.floor(np.hypot(x, y) / p["depthCm"] * n).astype(int)
        valid = (li >= 0) & (li < l) & (ri >= 0) & (ri < n)
        self.labels = np.where(
            valid, self.polar[:, li.clip(0, l - 1), ri.clip(0, n - 1)], 0
        )
        th = ((np.arange(l) + 0.5) / l - 0.5) * p["sectorRad"]
        rr = (np.arange(n) + 0.5) * p["depthCm"] / n
        px = s["apexX"] + s["pxPerCm"] * np.sin(th[:, None]) * rr * (
            -1 if s["invertLR"] else 1
        )
        py = s["apexY"] + s["pxPerCm"] * np.cos(th[:, None]) * rr
        self.points = np.stack((px.ravel(), py.ravel()), axis=1)
        self.area = np.broadcast_to(
            rr * (p["depthCm"] / n) * (p["sectorRad"] / l), (l, n)
        ).ravel()
        self.apical = self.d["view"] in (
            ("ra-focused", "a4c", "rv-focused") if side == "ra" else ("a4c", "a2c")
        )

    def nearest(self, phase):
        return min(
            range(19),
            key=lambda i: abs((self.d["frames"][i]["phase"] - phase + 0.5) % 1 - 0.5),
        )

    def mark(self, name):
        return self.nearest(0 if name == "ed" else self.d["frames"][0]["es"] - 0.008)

    def image(self, i, clinical=True):
        f = self.d["frames"][i]
        la = self.labels[i] == self.body
        rgb = np.repeat(self.gray[i, :, :, None], 3, axis=2)
        im = Image.fromarray(rgb)
        contour = f.get("contour")
        if clinical and self.apical and contour and contour[0]["x"] is not None:
            poly = [(p["x"], p["y"]) for p in contour]
            ImageDraw.Draw(im).line(poly + [poly[0]], fill=cyan, width=2)
        else:
            edge = la ^ nd.binary_erosion(la)
            rgb[nd.binary_dilation(edge, iterations=1)] = (
                cyan if self.apical and not clinical else gold
            )
            im = Image.fromarray(rgb)
        return im

    def clinical_metrics(self):
        auto = self.d["automatic"]
        if not auto["ok"]:
            return dict(autorizada=False, cobertura="", precision="", accesorios_cm2="")
        i = next(i for i, f in enumerate(self.d["frames"]) if f["id"] == auto["frame"])
        poly = np.array([(p["x"], p["y"]) for p in auto["contour"]])
        lo = poly.min(axis=0)
        hi = poly.max(axis=0)
        use = np.all((self.points >= lo) & (self.points <= hi), axis=1)
        inside = np.zeros(self.area.size, bool)
        inside[use] = Polygon(poly).contains_points(self.points[use], radius=1e-7)
        lab = self.polar[i].ravel()
        la = lab == self.body
        overlap = self.area[la & inside].sum()
        return dict(
            autorizada=True,
            cobertura=rounded(overlap / self.area[la].sum()),
            precision=rounded(overlap / self.area[inside].sum()),
            accesorios_cm2=rounded(
                self.area[inside & np.isin(lab, self.accessories)].sum()
            ),
        )


def roof_width(la, lv):
    """Relative transverse width of the distal 80–90% of the LA, measured along the LV→LA centroid axis."""
    y, x = np.nonzero(la)
    vy, vx = np.nonzero(lv)
    if len(x) < 100 or not len(vx):
        return np.nan
    points = np.stack((x - x.mean(), y - y.mean()))
    axis = np.array([x.mean() - vx.mean(), y.mean() - vy.mean()])
    axis /= np.linalg.norm(axis)
    t = axis @ points
    w = np.array([-axis[1], axis[0]]) @ points
    u = (t - t.min()) / (t.max() - t.min())
    widths = []
    for edge in np.arange(20) / 20:
        section = w[(u >= edge) & (u < edge + 0.05)]
        widths.append(np.ptp(section) + 1 if len(section) > 1 else 0)
    return np.mean(widths[16:18]) / max(widths)
