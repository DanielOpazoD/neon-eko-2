"""Open the assignment after the blind reading and compare marks at the same height."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median


def save_overlay(root, code, item, readings):
    from analyzeRvFac import font, sectors
    from PIL import Image, ImageDraw
    from prepareBlindRvSeptum import trace_file

    case, anatomy = item["case"], item["anatomy"]
    board = Image.new("RGB", (1220, 740), "#111a23")
    draw = ImageDraw.Draw(board)
    teal, orange = "#5aebcd", "#ffae58"
    for arm, version in enumerate(["antes", "final"]):
        folder = root / version / case / anatomy / item.get("view", "rv-focused")
        data, gray, _ = sectors(folder)
        tracks = trace_file(folder)
        if arm == 0:
            name = "analítica" if anatomy == "analytic" else "Rodero"
            draw.text(
                (12, 8), data["title"] + " · " + name, font=font(21), fill="white"
            )
            draw.text((1110, 10), code, font=font(16), fill="white")
            draw.text((12, 42), "Borde automático del VD", font=font(16), fill=teal)
            draw.text(
                (250, 42),
                "×  Marca sistólica de Fable en ciego",
                font=font(16),
                fill=orange,
            )
        for col, (pos, result) in enumerate(zip(item["stages"], readings, strict=True)):
            i, y = pos["esFrame"], pos["y"]
            assert pos["position"] == result["stage"]
            ox, oy = 12 + col * 304, 103 + arm * 335
            if arm == 0:
                title = ("Vuelta a 0°" if col == 3 else f"{pos['tilt']:+g}°").replace(
                    "+0", "0"
                )
                draw.text((ox, 73), title, font=font(19), fill="white")
            pic = Image.fromarray(gray[i]).convert("RGB")
            annot = ImageDraw.Draw(pic)
            if tracks[i]:
                points = [tuple(p) for p in tracks[i]]
                annot.line(points + [points[0]], fill=teal, width=1)
            ref, mark = result[version + "RefX"], result[version + "X"]
            if ref is not None:
                annot.ellipse((ref - 2, y - 2, ref + 2, y + 2), fill=teal)
            if mark is not None:
                annot.line((mark - 3, y - 3, mark + 3, y + 3), fill=orange, width=2)
                annot.line((mark - 3, y + 3, mark + 3, y - 3), fill=orange, width=2)
            board.paste(
                pic.crop((96, 35, 346, 270)).resize(
                    (290, 273), Image.Resampling.LANCZOS
                ),
                (ox, oy),
            )
            label = "Antes" if arm == 0 else "Ajustado"
            delta = result[version + "Mm"]
            note = "Sin marca de Fable" if mark is None else "Contorno incompleto"
            if delta is not None:
                note = f"Distancia horizontal {abs(delta):.1f} mm".replace(".", ",")
            draw.text((ox, oy + 278), label + " · " + note, font=font(14), fill="white")
    folder = root / "ciego/relectura"
    folder.mkdir(exist_ok=True)
    board.save(folder / f"{case}-{anatomy}.png", optimize=True)


def score(root, overlays=False):
    key = json.loads((root / "ciego/coordinacion/clave.json").read_text())
    out = root / "ciego/fable"
    answers = json.loads((out / "lecturas.json").read_text())
    assert set(key) == set(answers)
    rows = []
    for code, item in key.items():
        study = []
        for pos, reply in zip(item["stages"], answers[code], strict=True):
            assert pos["position"] == reply["p"]
            left = pos["aIs"] == "antes"
            chosen = reply["preferencia"]
            pick = {"A": pos["aIs"], "B": "final" if left else "antes"}.get(
                chosen, chosen
            )
            row = {
                "case": item["case"],
                "anatomy": item["anatomy"],
                "stage": pos["position"],
                "tilt": pos["tilt"],
                "code": code,
                "preference": pick,
                "y": pos["y"],
                "reason": reply["motivo"],
            }
            for version, arm, label in [
                ("antes", "A" if left else "B", "oldSeptumX"),
                ("final", "B" if left else "A", "newSeptumX"),
            ]:
                mark = reply["x" + arm]
                ref = pos[label]
                row[version + "X"] = mark
                row[version + "RefX"] = ref
                row[version + "Mm"] = (
                    10 * (mark - ref) / pos["pxPerCm"]
                    if mark is not None and ref is not None
                    else None
                )
                row[version + "Dudoso"] = reply["primerDudoso" + arm]
            rows.append(row)
            study.append(row)
        if overlays:
            save_overlay(root, code, item, study)
    with (out / "comparacion.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for anatomy in ["analytic", "rodero"]:
        subset = [r for r in rows if r["anatomy"] == anatomy]
        paired = [
            r for r in subset if r["antesMm"] is not None and r["finalMm"] is not None
        ]
        summary[anatomy] = {
            "pairs": len(subset),
            "preferences": dict(Counter(r["preference"] for r in subset)),
            "pairedMarks": len(paired),
            "medianAbsBeforeMm": median(abs(r["antesMm"]) for r in paired)
            if paired
            else None,
            "medianAbsAfterMm": median(abs(r["finalMm"]) for r in paired)
            if paired
            else None,
            "markedBefore": sum(r["antesX"] is not None for r in subset),
            "markedAfter": sum(r["finalX"] is not None for r in subset),
            "beatsWithDoubtBefore": sum(r["antesDudoso"] is not None for r in subset),
            "beatsWithDoubtAfter": sum(r["finalDudoso"] is not None for r in subset),
        }
    receipts = [json.loads(p.read_text()) for p in out.glob("*-recibo.json")]
    summary["requests"] = len(receipts)
    summary["usd"] = sum(r["usd"] for r in receipts)
    (out / "resumen.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--overlays",
        action="store_true",
        help="Render the unblinded marks over the reference in the same images",
    )
    args = parser.parse_args()
    print(json.dumps(score(args.root, args.overlays), ensure_ascii=False, indent=2))
