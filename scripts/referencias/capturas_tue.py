"""Extract frame 0 of two version-pinned PLAX cine loops. Accepts a local source directory."""
import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "cb776348203fd12ab8ba2a98107934ab66a37125"
SOURCE = f"https://raw.githubusercontent.com/open-h/Open-H-RF/{COMMIT}/datasets/tue-cardiac"
SUBJECTS = {
    2: "d3db3d0a1d32c4ef3a4a122838b9e132c17ec728ee71c413c09c9cf50eed92ad",
    6: "4125aea699901df5ec51561af2f1630cc32f46dee397c99e3e1c14b2e60c1379",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="Directory containing subject2.gif and subject6.gif")
    args = parser.parse_args()
    output = ROOT / "docs/paso-1/referencias/TUe"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for subject, digest in SUBJECTS.items():
        url = f"{SOURCE}/assets/subject{subject}_focused_harm_nb80.gif"
        if args.local:
            data = (args.local / f"subject{subject}.gif").read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Source hash mismatch: {url}")
        filename = f"plax-sujeto-{subject:03d}.png"
        with Image.open(io.BytesIO(data)) as cine:
            cine.seek(0)
            frame = cine.convert("RGB")
            frame.save(output / filename)
            records.append(dict(subject=subject, file=filename, original=url, originalSha256=digest,
                                frame=0, dimensions=list(frame.size), availableFrames=cine.n_frames,
                                pixelsSha256=hashlib.sha256(frame.tobytes()).hexdigest(),
                                use="exploración" if subject == 2 else "reservado"))
    provenance = {
        "dataset": "TU/e Cardiac RF Multi-Transmit", "authors": ["Simon Penninga", "Ruud van Sloun"],
        "license": "CC BY 4.0", "licenseUrl": "https://creativecommons.org/licenses/by/4.0/",
        "source": f"https://github.com/open-h/Open-H-RF/tree/{COMMIT}/datasets/tue-cardiac",
        "changes": "Fotograma 0 de la reconstrucción PLAX armónica enfocada publicada por los autores, extraído del GIF a PNG RGB, sin recorte ni ajuste de intensidad.",
        "scope": "Capturas de presentación. No son RF de canal ni fantomas de resolución.",
        "records": records,
    }
    (output / "procedencia.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
