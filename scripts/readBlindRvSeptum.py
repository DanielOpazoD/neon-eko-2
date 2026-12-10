"""Submit only anonymized synthetic A/B sheets to Claude Code and retain the reader's verbatim response."""

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "claude-fable-5-2"
PROMPT = """Eres el lector visual independiente de pares de ecocardiografía sintética de un simulador. En cada estudio hay cuatro posiciones P1-P4. Para cada posición las filas A y B son el mismo momento de adquisición. Se han ocultado diagnóstico, versión, lado asignado y contornos. Algunas imágenes pueden ser indistinguibles. Observa TODO el latido en orden en las láminas c1 (P1/P2) y c2 (P3/P4) y amplía mentalmente la lámina s con el mismo instante sistólico para A y B. Evalúa la cara del septo que limita con la sangre del VD, a la izquierda de la pantalla, especialmente cuando acaba la sístole. No traces la cara izquierda del tabique junto al VI. Sigue el ápex y ambas inserciones tricuspídeas en el cine. Marca cuándo pierdes el límite y si lo recuperas en el mismo latido. No supongas que la versión más brillante es mejor: distingue un límite creíble de una línea artificial. Elige A, B, igual o no valorable en cada par. Si las copias te resultan idénticas, elige igual y marca idéntica coordenada en ambas. En cada foto sistólica de la lámina s, lee la coordenada horizontal x de la interfaz sangre VD–septo a la altura de las dos flechas fuera de la imagen, usando el eje de píxeles de ARRIBA de esa foto (no las coordenadas de la lámina). Si no distingues la interfaz, indica null para ese x. El eje abarca de 96 a 345. No te estoy dando un valor de FAC. Devuelve SOLO un objeto JSON por códigos de estudio. Cada código mapea a una lista ordenada de exactamente cuatro objetos con los campos p (1,2,3,4), preferencia ('A','B','igual','no valorable'), xA y xB (número o null), primerDudosoA y primerDudosoB (número de fotograma local empezando en 1, null si el borde siempre es visible), y motivo (una frase breve sobre la estructura, fase y recuperación). Compara lo que ves en las secuencias; no consultes datos o herramientas externas."""


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def main(root):
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    reader = root / "ciego/lector"
    out = root / "ciego/fable"
    out.mkdir(exist_ok=True)
    codes = sorted(p.name.split("-")[0] for p in reader.glob("*-s.png"))
    assert len(codes) == 20 and len(set(codes)) == 20
    jobs = [codes[i : i + 4] for i in range(0, len(codes), 4)]
    cli = shutil.which("claude") or str(Path.home() / ".local/bin/claude")

    def call(batch):
        name = "lote-" + str(jobs.index(batch) + 1)
        result_path = out / (name + ".json")
        if result_path.exists():
            return json.loads(result_path.read_text())
        blocks = [{"type": "text", "text": PROMPT}]
        hashes = {}
        for code in batch:
            for suffix in ("c1.jpg", "c2.jpg", "s.png"):
                path = reader / (code + "-" + suffix)
                content = path.read_bytes()
                hashes[path.name] = hashlib.sha256(content).hexdigest()
                blocks.extend(
                    [
                        {"type": "text", "text": path.name},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png"
                                if suffix.endswith(".png")
                                else "image/jpeg",
                                "data": base64.b64encode(content).decode(),
                            },
                        },
                    ]
                )
        write(
            out / (name + "-entrada.json"),
            {
                "modelo": MODEL,
                "esfuerzo": "xhigh",
                "instruccion": PROMPT,
                "sha256": hashes,
            },
        )
        packet = {
            "type": "user",
            "session_id": "",
            "parent_tool_use_id": None,
            "message": {"role": "user", "content": blocks},
        }
        args = [
            cli,
            *(["--bare"] if api_key else ["--setting-sources", "", "--disable-slash-commands"]),
            "-p",
            "--model",
            MODEL,
            "--effort",
            "xhigh",
            "--tools",
            "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--system-prompt",
            "Eres exclusivamente el lector ciego de los pares sintéticos adjuntos.",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
        ]
        with tempfile.TemporaryDirectory(prefix="eko-lector-ciego-") as isolated:
            env = {
                **os.environ,
                **({"CLAUDE_CONFIG_DIR": isolated} if api_key else {}),
                "ANTHROPIC_BASE_URL": "https://api.anthropic.com",
                "CLAUDE_CODE_EFFORT_LEVEL": "xhigh",
                "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
                "DISABLE_TELEMETRY": "1",
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            }
            print("Leyendo " + name, flush=True)
            task = subprocess.run(
                args,
                input=json.dumps(packet) + "\n",
                text=True,
                capture_output=True,
                env=env,
                cwd=isolated,
                timeout=2400,
                check=False,
            )
        events = [json.loads(l) for l in task.stdout.splitlines() if l.startswith("{")]
        done = next((v for v in reversed(events) if v.get("type") == "result"), {})
        models = sorted(
            {
                v["message"]["model"]
                for v in events
                if v.get("type") == "assistant" and v.get("message", {}).get("model")
            }
        )
        if task.returncode or done.get("is_error") or models != [MODEL]:
            error = str(
                done.get("result") or "Error en el proceso de Claude Code."
            )
            if api_key:
                error = error.replace(api_key, "[omitida]")
            raise RuntimeError(f"{name}: {error[:280]}")
        answer = done["result"]
        (out / (name + "-original.md")).write_text(answer + "\n")
        write(
            out / (name + "-recibo.json"),
            {
                "modelos": models,
                "esfuerzo": "xhigh",
                "usd": done.get("total_cost_usd"),
                "duracionMs": done.get("duration_ms"),
                "uso": done.get("usage"),
            },
        )
        obj = json.loads(re.search(r"\{.*\}", answer, re.DOTALL).group())
        assert set(obj) == set(batch)
        for stages in obj.values():
            assert [s["p"] for s in stages] == [1, 2, 3, 4]
            for s in stages:
                assert s["preferencia"] in ["A", "B", "igual", "no valorable"]
                assert all(s[k] is None or 96 <= s[k] <= 345 for k in ("xA", "xB"))
        write(result_path, obj)
        print("Recibido " + name, flush=True)
        return obj

    first = call(jobs[0])
    with ThreadPoolExecutor(max_workers=2) as executor:
        for result in executor.map(call, jobs[1:]):
            first.update(result)
    write(out / "lecturas.json", first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root.resolve())
