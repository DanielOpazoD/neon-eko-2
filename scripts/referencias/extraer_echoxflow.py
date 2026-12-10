"""Download pinned public TAR ranges from EchoXFlow and decode the spectral arrays and clinician's traces."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
from numcodecs import get_codec


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blocks(data):
    """A byte range can end inside the next TAR entry. Keep only complete regular members."""
    contents = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        try:
            for entry in tar:
                end = entry.offset_data + entry.size
                if end > len(data):
                    break
                if entry.isfile():
                    contents[entry.name] = data[entry.offset_data:end]
                elif entry.islnk():
                    contents[entry.name] = entry.linkname
        except tarfile.ReadError:
            pass
    return contents


def array(path, metadata, members):
    layout = metadata[path + "/.zarray"]
    chunks = layout["chunks"]
    shape = layout["shape"]
    result = np.empty(shape, dtype=layout["dtype"])
    codec = get_codec(layout["compressor"]) if layout["compressor"] else None
    for coords in np.ndindex(*(math.ceil(s / c) for s, c in zip(shape, chunks))):
        chunk = members[path + "/" + ".".join(map(str, coords))]
        values = codec.decode(chunk) if codec else chunk
        values = np.frombuffer(values, dtype=layout["dtype"]).reshape(chunks, order=layout["order"])
        region = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(coords, chunks, shape))
        extent = tuple(slice(0, r.stop - r.start) for r in region)
        result[region] = values[extent]
    return result


def annotations(document):
    """Match the root-first tree lookup in echoxflow.manifest.annotation_documents."""
    yield from document.get("annotations", [])
    for child in document.get("merged_documents", []):
        yield from annotations(child)


def export(data, record, out, supplemental=None):
    prefix = f"exams/{record['exam_id']}/{record['recording_id']}.zarr/"
    collected = {**(supplemental or {}), **blocks(data)}
    members = {}
    for key, item in collected.items():
        if not key.startswith(prefix):
            continue
        # These uncompressed TARs share identical Zarr chunks through POSIX hard links.
        if isinstance(item, str):
            item = collected.get(item)
        if isinstance(item, bytes):
            members[key[len(prefix):]] = item
    metadata = json.loads(members[".zmetadata"])["metadata"]
    attrs = metadata[".zattrs"]
    if (attrs["recording_id"], attrs["exam_id"]) != (record["recording_id"], record["exam_id"]):
        raise ValueError("Zarr identity mismatch")
    doc = attrs["recording_manifest"]
    stream = next(t for t in doc["tracks"] if t["data"]["zarr_path"] == "data/" + record["content_type"])
    def read(ref):
        return array(ref["zarr_path"], metadata, members)

    image = read(stream["data"])
    time = read(stream["timestamps"])
    cal = stream["spectral_calibration"]
    baseline, nyquist = read(cal["baseline_fraction"]), read(cal["nyquist_mps"])
    angle = read(cal["angle_correction_rad"])
    if image.ndim != 2 or time.shape != (len(image),) or any(
        a.shape != time.shape for a in (baseline, nyquist, angle)
    ):
        raise ValueError("Missing or mis-sized native spectral clock or calibration")
    valid = np.isfinite(baseline) & (baseline >= 0) & (baseline <= 1) & np.isfinite(nyquist) & (nyquist > 0)
    rows = (np.arange(image.shape[1], dtype=np.float64) + 0.5) / image.shape[1]
    # Official echoxflow.spectral.column_velocity_axes, row centres. Native correction status is unknown.
    velocities = 2 * nyquist[None, :] * (baseline[None, :] - rows[:, None])
    velocities[:, ~valid] = np.nan
    constant = np.all(valid) and np.all(baseline == baseline[0]) and np.all(nyquist == nyquist[0])
    spectrum = dict(raster=image.T, t_s=time, v_mps=velocities[:, 0] if constant else velocities,
                    baseline_fraction=baseline, nyquist_mps=nyquist, angle_correction_rad=angle)
    folder = out / record["recording_id"]
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "spectrum.npz", **spectrum)
    traces = []
    for a in annotations(doc):
        links = a.get("links", {})
        if a["kind"] != "measurement" or links.get("measure_id") != record["measure_id"]:
            continue
        if links.get("geometry_kind") != "polyline":
            continue
        value = a["value"]
        points = read(value)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(value)
        destination = Path(record["recording_id"]) / (value["zarr_path"].replace("/", "__") + ".npz")
        np.savez_compressed(out / destination, trace_t_s=points[:, 0], trace_v_mps=points[:, 1])
        traces.append(dict(path=destination.as_posix(), sourcePath=value["zarr_path"], points=len(points),
                           links={k: links.get(k) for k in ("measure_id", "geometry_kind", "init_from_cad", "clock_basis",
                                  "velocity_reference", "time_resolution_status", "angle_correction_applied")}))
    if not traces:
        raise ValueError("Missing explicit spectral tracing for " + record["recording_id"])
    return dict(exam_id=attrs["exam_id"], recording_id=attrs["recording_id"], mode=record["mode"],
                spectrum=(Path(record["recording_id"]) / "spectrum.npz").as_posix(), traces=traces,
                decodedSpectrumSha256=sha(image.tobytes()), sourceArrayId=metadata[stream["data"]["zarr_path"] + "/.zattrs"]["data_sha256"],
                timeUnit="s", velocityUnit="m/s", rasterUnit=metadata[stream["data"]["zarr_path"] + "/.zattrs"]["units"],
                calibration="constant" if constant else "per-column", calibratedColumns=int(valid.sum()),
                sampling_controls=stream.get("sampling_controls", {}), nativeShape=list(image.shape))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--cache", type=Path, required=True)
    args = ap.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    dataset = json.loads(args.manifest.read_text())
    sources = []
    supplemental = {}
    for r in dataset.get("supplementalRanges", []) + dataset["records"]:
        start, stop = r["byte_range"]
        key = f"{r['exam_id']}-{start}-{stop}.range"
        cached = args.cache / key
        if cached.exists():
            data = cached.read_bytes()
        else:
            url = f"{dataset['baseUrl']}/resolve/{dataset['revision']}/exams/{r['exam_id']}.tar?byte_range={start}-{stop}"
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop}"})
            with urllib.request.urlopen(req, timeout=120) as response:
                if response.status != 206 or not response.headers["Content-Range"].startswith(f"bytes {start}-{stop}/"):
                    raise ValueError("Source did not honour requested byte range")
                data = response.read(stop-start+2)
            if sha(data) == r["range_sha256"]:
                cached.write_bytes(data)
        if len(data) != stop-start+1 or sha(data) != r["range_sha256"]:
            raise ValueError("Byte range verification failed for " + key)
        supplemental.update(blocks(data))
        if "recording_id" in r:
            sources.append((data, r))
    rows = [export(data, r, args.output, supplemental) for data, r in sources]
    (args.output / "index.json").write_text(json.dumps({"records": rows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
