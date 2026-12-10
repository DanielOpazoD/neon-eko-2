"""Cross-check the exported NPZs and measured CSV with the official EchoXFlow reader."""
import argparse
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import echoxflow.spectral
from echoxflow import open_recording
from echoxflow.manifest import annotation_documents
from echoxflow.plotting.panels import _spectral_annotation_columns


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cached_members(ranges, manifest):
    """Preserve TAR hard links across different ranges of the same public exam."""
    members = {}
    for item in manifest.get('supplementalRanges', []) + manifest['records']:
        start, end = item['byte_range']
        source = ranges / f'{item["exam_id"]}-{start}-{end}.range'
        validate_range(source, start, end, item['range_sha256'])
        read_members(source, members)
    return members


def validate_range(source, start, end, checksum):
    if source.stat().st_size != end - start + 1 or digest(source) != checksum:
        raise ValueError(f'Cached TAR range differs from the manifest: {source.name}')


def read_members(source, members):
    length = source.stat().st_size
    with tarfile.open(source, mode='r:') as archive:
        try:
            for entry in archive:
                if entry.offset_data + entry.size > length:
                    break
                if entry.isfile():
                    members[entry.name] = archive.extractfile(entry).read()
                elif entry.islnk():
                    members[entry.name] = entry.linkname
        except tarfile.ReadError:
            # An HTTP range may end before the next TAR header is complete.
            pass


def assemble_store(path, prefix, members):
    with ZipFile(path, 'w') as archive:
        for name, value in members.items():
            if not name.startswith(prefix):
                continue
            while isinstance(value, str):
                value = members.get(value)
            if value is not None:
                archive.writestr(name[len(prefix):], value)


def verify_record(store, record, directory, csv_rows):
    manifest = store.group.attrs['recording_manifest']
    mode = record['mode'].upper()
    flow = 'pulsed' if mode == 'PW' else 'continuous'
    target = 'LVOT' if mode == 'PW' else 'AV'
    stream = 'data/1d_' + flow + '_wave_doppler'
    track = next(t for t in manifest['tracks'] if t['data']['zarr_path'] == stream)
    native = store.load_array(stream)
    calibration = store.spectral_metadata(stream)
    clock = store.load_array(track['timestamps']['zarr_path'])
    offsets = store.load_array(track['segment_sample_offsets']['zarr_path'])
    with np.load(directory / record['spectrum']) as exported:
        np.testing.assert_array_equal(native.T, exported['raster'])
        np.testing.assert_array_equal(clock, exported['t_s'])
        exported_axes = exported['v_mps']
        if exported_axes.ndim == 1:
            exported_axes = exported_axes[:, None]
        if not np.all(np.isfinite(calibration.column_velocity_mps)) or not np.all(np.isfinite(exported_axes)):
            raise ValueError(f'Uncalibrated columns in {record["recording_id"]}')
        axis_error = float(np.max(np.abs(calibration.column_velocity_mps.T - exported_axes)))
        if axis_error >= 1e-5:
            raise ValueError(f'Wrong velocity calibration in {record["recording_id"]}')
    spacing = np.diff(clock)
    if np.any(spacing <= 0) or np.any(spacing > 3 * np.median(spacing)):
        raise ValueError(f'Discontinuous native clock in {record["recording_id"]}')
    panel = SimpleNamespace(loaded=SimpleNamespace(timestamps=clock, attrs={'spectral_segment_offsets': offsets}))
    rows = []
    for ref in record['traces']:
        ann = next(a for _, doc in annotation_documents(store.group.attrs)
                   for a in doc.get('annotations', []) if a.get('value', {}).get('zarr_path') == ref['sourcePath'])
        label = ann['links']['measure_id']
        if label != f'Cardiac/SD/Aortic/{target} Trace/Manual' or ann['links']['clock_basis'] != 'native_spectral_time':
            raise ValueError(f'Unexpected clinical label or clock: {label}')
        points = store.load_array(ref['sourcePath'])
        with np.load(directory / ref['path']) as exported:
            np.testing.assert_array_equal(points[:, 0], exported['trace_t_s'])
            np.testing.assert_array_equal(points[:, 1], exported['trace_v_mps'])
        columns, _ = _spectral_annotation_columns(panel, points[:, 0], ann)
        t, v = points.T.astype(float)
        if np.any(t < clock[0]) or np.any(t > clock[-1]) or np.any(np.diff(t) < 0):
            raise ValueError(f'Polyline outside the native clock in {ref["sourcePath"]}')
        v = np.maximum(0, v * np.sign(np.median(v)))
        width = t[-1] - t[0]
        values = {'vmax_mps': float(v.max()), 'vti_cm': float(100 * np.trapezoid(v, t)),
                  'duration_ms': float(1000 * width)}
        if mode == 'CW':
            # Simpson is exact on the square of each linear annotation segment.
            midpoint = (v[:-1] + v[1:]) / 2
            values['mean_gradient_mmhg'] = float(4 / width * np.sum(
                np.diff(t) * (v[:-1]**2 + 4 * midpoint**2 + v[1:]**2) / 6))
        key = str(Path(ref['path']).with_suffix(''))
        errors = {k: abs(value - float(csv_rows[key][k])) for k, value in values.items()}
        if max(errors.values()) >= 1e-5:
            raise ValueError(f'Different CSV measurements in {key}: {errors}')
        rows.append({'mode': mode, 'points': len(columns), 'betweenSegments': int(np.sum(columns < 0)),
                     'initializedFromCAD': bool(ann['links'].get('init_from_cad')), 'errors': errors})
    return axis_error, rows


def verify_paired(args, clinical):
    sources = json.loads(args.paired_manifest.read_text())['sources']
    results = json.loads(args.dvi.read_text())
    wanted = {row['exam'] for row in clinical.values() if row['mode'] == 'cw' and row['eligible'] == 'True'}
    if {row['exam_id'] for row in results} != wanted or len(results) != len(wanted):
        raise ValueError('Mismatch between the CW comparison exams and DVI results')
    available = 0
    checks = 0
    with tempfile.TemporaryDirectory() as scratch:
        for row in results:
            exam = row['exam_id']
            measurements = {}
            for record in sources.get(exam, []):
                rec = record['recording_id']
                source = args.paired_ranges / f'{exam}-{rec}.tar'
                validate_range(source, *record['byte_range'], record['sha256'])
                checks += 1
                members = {}
                read_members(source, members)
                path = Path(scratch) / (rec + '.zip')
                assemble_store(path, f'exams/{exam}/{rec}.zarr/', members)
                with open_recording(path) as study:
                    if '1d_pulsed_wave_doppler' not in study.group.attrs['content_types']:
                        raise ValueError(f'Not a PW recording: {rec}')
                    for _, doc in annotation_documents(study.group.attrs):
                        for ann in doc.get('annotations', []):
                            links = ann.get('links', {})
                            if (links.get('measure_id') != 'Cardiac/SD/Aortic/LVOT Trace/Manual' or
                                links.get('geometry_kind') != 'polyline' or links.get('coordinate_type') != 'spectral'):
                                continue
                            key = ann['value']['zarr_path']
                            t, v = study.load_array(key).astype(float).T
                            if np.any(np.diff(t) < 0) or not np.all(np.isfinite([t, v])):
                                raise ValueError(f'Invalid trace coordinates in {rec}/{key}')
                            sign = 1 if np.median(v) >= 0 else -1
                            value = float(100 * np.trapezoid(np.maximum(0, sign*v), t))
                            measurements.setdefault((t.tobytes(), v.tobytes()), (rec, key, value))
            expected = {(a['recording_id'], a['source_path'], a['vti_cm']) for a in row['lvot_traces']}
            if set(measurements.values()) != expected:
                raise ValueError(f'Different LVOT polylines for {exam}')
            av = np.median([float(r['vti_cm']) for r in clinical.values() if
                            r['exam'] == exam and r['mode'] == 'cw' and r['eligible'] == 'True'])
            np.testing.assert_allclose(av, row['median_av_vti_cm'], atol=1e-8, rtol=0)
            if measurements:
                lvot = np.median([item[2] for item in measurements.values()])
                np.testing.assert_allclose(lvot, row['median_lvot_vti_cm'], atol=1e-8, rtol=0)
                np.testing.assert_allclose(lvot/av, row['dvi'], atol=1e-8, rtol=0)
                available += 1
            elif row['dvi'] is not None or row['median_lvot_vti_cm'] is not None:
                raise ValueError(f'Untraced LVOT used for a DVI in {exam}')
    return {'pairedRangeManifestSha256': digest(args.paired_manifest), 'dviJsonSha256': digest(args.dvi),
            'checkedPWSourceRanges': checks, 'examsWithDVI': available, 'examsWithoutDVI': len(results)-available}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['manifest', 'index', 'ranges', 'csv', 'out']:
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ['paired-manifest', 'paired-ranges', 'dvi']:
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    paired = [args.paired_manifest, args.paired_ranges, args.dvi]
    if any(paired) and not all(paired):
        parser.error('Supply --paired-manifest, --paired-ranges and --dvi together.')
    records = json.loads(args.index.read_text())['records']
    with args.csv.open(newline='') as source:
        clinical = {row['key']: row for row in csv.DictReader(source) if row['source'] == 'EchoXFlow'}
    manifest = json.loads(args.manifest.read_text())
    members = cached_members(args.ranges, manifest)
    rows = []
    axis_errors = []
    with tempfile.TemporaryDirectory() as scratch:
        for record in records:
            rec = record['recording_id']
            path = Path(scratch) / (rec + '.zip')
            assemble_store(path, f'exams/{record["exam_id"]}/{rec}.zarr/', members)
            with open_recording(path) as study:
                axis_error, traces = verify_record(study, record, args.index.parent, clinical)
            axis_errors.append(axis_error)
            rows.extend(traces)
    if len(rows) != len(clinical):
        raise ValueError('Different number of clinical polylines in the CSV and recording stores')
    errors = {}
    for row in rows:
        for metric, delta in row['errors'].items():
            errors[metric] = max(errors.get(metric, 0), delta)
    result = {'readerPackage': 'echoxflow', 'readerVersion': version('echoxflow'),
              'officialSpectralPySha256': digest(Path(echoxflow.spectral.__file__)),
              'datasetRevision': manifest['revision'], 'rangeManifestSha256': digest(args.manifest),
              'checkedRangeSha256': len(manifest.get('supplementalRanges', [])) + len(manifest['records']),
              'indexSha256': digest(args.index), 'csvSha256': digest(args.csv),
              'checkedNativeSpectra': len(records), 'identicalRawRasterAndNativeTime': True,
              'identicalRawTraceCoordinates': True, 'maximumVelocityAxisErrorMps': max(axis_errors),
              'maximumMetricDifferences': errors, 'checkedPolylinesIncludingDuplicates': len(rows),
              'checkedTracePoints': sum(r['points'] for r in rows),
              'pointsBetweenNativeSegments': sum(r['betweenSegments'] for r in rows),
              'labelsInitializedFromCAD': sum(r['initializedFromCAD'] for r in rows),
              'checkedPolylinesByMode': {m: sum(r['mode'] == m for r in rows) for m in ['PW', 'CW']}}
    if all(paired):
        result['pairedDVI'] = verify_paired(args, clinical)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
