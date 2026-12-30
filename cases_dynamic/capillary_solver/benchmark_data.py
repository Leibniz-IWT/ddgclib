"""Load and freeze the standalone benchmark data and source dependencies."""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import shutil

import numpy as np


SOURCE_ROOT = Path(__file__).resolve().parent
DATA_ROOT = SOURCE_ROOT / 'data'
OUTPUT_ROOT = SOURCE_ROOT.parent / 'capillary_solver_output'
CASE_IDS = ('Caprise', 'D1', 'Fahimi2023_Fig13a', 'Fahimi2024_Fig6a', 'Fahimi2024_Fig9c')
CASE_DRIVER_FILES = {
    'D1': 'benchmark_case1_d1.py',
    'Fahimi2024_Fig6a': 'benchmark_case2_Fahimi2024.py',
    'Fahimi2024_Fig9c': 'benchmark_case2_Fahimi2024.py',
    'Fahimi2023_Fig13a': 'benchmark_case3_Fahimi2023.py',
    'Caprise': 'benchmark_case4_caprise.py',
    'ThinFilmBridge': 'benchmark_case5_thinfilmbridge.py',
}


@dataclass(frozen=True)
class BenchmarkStudy:
    name: str
    directory: Path
    runs: tuple[tuple[str, str, str], ...]
    run: Callable[[str, str, str], dict]
    plot: Callable[[], tuple[Path, ...]]


def frozen_case_driver(source, case_id):
    """Resolve the entry point within the source frozen for a study."""
    name = CASE_DRIVER_FILES[case_id]
    driver = source/name
    if driver.is_file():
        return driver
    if case_id == 'ThinFilmBridge':
        legacy_names = ('benchmark_case5_thinfilmbridge_NoReynolds.py', 'case_thinfilmbridge_NoReynolds.py')
    elif name.startswith('benchmark_case'):
        legacy_names = ('case_'+name.split('_', 2)[2],)
    else:
        legacy_names = ()
    for legacy_name in legacy_names:
        legacy = source/legacy_name
        if legacy.is_file():
            return legacy
    raise FileNotFoundError(f'No frozen driver for {case_id} in {source}')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publication_mesh(key, *, root=DATA_ROOT):
    """Load only pre-integration mesh arrays, independently of any observations."""
    path = root / 'publication_meshes.npz'
    manifest = json.loads((root / 'manifest.json').read_bytes())['files_sha256']
    if digest(path) != manifest[path.name]:
        raise ValueError(f'Publication mesh checksum mismatch in {path}')
    prefix = key + '__'
    with np.load(path, allow_pickle=False) as data:
        fields = {k[len(prefix):]: data[k] for k in data.files if k.startswith(prefix)}
    if not fields:
        raise ValueError(f'No frozen release mesh for {key}')
    return fields


def publication_droplet_mesh(seed, frequency, shape):
    fields = publication_mesh(f'{seed.case_id}_{frequency}', root=seed.root)
    if (float(fields['radius_m']) != seed.config['geometry']['equivalent_radius_m']
            or float(fields['release_shape']) != shape):
        raise ValueError(f'Frozen mesh does not match the prescribed {seed.case_id} release')
    return fields


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, indent=2, default=_json_default, allow_nan=False) + '\n')
    temporary.replace(path)


def signed_volumes(q, cells):
    x = q[cells]
    return np.einsum('ei,ei->e', x[:, 1]-x[:, 0],
                     np.cross(x[:, 2]-x[:, 0], x[:, 3]-x[:, 0])) / 6


def load_indices(values, width, count, name):
    a = np.asarray(values)
    if (a.ndim != 2 or a.shape[1] != width or len(a) == 0
            or a.dtype.kind not in 'iu' or np.any(a >= count) or np.any(a < 0)
            or np.any(np.diff(np.sort(a, axis=1), axis=1) == 0)):
        raise ValueError(f'{name} must contain nonempty, distinct, in-range integer indices')
    return a.astype(np.int64, copy=False)


def validate_mesh_arrays(arrays, config):
    q = arrays['points_m']
    u = arrays['velocity_m_s']
    if q.ndim != 2 or q.shape[1] != 3 or u.shape != q.shape or len(q) < 4:
        raise ValueError('Expected points_m and velocity_m_s with shape (N,3)')
    if not np.isfinite(q).all() or not np.isfinite(u).all():
        raise ValueError('Nonfinite initial state')
    cells = load_indices(arrays['tetrahedra'], 4, len(q), 'tetrahedra')
    faces = load_indices(arrays['free_surface_triangles'], 3, len(q), 'free_surface_triangles')
    if len(q) != config['geometry']['vertices'] or len(cells) != config['geometry']['tetrahedra']:
        raise ValueError('Initial state dimensions disagree with case.toml')
    volume = signed_volumes(q, cells)
    if not np.isfinite(volume).all() or np.any(volume <= 0):
        raise ValueError('Initial tetrahedra must have finite positive signed volume')
    t = arrays['time_s']
    if t.ndim or not np.isfinite(t) or float(t) != config['initial']['time_s']:
        raise ValueError('Initial time disagrees with case.toml')
    arrays.update(tetrahedra=cells, free_surface_triangles=faces)


@dataclass(frozen=True)
class BenchmarkData:
    root: Path
    case_id: str
    config: dict
    provenance: dict
    arrays: dict
    manifest: dict
    reference: tuple

    @classmethod
    def load(cls, case_id, root=None):
        # Older postprocessing inputs are read only from an explicit archive.
        if case_id not in CASE_IDS and not (root is not None and case_id in ('D2', 'Yang')):
            raise ValueError(f'Unknown benchmark {case_id!r}')
        root = DATA_ROOT if root is None else Path(root).expanduser().resolve()
        pack = root / case_id
        checksums = json.loads((root / 'manifest.json').read_text())['files_sha256']

        def checked(name):
            if not isinstance(name, str) or Path(name).name != name or name in ('', '.', '..'):
                raise ValueError(f'Expected a filename relative to {pack}')
            path = pack / name
            key = path.relative_to(root).as_posix()
            sha = digest(path)
            if checksums.get(key) != sha:
                raise ValueError(f'Benchmark input does not match the retained manifest: {path}')
            manifest[key] = sha
            return path

        manifest = {}
        import tomllib
        config = tomllib.loads(checked('case.toml').read_text())
        if config.get('schema_version') != 1 or config.get('id') != case_id:
            raise ValueError(f'Inconsistent benchmark configuration: {pack}')
        provenance = json.loads(checked(config['provenance_file']).read_text())
        with np.load(checked(config['initial']['file']), allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        validate_mesh_arrays(arrays, config)
        if case_id in ('D1', 'D2'):
            # The case pack's hashed provenance identifies the exact mesh
            # defining the retained observer's fixed solid-angle weights.
            name = 'droplet_mode_reference.npz'
            expected = provenance.get('observer_reference_sha256')
            if expected is None:
                expected = provenance['archived_run_metadata']['reference']['initial_input_hashes']['actual_curvature_reference_mesh']
            if digest(root / name) != expected:
                raise ValueError('Droplet mode reference mesh differs from retained provenance')
            manifest[name] = expected
            with np.load(root / name, allow_pickle=False) as mode:
                if not np.array_equal(mode['faces'], arrays['free_surface_triangles']):
                    raise ValueError('Droplet mode reference and initial boundary indexing disagree')
                arrays['observer_reference_points_dimensionless'] = (
                    mode['q_reference'] / config['geometry']['equivalent_radius_m'])
        ref = config['reference']
        for name in ref.get('supplementary_files', ()):
            checked(name)
        for name in (config['initial'].get('initialization_evidence_file'),
                     ref.get('smooth_overlay_file')):
            if name is not None:
                checked(name)
        rows = []
        with checked(ref['file']).open(newline='') as file:
            for index, row in enumerate(csv.DictReader(file), 1):
                time_s = float(row[ref['time_column']]) * ref['time_scale_to_s']
                value = row[ref['value_column']].strip()
                visible = row.get('visible_curve', 'true').strip().lower() not in ('false', '0')
                if not value and not visible:
                    continue
                value = float(value)
                if not np.isfinite([time_s, value]).all():
                    raise ValueError(f'Nonfinite reference row {index}: {pack}')
                rows.append((index, time_s, time_s-ref['simulation_time_offset_s'], value))
        if not rows:
            raise ValueError(f'No visible benchmark reference values: {pack}')
        return cls(root, case_id, config, provenance, arrays, manifest, tuple(rows))

    def freeze(self, out):
        target = out / 'input_freeze'
        target.mkdir()
        # Make each case's snapshot independently runnable.
        (target / 'manifest.json').write_text(json.dumps(
            {'schema_version': 1, 'files_sha256': self.manifest}, indent=2) + '\n')
        for name, expected in self.manifest.items():
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.root / name, path)
            if digest(path) != expected:
                raise RuntimeError(f'Benchmark input changed during freeze: {name}')

    def compare(self, out, observations):
        """Write pointwise comparisons only inside the simulated time range."""
        ref = self.config['reference']
        name = ref['value_column']
        times = np.asarray([row['time_s'] for row in observations])
        values = np.asarray([row[name] for row in observations])
        if np.any(np.diff(times) <= 0) or not np.isfinite(values).all():
            raise ValueError('Comparison requires ordered finite simulated observations')
        rows = []
        endpoint_tol = 8 * np.spacing(max(abs(times[0]), abs(times[-1])))
        for index, ref_time, sim_time, value in self.reference:
            if ref.get('exclude_prescribed_release', False) and sim_time <= times[0]+endpoint_tol:
                continue
            if times[0]-endpoint_tol <= sim_time <= times[-1]+endpoint_tol:
                simulated = float(np.interp(sim_time, times, values))
                rows.append((index, ref_time, sim_time, value, simulated, simulated-value))
        with (out / 'reference_comparison.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(('reference_row', 'reference_time_s', 'simulation_time_s',
                             'reference_value', 'simulation_value', 'simulation_minus_reference'))
            writer.writerows(rows)
        return dict(observable=ref['observable'], value_unit=ref['value_unit'],
                    overlapping_rows=len(rows), available_visible_rows=len(self.reference),
                    simulation_time_offset_s=ref['simulation_time_offset_s'],
                    comparison='piecewise linear in accepted simulation time; no fit or extrapolation',
                    rmse=float(np.sqrt(np.mean([row[-1]**2 for row in rows]))) if rows else None)


def freeze_sources(out, paths):
    """Copy exact solver source bytes while preserving relative imports."""
    target = out / 'source_freeze'
    target.mkdir(exist_ok=True)
    records = []
    candidates = {Path(p).resolve() for p in paths}
    candidates.add(Path(__file__).resolve())
    initializer = SOURCE_ROOT / '__init__.py'
    if initializer.is_file():
        candidates.add(initializer)
    for source in sorted(candidates):
        relative = source.relative_to(SOURCE_ROOT)
        archive = target / relative
        archive.parent.mkdir(parents=True, exist_ok=True)
        content = source.read_bytes()
        archive.write_bytes(content)
        records.append(dict(source=str(source), archive=str(archive),
                            sha256=hashlib.sha256(content).hexdigest()))
    return records
