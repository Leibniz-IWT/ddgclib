#!/usr/bin/env python3
"""Run the Fahimi 2023 Figure 13(a) benchmark or its matched --mesh-study."""
import sys

sys.dont_write_bytecode = True

if __package__:
    from . import solver
else:
    import solver

import numpy as np


COPPER_DENSITY = 7957.0
COPPER_DENSITY_SOURCE = (
    'Assael reference densities tabulated by Schmon (2016), linearly interpolated to 1406 K.'
)


PUBLICATION_STUDY = dict(
    case='Fahimi2023_Fig13a', reference_label='Fahimi et al. experiment',
    ylabel=r'Projected aspect ratio $d_{\rm major}/d_{\rm minor}$',
    release_updates={'material': {'density_kg_m3': COPPER_DENSITY},
                     'reference': {'exclude_prescribed_release': True}},
    release_provenance={'mesh_study_material': {'density_kg_m3': COPPER_DENSITY,
                                                'source': COPPER_DENSITY_SOURCE},
                        'mesh_study_reference':
                            'Comparison conditioned on the archived release aspect ratio and time.'},
)


def _make_observer(mesh, reference_points):
    area = solver.mode_observer.ProjectedAreaObserver(
        mesh.initial.q, mesh.radius*reference_points, mesh.faces, mesh.surface)

    def observe(q, _volume):
        points, hull, values = area.measure(q)
        v = points[hull.vertices][:, (0, 2)]
        v -= v.mean(axis=0)
        w = np.roll(v, -1, axis=0)
        cross = v[:, 0]*w[:, 1]-w[:, 0]*v[:, 1]
        silhouette_area = .5*float(cross.sum())
        centroid = np.sum((v+w)*cross[:, None], axis=0)/(6*silhouette_area)
        diag = np.sum((v*v+v*w+w*w)*cross[:, None], axis=0)/(12*silhouette_area)
        cross_moment = np.dot(cross, 2*v[:, 0]*v[:, 1]+v[:, 0]*w[:, 1]
                              + w[:, 0]*v[:, 1]+2*w[:, 0]*w[:, 1])/(24*silhouette_area)
        cov = np.array([[diag[0], cross_moment], [cross_moment, diag[1]]])-np.outer(centroid, centroid)
        _, axes = np.linalg.eigh(cov)
        span = np.ptp(v@axes, axis=0)
        values['aspect_ratio_major_over_minor'] = float(span.max()/span.min())
        return values

    return observe


def run_case(**options):
    return solver.run_case('Fahimi2023_Fig13a', observer_factory=_make_observer, **options)


def prepare_publication_study(out, source):
    if __package__:
        from .benchmark_case2_Fahimi2024 import prepare_fahimi_publication_study
    else:
        from benchmark_case2_Fahimi2024 import prepare_fahimi_publication_study

    return prepare_fahimi_publication_study(out, source, **PUBLICATION_STUDY)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if '--mesh-study' in argv:
        if __package__:
            from .benchmark_case2_Fahimi2024 import mesh_study_main
        else:
            from benchmark_case2_Fahimi2024 import mesh_study_main

        return mesh_study_main(argv, **PUBLICATION_STUDY)
    return solver.main('Fahimi2023_Fig13a', argv, observer_factory=_make_observer)


if __name__ == '__main__':
    raise SystemExit(main())
