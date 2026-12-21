"""Force-driven capillary-flow solver and five publication benchmarks.

Run `python3 -B run_benchmark.py --check` from this folder to check the
installation. README.md describes the numerical method, public dependencies,
input data, 30-run study and interpretation of its partial trajectories.
"""
from importlib import import_module

_PORTABLE = {
    'solve_pressure_mini': ('pressure_mini', 'solve_pressure_mini'),
    'compute_fpressure': ('pressure_mini', 'compute_fpressure'),
    'advance_blend': ('time_integral', 'advance_blend'),
    'choose_blend': ('time_integral', 'choose_blend'),
    'NativeTimestepController': ('time_integral', 'NativeTimestepController'),
    'AdaptiveController': ('time_step_control', 'AdaptiveController'),
    'contact_ring_mass': ('force_cox', 'contact_ring_mass'),
    'adaptive_cox_stage': ('force_cox', 'adaptive_cox_stage'),
    'cox_quartic_weight': ('force_cox', 'cox_quartic_weight'),
    'compute_fcox': ('force_cox', 'compute_fcox'),
    'compute_fheron': ('force_heron_vectorized', 'compute_fheron'),
    'solve_implicit_fcox': ('force_cox', 'solve_implicit_fcox'),
    'remesh_arrays': ('mesh_remeshing', 'remesh_arrays'),
    'remesh': ('mesh_remeshing', 'remesh'),
    'RemeshState': ('mesh_remeshing', 'RemeshState'),
    'RemeshPolicy': ('mesh_remeshing', 'RemeshPolicy'),
    'compute_fconstrain': ('force_constraint', 'compute_fconstrain'),
    'compute_fconstrain_from_solution': ('force_constraint', 'compute_fconstrain_from_solution'),
    'recover_fconstrain': ('force_constraint', 'recover_fconstrain'),
    'compute_fviscous': ('force_viscous', 'compute_fviscous'),
    'assemble_viscous_matrix': ('force_viscous', 'assemble_viscous_matrix'),
    'viscous_force_from_matrix': ('force_viscous', 'viscous_force_from_matrix'),
}
_LEGACY_MESH = {
    name: ('mesh_curvature_initialisation', name) for name in (
        'GradingPolicy', 'InitialCurvatureMesh', 'InitialMeshQualityError',
        'InitializedSolver', 'initialize_solver', 'refine_initial_mesh')
}
__all__ = list(_PORTABLE)


def __getattr__(name):
    entry = _PORTABLE.get(name) or _LEGACY_MESH.get(name)
    if entry is None:
        raise AttributeError(name)
    module, attribute = entry
    value = getattr(import_module('.'+module, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_PORTABLE) | set(_LEGACY_MESH))
