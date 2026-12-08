"""
make_layers_diagram.py  (SUPERSEDED STUB, writes nothing)
=========================================================

This script used to draw an OLD single-panel version of Figure 1
(pipeline_layers).  It is superseded by

    manuscript/make_fig1_pipeline.py

which writes manuscript/tex_langmuir/figures/pipeline_layers.{pdf,png} and
keeps fig/pipeline_layers.{pdf,png} in sync.

Why this is a stub: the old code wrote the old layout straight over
manuscript/tex/figures/pipeline_layers.{pdf,png} and fig/pipeline_layers.*,
silently replacing the current Figure 1 whenever anyone ran it.

The original code is preserved at
    manuscript/_fig1_backup_2026-09-15/make_layers_diagram.py
(an older copy is also in manuscript/_fig1_backup/make_layers_diagram.py.bak).
"""
MESSAGE = (
    "make_layers_diagram.py is superseded by manuscript/make_fig1_pipeline.py "
    "(Figure 1, pipeline_layers). It is a stub and writes nothing: the old "
    "code overwrote manuscript/tex/figures/pipeline_layers.* and "
    "fig/pipeline_layers.* with an outdated layout. Original code: "
    "manuscript/_fig1_backup_2026-09-15/make_layers_diagram.py"
)

raise SystemExit(MESSAGE)
