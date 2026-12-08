"""Energy-gradient dynamic contact-line model for capillary rise.

Modules
-------
_contact_angle_models   pluggable dynamic contact-angle models (forward
                        ``theta_d(U)`` and inverse ``U(theta_geom)`` forms)
_contact_line_force     discrete energy-gradient contact-line force built
                        on ddgclib's Heron / integrated-curvature operators
_reduced_models         reduced capillary-rise models (Washburn + model,
                        lumped meniscus with the angle as a state)
_meniscus_solver        small stand-alone over-damped Lagrangian meniscus
                        solver (2D chain / 3D triangulated) coupled to the
                        column momentum balance
"""
