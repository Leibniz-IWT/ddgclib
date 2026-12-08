# temporary: one-off patch of build_deck2.py for the self-comparison extension
p = '/home/endres/projects/ddgclib/cases_dynamic/capillary_rise_energy_grad/presentation/build_deck2.py'
s = open(p).read()
def rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:80])
    return s.replace(old, new)
def block(s, start, end, new):
    a, b = s.index(start), s.index(end)
    assert a < b
    return s[:a] + new + s[b:]

# ------------------------------------------------------------------ docstring
s = rep(s, '''Subject: the mesh-independent contact vertex of the volume-constrained discrete problem,
the three-interface dissipation model, and the negative results (no gain from the extra
dissipation channel, literature checks, the full Lagrangian driver).
''', '''Subject: the mesh-independent contact vertex of the volume-constrained discrete problem,
the data-free self-comparison (equilibrium height to round-off on every mesh, second-order
transient, two videos with the mesh edges drawn), the three-interface dissipation model,
and the negative results (no gain from the extra dissipation channel, literature checks,
the full Lagrangian driver).
''')

# ------------------------------------------------------------------ data
s = rep(s, '''W3 = _json(RESULTS / "mesh_independence_3d_water_linear-friction.json")
''', '''W3 = _json(RESULTS / "mesh_independence_3d_water_linear-friction.json")
W3_FIRST = _json(RESULTS / "mesh_independence_3d_water_linear-friction_inscribed_normal.json")
SC = {k: _json(RESULTS / f"self_comparison_{k}.json") for k in (
    "2d_static", "3d_static_hex_vertical", "3d_static_polar_vertical", "3d_static_hex", "3d_static_polar",
    "3d_static_hex_inscribed_vertical", "3d_static_hex_vertical_normal")}
RISE2 = _json(RESULTS / "self_comparison_2d_three-interface_rise.json")
_RISE3 = RESULTS / "self_comparison_3d_three-interface_hex_rise.json"
RISE3 = _json(_RISE3) if _RISE3.exists() else None          # the 3D rise may still be computing
''')
s = rep(s, '''def sci(x: float) -> str:
    m, e = f"{x:.0e}".split("e")''', '''def sci(x: float, nd: int = 0) -> str:
    m, e = f"{x:.{nd}e}".split("e")''')
s = rep(s, '''ORD3 = W3["variants"]["constrained"]["observed_order_h_end"]
''', '''C3F = [r["err_h_end_vs_B"] for r in runs(W3_FIRST, "constrained")]      # first version of the constrained force
ORD3F = W3_FIRST["variants"]["constrained"]["observed_order_h_end"]
SELF3 = max(abs(r["self_err_h_end"]) for r in runs(W3, "constrained"))
''')

# ------------------------------------------------------------------ title notes
s = rep(s, '''"develop it, (3) the negative results. Sources:''', '''"develop it, (3) the negative results; and, new in this version, the data-free self-comparison "
         "(equilibrium height to round-off on every mesh, second-order transient, videos). Sources:''')

# ------------------------------------------------------------------ slide 4
s = block(s, 'XR, WR = 8.15, RIGHT - 8.15\n', '# =====================================================================\n#  5  RESULT, 2D SLIT', '''XR, WR = 8.3, RIGHT - 8.3
_, fh = img(s, "fig_perimeter", XR, Y0 + 1.3, w=WR, alt="Wetted perimeter and cross-section of the slit and of the tube")
text(s, "The column sees the mesh only through P_{h}/A_{cs}. Two further choices make the tube exact "
        "as well:", XR, Y0 + 1.35 + fh, WR, 0.5, size=13, bold=True)
yy = Y0 + 1.95 + fh
text(s, "01", XR, yy + 0.1, 0.5, 0.35, size=15, bold=True, color=ORANGE)
img(s, "eq_Rw", XR + 0.5, yy, h=0.56, alt="Radius of the boundary vertices that gives the perimeter-to-area ratio of the tube")
text(s, "02", XR, yy + 0.68, 0.5, 0.35, size=15, bold=True, color=DARKRED)
text(s, "Contact vertices slide along the tube axis, and the force is taken along that same direction.",
     XR + 0.5, yy + 0.68, WR - 0.5, 0.5, size=12.5)
notes(s, "THEORY.md Section 2.4, 'Exact global balance' and 'Two choices that make the tube exact as well'. "
         "The discrete surface energy is translation invariant (sum_i dA_LG/df_i = 0; verified to 7e-16 in "
         "deck 1, results/static_verification.json) and sum_i dV_h/df_i . e_up = A_cs exactly. Summing the "
         "stationarity conditions of all vertices gives the balance for every mesh and any contact-line law; "
         "MeniscusRise.global_balance_residual() monitors it (tested). At rest the capillary pressure is exactly "
         "(gamma_SV - gamma_SL) P_h / A_cs. The column sees the mesh only through P_h/A_cs: exact in the 2D slit. "
         "In the tube it is exact when (1) the N boundary vertices sit on R_w = 2 pi R / sum_k sin(dphi_k), so "
         "that P_h/A_cs = 2/R (perimeter_consistent=True; on the tube radius itself the ratio is off at second "
         "order), and (2) the contact vertices slide along the tube axis with the force taken along the same "
         "direction (contact_dof='axial'; moving them along the normal of the discrete contact line breaks the "
         "axial balance on hexagonal rings, where that line is not level). Both are defaults of MeniscusRise now.")

''')

# ------------------------------------------------------------------ slide 6
s = block(s, 's = content("3D tube: second order instead of first", KICK)', '# =====================================================================\n#  7  ANGLE IS A DIAGNOSTIC', '''s = content("3D tube: mesh independent from 3 rings on", KICK)
img(s, "fig_mesh_3d", M, Y0 - 0.08, w=7.75,
    alt="3D tube: error against mesh size for the U_h force and the two versions of the constrained force")
stat(s, X, Y0, W, 1.05, f"{pct(E3[0], 1)} → {pct(E3[-1], 1)}",
     "U_{h} force (deck 1), 3 to 8 rings: first order.", GREY)
stat(s, X, Y0 + 1.17, W, 1.38, f"{pct(C3F[0])} → {pct(C3F[-1])}",
     "Constrained force, first version (boundary on the tube radius, contact vertices moved along the normal "
     "of the discrete contact line): second order.", DARKRED)
stat(s, X, Y0 + 2.67, W, 1.38, sci(SELF3),
     f"Constrained force with the two further choices: the five meshes agree within this. Offset against "
     f"the spherical-cap model {pct(C3[0], 3)} to {pct(C3[-1], 3)}.", ORANGE)
rings = [r["n"] for r in runs(W3, "energy")]
rows = [["rings"] + [str(n) for n in rings],
        ["U_{h} force (deck 1)"] + [pct(e) for e in E3],
        ["constrained, first version"] + [pct(e, 3) for e in C3F],
        ["constrained, axial, R_{w}"] + [pct(e, 3) for e in C3]]
table(s, rows, M, Y0 + 3.9, [2.85] + [(7.75 - 2.85) / 5] * 5, row_h=0.3, bold_rows=(3,))
text(s, "Water, R = 0.5 mm, linear friction, 6 ms window. Column height at the end of the window relative "
        "to the spherical-cap model. The equilibrium of the same model is exact (next slides).",
     M, Y0 + 5.2, 7.75, 0.5, size=11, color=MUTED)
notes(s, "results/mesh_independence_3d_water_linear-friction.json, recomputed with the current defaults "
         "(contact_force='constrained', contact_dof='axial', perimeter_consistent=True), and "
         "..._inscribed_normal.json (first version of the constrained force); README.md Results 6. 3/4/5/6/8 "
         "rings, 6 ms window. U_h force: " + ", ".join(f"{100 * e:+.2f}" for e in E3) + " % (first order). "
         "Constrained force, first version: " + ", ".join(f"{100 * e:+.3f}" for e in C3F) + " % (second order, "
         "observed " + ", ".join(f"{o:.2f}" for o in ORD3F) + "). Constrained force with the two further choices: "
         + ", ".join(f"{100 * e:+.3f}" for e in C3) + f" %; the five meshes agree within {SELF3:.1e}. The "
         "transient in 3D is mesh independent to about 1e-4 from 3 rings on; it is not machine precision. The "
         "oscillation of the contact-line angle on 8 rings with the U_h force, shown in the first version of "
         "this deck, belongs to the inscribed / normal-motion runs (..._inscribed_normal.json) and does not "
         "occur in the recomputed ones.")

''')

# ------------------------------------------------------------------ slide 7: equilibrium angles
s = rep(s, '''    "With the U_{h} force of deck 1 the two angles coincide: the contact-line law was applied to the chord.",
], X7, Y0 + 3.75, W7, 1.5, size=13.5)''', '''    "With the U_{h} force of deck 1 the two angles coincide: the contact-line law was applied to the chord.",
    f"The same at equilibrium: {SC['2d_static']['runs'][0]['theta_chord_deg']:.1f}° on 2 segments, "
    f"{SC['2d_static']['runs'][-1]['theta_chord_deg']:.1f}° on 256, for Θ_{{C}} = 9.99°, while the column "
    "height is exact (next slides).",
], X7, Y0 + 3.7, W7, 1.9, size=13, gap=5)''')
s = rep(s, '''"defined from the force; it is not an input of the model.")''', '''"defined from the force; it is not an input of the model. Equilibrium angles of the end segment: "
         "results/self_comparison_2d_static.json (theta_chord_deg).")''')

# ------------------------------------------------------------------ new slides before the three-interface model
new = r'''# =====================================================================
#  8  SELF-COMPARISON: EQUILIBRIUM
# =====================================================================
KICK_SC = "Self-comparison without data: no experiment, no reference model, the method against itself"
_fam = [("2D slit, 2 to 256 segments", "2d_static"), ("3D tube, hexagonal, 1 to 16 rings", "3d_static_hex_vertical"),
        ("3D tube, polar, 1 to 16 rings", "3d_static_polar_vertical"),
        ("3D, all components free, 1 to 4 rings", "3d_static_hex")]
ctrl_r = [abs(r["err_vs_exact"]) for r in SC["3d_static_hex_inscribed_vertical"]["runs"]]
ctrl_bal = SC["3d_static_hex_inscribed_vertical"]["max_err_vs_balance"]
ctrl_n = [abs(r["err_vs_exact"]) for r in SC["3d_static_hex_vertical_normal"]["runs"] if abs(r["err_vs_exact"]) > 1e-12]
s = content("The equilibrium height is the same on every mesh, to round-off", KICK_SC)
fw, fh = img(s, "fig_selfcmp_static", M, Y0 - 0.08, w=7.35,
             alt="Equilibrium column height against the exact Jurin height, by number of vertices")
text(s, "Mean column height h_{eq} = V_{h}/A_{cs} of the discrete equilibrium (Newton solve) against the exact "
        "Jurin height. Water-like properties, R = 0.5 mm, Θ_{C} = 9.99°; the contact-line law does not enter.",
     M + 0.1, Y0 + fh - 0.05, 7.2, 0.5, size=11, color=MUTED)
X, W = 7.95, RIGHT - 7.95
rows = [["meshes", "vertices", "spread", "vs Jurin"]] + [
    [lab, f"{SC[k]['runs'][0]['n_vertices']} to {SC[k]['runs'][-1]['n_vertices']}",
     sci(SC[k]["h_eq_spread_rel"], 1), sci(SC[k]["h_eq_max_err_vs_exact"], 1)] for lab, k in _fam]
table(s, rows, X, Y0, [2.42, 0.85, 0.9, 0.9], row_h=0.3, size=10.5)
text(s, "Three ingredients, each a deviation before it was fixed", X, Y0 + 1.72, W, 0.3, size=14, bold=True)
ing = [("The contact-vertex force of the volume-constrained energy.", 0.3),
       (f"Contact vertices slide along the tube axis, force along the same direction. Along the normal of the "
        f"discrete contact line instead: off by {sci(max(ctrl_n))} to {sci(min(ctrl_n))} on hexagonal rings.", 0.78),
       (f"A boundary polygon with the perimeter-to-area ratio of the tube. On the tube radius instead: off by "
        f"{100 * ctrl_r[0]:.0f}" + NB + f"% on 1 ring and {100 * ctrl_r[-1]:.2f}" + NB + "% on 16, yet equal to "
        f"its own P_{{h}}/A_{{cs}} value to round-off.", 0.78)]
y = Y0 + 2.15
for k, (b, hh) in enumerate(ing):
    text(s, f"0{k + 1}", X, y, 0.5, 0.35, size=15, bold=True, color=ORANGE if k % 2 == 0 else DARKRED)
    text(s, b, X + 0.5, y + 0.02, W - 0.5, hh, size=12.5)
    y += hh + 0.1
headed(s, X, Y0 + 4.42, W, 1.2, "Caveat",
       "For large 3D meshes the Newton solve uses the axial vertex components only (tangential sliding modes "
       "make the full system ill-conditioned). The full solve agrees for 1 to 4 rings.", GREY, side="left",
       hsize=13, bsize=11.5)
notes(s, "results/self_comparison_2d_static.json, ..._3d_static_hex_vertical.json, ..._3d_static_polar_vertical.json, "
         "..._3d_static_hex.json (run_self_comparison.py --static; README.md Results 7, THEORY.md Section 2.4). "
         "Spread of the equilibrium height, (max - min)/mean, and largest deviation from the exact Jurin height: "
         + "; ".join(f"{lab}: {SC[k]['h_eq_spread_rel']:.1e}, {SC[k]['h_eq_max_err_vs_exact']:.1e}" for lab, k in _fam)
         + f"; polar with all components free: {SC['3d_static_polar']['h_eq_spread_rel']:.1e}. Controls: boundary "
         "on the tube radius (..._hex_inscribed_vertical.json): off by "
         + ", ".join(f"{100 * e:.2f}" for e in ctrl_r) + f" % on 1, 2, 3, 4, 6, 8, 12, 16 rings (second order), "
         f"while equal to its own (gamma_SV - gamma_SL) P_h / (rho g A_cs) to {ctrl_bal:.0e}; contact vertices "
         "moved along the normal of the discrete contact line (..._hex_vertical_normal.json): exact on 1 and 2 "
         "rings, then off by " + ", ".join(f"{e:.1e}" for e in ctrl_n) + " on 3 to 16 rings. Exact zeros are "
         "drawn at 1e-17 in the figure. The equilibrium is independent of the contact-line law.")

# =====================================================================
#  9  SELF-COMPARISON: MESHES AND LOCAL QUANTITIES
# =====================================================================
RINGS = [n for n in (1, 2, 4, 8)
         if (RESULTS / f"self_comparison_3d_three-interface_hex_rise_n{n}.npz").exists()]
_zs = SC["2d_static"]["runs"]
s = content("Three vertices or a thousand: same mean height, different local geometry", KICK_SC)
fw, fh = img(s, "fig_selfcmp_meshes", M, Y0 - 0.1, w=7.95,
             alt="Meshes from the sparsest to the finest with their edges, slit and tube")
text(s, f"Exact at equilibrium: the mean column height. Mesh dependent: the angle of the end segment "
        f"({_zs[0]['theta_chord_deg']:.1f}° on 2 segments, {_zs[-1]['theta_chord_deg']:.1f}° on 256, for "
        f"Θ_{{C}} = 9.99°) and the height of the contact line (second order).",
     M, Y0 + fh - 0.05, 7.9, 0.75, size=13, bold=True)
_stub8 = "" if 8 in RINGS else " [stub: 8-ring mesh, its rise run was still computing at build time]"
text(s, f"Meshes as computed, at the end of the rise runs (2D: t = {RISE2['t_end']:g} s, "
        f"{100 * RISE2['runs'][-1]['h'][-1] / RISE2['h_J_exact']:.1f}" + NB + "% of the equilibrium height); "
        "contact vertices orange, dashed: mean column height. [stub: the vertex positions of the Newton "
        "equilibria are not stored in results/self_comparison_*_static.json]" + _stub8,
     M, Y0 + fh + 0.75, 7.9, 0.6, size=10.5, color=MUTED)
img(s, "fig_selfcmp_local", 8.45, Y0 - 0.08, h=5.25,
    alt="Angle of the end segment and height of the contact line at equilibrium against mesh resolution")
notes(s, "Upper row: results/self_comparison_2d_three-interface_rise_n{2,3,4,8,16,32}.npz, last snapshot; lower "
         "row: results/self_comparison_3d_three-interface_hex_rise_n*.npz (rings " + ", ".join(map(str, RINGS))
         + "), last snapshot. These are the meshes of the rise runs, not of the Newton equilibria, whose vertex "
         "positions are not stored; the mean heights printed under the meshes therefore differ at the 1e-4 level "
         "(transient, next slide). Right: results/self_comparison_*_static.json. Angle of the end segment at "
         "equilibrium in 2D: " + ", ".join(f"{r['theta_chord_deg']:.1f}" for r in _zs) + " deg on "
         + "/".join(str(r["n"]) for r in _zs) + " segments (Theta_C = 9.99 deg). Height of the contact line: "
         "difference to the finest mesh, second order. 3D tube: boundary vertices on R_w, which is "
         "larger than the tube radius on coarse meshes (1 ring: 0.605 mm for R = 0.5 mm).")

# =====================================================================
# 10  SELF-COMPARISON: TRANSIENT
# =====================================================================
s = content("The transient is second order, not machine precision",
            "Self-comparison: rise from rest (h_{0} = 0.2 h_{Jurin}), three-interface law, quasi-static meniscus")
wf = (CW - 0.3) / 2
_, fh = img(s, "fig_selfcmp_rise_2d", M, Y0 - 0.08, w=wf, alt="2D slit: rise on six meshes and difference to the finest")
r2 = RISE2["runs"]
table(s, [["2D segments"] + [str(r["n"]) for r in r2[:-1]],
          [f"largest difference to {r2[-1]['n']} segments"] + [sci(r["self_err_h_max"], 1) for r in r2[:-1]]],
      M, Y0 + fh, [2.6] + [(wf - 2.6) / (len(r2) - 1)] * (len(r2) - 1), row_h=0.3, size=10.5)
xr = M + wf + 0.3
if RISE3 is not None and "fig_selfcmp_rise_3d" in MAN:
    img(s, "fig_selfcmp_rise_3d", xr, Y0 - 0.08, w=wf, alt="3D tube: rise on four meshes and difference to the finest")
    r3 = RISE3["runs"]
    table(s, [["3D rings"] + [str(r["n"]) for r in r3[:-1]],
              [f"largest difference to {r3[-1]['n']} rings"] + [sci(r["self_err_h_max"], 1) for r in r3[:-1]]],
          xr, Y0 + fh, [2.6] + [(wf - 2.6) / (len(r3) - 1)] * (len(r3) - 1), row_h=0.3, size=10.5)
    _n3 = ("3D, 1/2/4 rings against 8 (results/self_comparison_3d_three-interface_hex_rise.json): "
           + ", ".join(f"{r['self_err_h_max']:.1e}" for r in r3[:-1]) + ".")
else:
    card(s, xr, Y0, wf, fh + 0.52, GREY)
    text(s, "[stub: 3D tube, rise on 1, 2, 4 and 8 hexagonal rings. The 8-ring run was still computing when "
            "this deck was built; results/self_comparison_3d_three-interface_hex_rise.json does not exist yet. "
            "Rebuild with make_deck2_media.py and build_deck2.py once it does.]",
         xr + 0.4, Y0, wf - 0.8, fh + 0.52, size=13, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    _n3 = "3D: [stub: results/self_comparison_3d_three-interface_hex_rise.json was not available at build time]."
text(s, "Differences over the whole rise in units of the equilibrium height h_{Jurin}. The cause is kinematic: "
        "the link between the contact-line speed and the column speed goes through the shape of the polyhedral "
        "cap.", M, Y0 + fh + 0.75, CW, 0.55, size=13)
rect(s, 0, Y0 + 4.72, 13.333, 0.88, DARKRED)
text(s, "Plainly: the equilibrium is machine precision. The transient is second order, not machine precision. "
        "The full Lagrangian driver is still not mesh independent (negative result 3).",
     M, Y0 + 4.72, CW - 0.3, 0.88, size=14, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "results/self_comparison_2d_three-interface_rise.json (run_self_comparison.py --rise; README.md Results 7). "
         f"Rise from rest at h0 = {RISE2['h0_frac']:g} h_Jurin to t = {RISE2['t_end']:g} s, tau_relax = "
         f"{RISE2['tau_relax']:g} s, three-interface law with half of the low-angle friction in the liquid-gas "
         "channel. Largest difference to the 32-segment run over the whole rise, normalised by the exact "
         "equilibrium height h_Jurin (self_err_h_max; each run interpolated onto the times of the finest): "
         + ", ".join(f"{r['self_err_h_max']:.1e}" for r in r2[:-1]) + " on " + "/".join(str(r["n"]) for r in r2[:-1])
         + " segments; at the end of the run: " + ", ".join(f"{r['self_err_h_end']:.1e}" for r in r2[:-1])
         + ". Second order down to the level of the time integration. " + _n3)

# =====================================================================
# 11, 12  SELF-COMPARISON: VIDEOS (click-to-play H.264, as in deck 1)
# =====================================================================
vw = 9.25
vh = vw * 9 / 16
XV = M + vw + 0.3
_d2 = {r["n"]: r["self_err_h_max"] for r in r2}
s = content("The same rise on 2, 4, 8 and 32 segments", "Self-comparison in motion: 2D slit, mesh edges as computed")
if "video_selfcmp_2d" in MAN:
    s.shapes.add_movie(str(MEDIA / MAN["video_selfcmp_2d"]["file"]), Inches(M), Inches(Y0), Inches(vw), Inches(vh),
                       poster_frame_image=str(MEDIA / MAN["poster_selfcmp_2d"]["file"]), mime_type="video/mp4")
else:
    card(s, M, Y0, vw, vh, GREY)
    text(s, "[stub: 2D video missing; run make_deck2_media.py without --no-video]", M + 0.5, Y0, vw - 1, vh,
         size=14, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
bullets(s, [
    "Segments and vertices as computed; contact vertices orange; liquid shaded.",
    "Dashed line and readout: the mean column height of each mesh. The window moves with the 32-segment run.",
    f"Largest difference over the rise: {sci(_d2[2], 1)} of h_{{Jurin}} on 2 segments "
    f"({_d2[2] * RISE2['h_J_exact'] * 1e6:.0f}" + NB + f"μm), {sci(_d2[8], 1)} on 8.",
    "The curves below are the four runs on top of each other and their difference to the finest.",
], XV, Y0 + 0.05, RIGHT - XV, 4.4, size=12.5, gap=8)
text(s, "Click the video to play: 12 s for t = 0 to 300 ms, 240 snapshots.", XV, Y0 + 4.55, RIGHT - XV, 0.6,
     size=11, color=MUTED)
notes(s, "Video rendered by make_deck2_media.py from results/self_comparison_2d_three-interface_rise_n{2,4,8,32}.npz "
         "(H.264 MP4 embedded in the file, click to play). Each panel shows one mesh at the same instant in a "
         "window centred on the mean height of the 32-segment run; the readout is the recorded mean column "
         "height V_h/A_cs and its difference to the 32-segment run in micrometres. Largest differences "
         "(self_err_h_max, units of h_Jurin): " + ", ".join(f"{n} segments {_d2[n]:.1e}" for n in (2, 4, 8)) + ".")

s = content("The same rise on 1, 2, 4 and 8 hexagonal rings", "Self-comparison in motion: 3D tube, triangle edges as computed")
if "video_selfcmp_3d" in MAN:
    s.shapes.add_movie(str(MEDIA / MAN["video_selfcmp_3d"]["file"]), Inches(M), Inches(Y0), Inches(vw), Inches(vh),
                       poster_frame_image=str(MEDIA / MAN["poster_selfcmp_3d"]["file"]), mime_type="video/mp4")
    _b3 = ("Largest difference over the rise: " + ", ".join(
        f"{sci(r['self_err_h_max'], 1)} on {r['n']} ring{'s' if r['n'] > 1 else ''}" for r in RISE3["runs"][:-1])
        + " (units of h_{Jurin}).") if RISE3 is not None else (
        "[stub: differences to the 8-ring run, results/self_comparison_3d_three-interface_hex_rise.json not "
        "available at build time]")
    bullets(s, [
        "Triangle edges as computed: 7, 19, 61 and 217 vertices; contact vertices orange.",
        "Dashed ring and readout: the mean column height of each mesh. The window moves with the 8-ring run.",
        "Boundary vertices sit on R_{w}, outside the tube radius on coarse meshes, so that P_{h}/A_{cs} = 2/R.",
        _b3,
    ], XV, Y0 + 0.05, RIGHT - XV, 4.4, size=12.5, gap=8)
    text(s, "Click the video to play: 12 s for t = 0 to 250 ms, 240 snapshots.", XV, Y0 + 4.55, RIGHT - XV, 0.6,
         size=11, color=MUTED)
    notes(s, "Video rendered by make_deck2_media.py from results/self_comparison_3d_three-interface_hex_rise_n{1,2,4,8}"
             ".npz (H.264 MP4 embedded, click to play). Window centred on the mean height of the 8-ring run; "
             "readout: recorded mean column height and its difference to the 8-ring run. " + _n3)
else:
    card(s, M, Y0, vw, vh, GREY)
    text(s, "[stub: 3D video, rise on 1, 2, 4 and 8 hexagonal rings side by side with the triangle edges drawn. "
            "The 8-ring run was still computing when this deck was built "
            "(results/self_comparison_3d_three-interface_hex_rise_n8.npz missing). Rebuild with "
            "make_deck2_media.py and build_deck2.py once it exists; the script renders the video automatically.]",
         M + 0.6, Y0, vw - 1.2, vh, size=14, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    text(s, "The meshes on 1, 2 and 4 rings at the end of their rise are on the slide before the previous one.",
         XV, Y0 + 0.05, RIGHT - XV, 1.2, size=12.5)
    notes(s, "Stub: the 3D self-comparison video needs results/self_comparison_3d_three-interface_hex_rise_n8.npz, "
             "which did not exist at build time (rings available: " + ", ".join(map(str, RINGS)) + ").")

'''
marker = '# =====================================================================\n#  8  THREE-INTERFACE MODEL'
assert s.count(marker) == 1
s = s.replace(marker, new + marker)

# ------------------------------------------------------------------ prior art: what is ours
s = rep(s, '''bullets(s, ["The exact gradient of a discrete energy on a moving simplicial complex (DDG).",
            "The contact vertex of the constrained problem, with the exact global balance.",
            "The demonstrated mesh independence.",
            "The three-interface dissipation law."],
        x2 + 0.25, Y0 + 1.0, w3 - 0.45, hc - 1.1, size=13.5, gap=8)''', '''bullets(s, ["The exact gradient of a discrete energy on a moving simplicial complex (DDG).",
            "The contact vertex of the constrained problem, with the exact global balance: the equilibrium "
            "height to round-off on any mesh.",
            "The two further choices: axial contact degree of freedom, boundary polygon with the "
            "perimeter-to-area ratio of the tube.",
            "The demonstrated mesh independence (transient: second order).",
            "The three-interface dissipation law."],
        x2 + 0.25, Y0 + 1.0, w3 - 0.45, hc - 1.1, size=12.5, gap=6)''')
s = rep(s, '''"Navier slip on the wall, no line friction. Neither paper states the global balance or shows mesh "
         "independence.''', '''"Navier slip on the wall, no line friction. Neither paper states the global balance or shows mesh "
         "independence. Ours in addition: equilibrium height equal to the Jurin height to round-off on every "
         "mesh (results/self_comparison_*_static.json), with the axial contact degree of freedom and the "
         "perimeter-consistent boundary polygon.''')

# ------------------------------------------------------------------ summary
s = block(s, 'cols3 = [("Exact (any mesh, any law)", ORANGE,', 'text(s, "Next", M, Y0 + 2.2, 3, 0.32, size=15.5, bold=True)', '''cols3 = [("Exact (round-off)", ORANGE,
          f"The global balance, for any law. Equilibrium column height equal to the Jurin height on every mesh: "
          f"2D, 2 to 256 segments ({sci(SC['2d_static']['h_eq_spread_rel'], 1)}); 3D, 1 to 16 rings "
          f"({sci(SC['3d_static_hex_vertical']['h_eq_spread_rel'], 1)})."),
         ("Second order", DARKRED,
          f"The transient: 2D rise, {sci(RISE2['runs'][0]['self_err_h_max'], 1)} on 2 segments to "
          f"{sci(RISE2['runs'][-2]['self_err_h_max'], 1)} on 16 against 32; 3D, 3 to 8 rings within {sci(SELF3)}. "
          "The contact-line height. Θ_{Local} stays first order: a diagnostic only."),
         ("Open", GREY,
          "The full Lagrangian driver: still not mesh independent. The split of the dissipation between the "
          "channels (surrogate data cannot decide). The glycerol friction against O'Loughlin's bound.")]
for k, (h_, col, b) in enumerate(cols3):
    x = M + k * (w3 + 0.26)
    card(s, x, Y0, w3, 2.2, col, side="top")
    text(s, h_, x + 0.25, Y0 + 0.25, w3 - 0.5, 0.32, size=15.5, bold=True)
    if k == 0:
        _, eh = img(s, "eq_global_s", x + 0.25, Y0 + 0.68, max_w=w3 - 0.5, alt="Global balance")
        text(s, b, x + 0.25, Y0 + 0.76 + eh, w3 - 0.45, 1.0, size=12)
    else:
        text(s, b, x + 0.25, Y0 + 0.7, w3 - 0.45, 1.45, size=12.5)
''')
s = rep(s, '''text(s, "Next", M, Y0 + 2.2, 3, 0.32, size=15.5, bold=True)''', '''text(s, "Next", M, Y0 + 2.33, 3, 0.32, size=15.5, bold=True)''')
s = rep(s, '''y = Y0 + 2.6
for k, (b, hh) in enumerate(nxt):''', '''y = Y0 + 2.7
for k, (b, hh) in enumerate(nxt):''')
s = rep(s, '''text(s, "The force is mesh independent, the angle is a diagnostic, and the driver is the open problem.",
     M, Y0 + 4.75, CW - 0.6, 0.85, size=17, bold=True, italic=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)''',
'''text(s, "The equilibrium is exact, the transient is second order, the angle is a diagnostic, and the driver "
        "is the open problem.",
     M, Y0 + 4.75, CW - 0.6, 0.85, size=16, bold=True, italic=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)''')
s = block(s, 'notes(s, "Exact: the global balance of THEORY.md Section 2.4, for any mesh and any contact-line law; 2D "',
          '# ----------------------------------------------------------------- write', '''notes(s, "Exact: the global balance of THEORY.md Section 2.4, for any mesh and any contact-line law, and the "
         "equilibrium mean column height (results/self_comparison_*_static.json): spread "
         f"{SC['2d_static']['h_eq_spread_rel']:.1e} (2D, 2 to 256 segments), "
         f"{SC['3d_static_hex_vertical']['h_eq_spread_rel']:.1e} (3D hexagonal, 1 to 16 rings), "
         f"{SC['3d_static_polar_vertical']['h_eq_spread_rel']:.1e} (3D polar). Second order: the transient "
         "(results/self_comparison_2d_three-interface_rise.json: "
         + ", ".join(f"{r['self_err_h_max']:.1e}" for r in RISE2["runs"][:-1]) + " on 2/3/4/8/16 segments against "
         f"32; results/mesh_independence_3d_water_linear-friction.json: 3 to 8 rings within {SELF3:.1e}) and "
         "the contact-line height at equilibrium. The transient is not machine precision. Open: the full "
         "Lagrangian driver (README.md Results 6), the channel split (results/three_interface_fit.json), the "
         "glycerol friction (results/lit_comparison.json). Next steps from README.md 'Limitations and next "
         "steps' and THEORY.md Section 7.")

''')
s = rep(s, '''prs.core_properties.subject = "Mesh-independent contact vertex and three-interface contact-line model, ddgclib"''',
           '''prs.core_properties.subject = ("Mesh-independent contact vertex, self-comparison and three-interface "
                               "contact-line model, ddgclib")''')
# slide number comments of the later blocks
for old, new_ in (("#  8  THREE-INTERFACE MODEL", "# 13  THREE-INTERFACE MODEL"),
                  ("#  9  THREE-INTERFACE: MESH INDEPENDENCE AND DECISION", "# 14  THREE-INTERFACE: MESH INDEPENDENCE AND DECISION"),
                  ("# 10  NEGATIVE RESULT 1", "# 15  NEGATIVE RESULT 1"), ("# 11  NEGATIVE RESULT 2", "# 16  NEGATIVE RESULT 2"),
                  ("# 12  NEGATIVE RESULT 3", "# 17  NEGATIVE RESULT 3"), ("# 13  PRIOR ART", "# 18  PRIOR ART"),
                  ("# 14  SUMMARY", "# 19  SUMMARY")):
    s = rep(s, old, new_)
open(p, 'w').write(s)
print('deck patched')

# ------------------------------------------------------------------ media tweaks
p = '/home/endres/projects/ddgclib/cases_dynamic/capillary_rise_energy_grad/presentation/make_deck2_media.py'
s = open(p).read()
s = rep(s, '''    a3.text(0, -1.5, r"(dashed: on the tube radius $R$, second order)", ha="center", va="top", fontsize=10.5,
            color=MUTED)''', '''    a3.text(0, -1.5, r"(dashed: on $R$, second order)", ha="center", va="top", fontsize=10.5, color=MUTED)''')
s = rep(s, '''    _guide(a1, 62.5, 167, 1.9e-4, 2.0, "slope 2", below=False)
    _guide(a2, 80, 167, 4.6e-4, 2.0, "slope 2")''', '''    _guide(a1, 62.5, 167, 6.5e-4, 2.0, "slope 2", below=False)
    _guide(a2, 80, 167, 2.0e-4, 2.0, "slope 2")''')
open(p, 'w').write(s)
print('media patched')
