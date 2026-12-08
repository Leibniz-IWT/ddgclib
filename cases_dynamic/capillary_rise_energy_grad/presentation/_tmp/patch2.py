# temporary: second round of fixes
base = '/home/endres/projects/ddgclib/cases_dynamic/capillary_rise_energy_grad/presentation/'
def rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:80])
    return s.replace(old, new)
p = base + 'make_deck2_media.py'
s = open(p).read()
s = rep(s, '''    series("3d_static_hex", "3D, all vertex components free, 1 to 4 rings", color=DARKORANGE, ls="none", marker="D",
           mfc="none", mew=1.6, ms=9)''', '''    series("3d_static_hex", "3D, all vertex components free, 1 to 4 rings", color=DARKORANGE, ls="none", marker="D",
           mfc="none", mew=1.6, ms=9)
    series("3d_static_polar", None, color=DARKORANGE, ls="none", marker="D", mfc="none", mew=1.6, ms=9)''')
s = rep(s, '''                label=rf"{r['n']} {unit}")
        if r["n"] != nf:''', '''                label=rf"{r['n']} {unit if r['n'] > 1 else unit[:-1]}")
        if r["n"] != nf:''')
s = rep(s, '''ms=4.4 if n < 8 else 2.8, zoom=1.85)''', '''ms=4.4 if n < 8 else 2.8, zoom=1.52)''')
open(p, 'w').write(s)

p = base + 'build_deck2.py'
s = open(p).read()
s = rep(s, '''        ("3D, all components free, 1 to 4 rings", "3d_static_hex")]''', '''        ("3D, all components free (1 to 4)", "3d_static_hex")]''')
s = rep(s, '''rows = [["meshes", "vertices", "spread", "vs Jurin"]] + [
    [lab, f"{SC[k]['runs'][0]['n_vertices']} to {SC[k]['runs'][-1]['n_vertices']}",
     sci(SC[k]["h_eq_spread_rel"], 1), sci(SC[k]["h_eq_max_err_vs_exact"], 1)] for lab, k in _fam]''',
'''def _fam_row(lab: str, k: str) -> list[str]:
    ks = [k, "3d_static_polar"] if k == "3d_static_hex" else [k]      # 'all free': hexagonal and polar together
    return [lab, f"{min(SC[q]['runs'][0]['n_vertices'] for q in ks)} to {max(SC[q]['runs'][-1]['n_vertices'] for q in ks)}",
            sci(max(SC[q]["h_eq_spread_rel"] for q in ks), 1), sci(max(SC[q]["h_eq_max_err_vs_exact"] for q in ks), 1)]


rows = [["meshes", "vertices", "spread", "vs Jurin"]] + [_fam_row(lab, k) for lab, k in _fam]''')
s = rep(s, '''text(s, f"Meshes as computed, at the end of the rise runs (2D: t = {RISE2['t_end']:g} s, "
        f"{100 * RISE2['runs'][-1]['h'][-1] / RISE2['h_J_exact']:.1f}" + NB + "% of the equilibrium height); "''',
'''_end3 = ("" if RISE3 is None else f"; 3D: t = {RISE3['t_end']:g} s, "
         f"{100 * RISE3['runs'][-1]['h'][-1] / RISE3['h_J_exact']:.1f}" + NB + "%")
text(s, f"Meshes as computed, at the end of the rise runs (2D: t = {RISE2['t_end']:g} s, "
        f"{100 * RISE2['runs'][-1]['h'][-1] / RISE2['h_J_exact']:.1f}" + NB + "% of the equilibrium height"
        + _end3 + "); "''')
s = rep(s, '''          f"{sci(RISE2['runs'][-2]['self_err_h_max'], 1)} on 16 against 32; 3D, 3 to 8 rings within {sci(SELF3)}. "
          "The contact-line height. Θ_{Local} stays first order: a diagnostic only."),''',
'''          f"{sci(RISE2['runs'][-2]['self_err_h_max'], 1)} on 16 against 32"
          + ("" if RISE3 is None else f"; 3D rise, {sci(RISE3['runs'][0]['self_err_h_max'], 1)} on 1 ring to "
             f"{sci(RISE3['runs'][-2]['self_err_h_max'], 1)} on 4 against 8")
          + ". The contact-line height. Θ_{Local} stays first order: a diagnostic only."),''')
s = rep(s, '''        text(s, b, x + 0.25, Y0 + 0.7, w3 - 0.45, 1.45, size=12.5)''', '''        text(s, b, x + 0.25, Y0 + 0.7, w3 - 0.45, 1.45, size=12.5 if k == 2 else 12)''')
open(p, 'w').write(s)
print('ok')
