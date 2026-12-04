#!/usr/bin/env python3
"""final_coupled_outlet.png from the pickles written by gel_cavity_outlet.py.   python outlet_figure.py OUT"""
import os, sys, pickle, glob, textwrap, numpy as np
os.environ["GEL_ANCHOR"] = "sensors3"      # these pickles are the earlier (input-waveform) outlet fits: reproduce them with the old pressure model; no re-anchored solution needed
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.integrate import quad
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1]; sys.argv = ["x", OUT]
import gel_cavity_outlet as O
L = O.get_line(); C = O.C; M = O.M; MMHG = C.MMHG; SENS = C.SENS
ld = lambda k: pickle.load(open(os.path.join(OUT, "outlet_fit_%s.pkl" % k), "rb"))
base = ld("lumped"); tubeonly = ld("tubeD_mid"); tc = ld("profC_1"); qs = ld("qs_0.33")
fig = plt.figure(figsize=(19, 12.5), facecolor="white"); gs = fig.add_gridspec(2, 3, left=0.05, right=0.985, top=0.86, bottom=0.07, wspace=0.26, hspace=0.34)
ax = fig.add_subplot(gs[0, 0]); s = L.s; LA, LB = M.seg_bounds["LA"], M.seg_bounds["LB"]
for m in (L.gel_seg & L.art_seg, L.gel_seg & ~L.art_seg):
    ss = s[:-1][m]; ax.axvspan(ss[0], ss[-1] + 0.5, color="#c6dbef", alpha=0.5, lw=0)
for r, col, lab in ((base, "#6a51a3", "lumped R_out + C_x (previous fit, cost %.2f)" % base["cost"]), (tubeonly, "#e6550d", "soft-tube outlet only, L free = %.2f m (cost %.2f)" % (tubeonly["d"]["Ltube"], tubeonly["cost"])),
                    (tc, "#238b45", "soft tube outlet 1.0 m + inlet tube shunt C_in = %.1f uL/mmHg (cost %.2f)" % (tc["d"]["Cin"], tc["cost"]))):
    ax.plot(s, (r["p"].max(0) - r["p"].min(0)) / MMHG, color=col, lw=2, label=lab)
for k, x, mk in (("input", 0, "v"), ("midpoint", LA + LB / 2, "o"), ("output", M.S_TOT - 0.5, "s")): ax.plot([x], [np.ptp(SENS[k + "_mean"])], mk, color="0.65" if k == "input" else "k", ms=9, mfc="white" if k == "input" else "k")
ax.set_xlabel("path length s (mm)"); ax.set_ylabel("pulse p-p (mmHg)"); ax.set_ylim(0, 6); ax.legend(fontsize=7.5, loc="upper right"); ax.grid(alpha=0.3); ax.set_title("A  Pulse amplitude along path (black: anchors; grey: input, not used)", loc="left", fontsize=10.5)
ax = fig.add_subplot(gs[0, 1]); Ls = [0.1, 0.3, 0.6, 1.0, 1.5, 2.5, 4.0]; c = [ld("profC_%g" % l)["cost"] for l in Ls]
ax.plot(Ls, c, "o-", color="#238b45", label="tube + inlet shunt C_in (E, D_art, D_ven, C_in free)"); ax.axhline(base["cost"], color="#6a51a3", ls="--", label="lumped fit (R_out, C_x free)")
ax.plot([tubeonly["d"]["Ltube"]], [tubeonly["cost"]], "s", color="#e6550d", label="tube only (no C_in), L free"); qq = [(0.33, "qs_0.33"), (0.67, "qs_0.67"), (1.67, "qs_1.67"), (3.33, "qs_3.33")]
ax.plot([ld(k)["d"]["Ltube"] for _, k in qq], [ld(k)["cost"] for _, k in qq], "^", color="#3182bd", label="tube only, L free, flow amplitude x0.33/0.67/1.67/3.33")
for (q, k) in qq: ax.annotate("x%.2g" % q, (ld(k)["d"]["Ltube"], ld(k)["cost"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("outlet silicone tube length L (m), ID 4 mm, wall 1 mm, E_sil 1.5 MPa (ASSUMED)"); ax.set_ylabel("fit cost (video + midpoint + output, input weak)"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3, which="both")
ax.set_title("B  Does the fit improve with a real return tube?", loc="left", fontsize=10.5)
ax = fig.add_subplot(gs[0, 2]); rows = [ld("profC_%g" % l)["d"] for l in Ls]
for key, col, lab in (("E", "#d94801", "E (kPa)"), ("Cin", "#08519c", "C_in (uL/mmHg)"), ("Da", "#31a354", "D_art gel (mm)"), ("Dv", "#756bb1", "D_ven gel (mm)")): ax.plot(Ls, [r[key] for r in rows], "o-", color=col, label=lab)
ax.set_xscale("log"); ax.set_xlabel("outlet tube length (m)"); ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_title("C  Fitted parameters vs L (tube + C_in model); D bounded 0.4-1.8 mm", loc="left", fontsize=10.5)
# D: siphon
ax = fig.add_subplot(gs[1, 0]); dh = np.linspace(0, 50, 100); ax.plot(dh, -dh * 0.736 + 0.07, color="#a63603", lw=2, label="full liquid siphon: p_tap = -rho g dh + viscous")
ax.axhspan(1.08 - 2.2, 1.08 + 2.2, color="0.8", alpha=0.6, label="MEASURED 1.08 mmHg ± 3 cmH2O zero offset"); ax.axvline(9.5, color="k", ls=":"); ax.text(11, -30, "user: drop >= 7 mmHg\n(dh >= 9.5 cm)", fontsize=8)
ax.set_xlabel("height drop dh to the reservoir water level (cm)"); ax.set_ylabel("static pressure at the output tap (mmHg)"); ax.set_ylim(-37, 6); ax.legend(fontsize=7.8, loc="lower left"); ax.grid(alpha=0.3)
ax.set_title("D  A full siphon is inconsistent with a positive output reading", loc="left", fontsize=10.5)
# E: collapse
ax = fig.add_subplot(gs[1, 1])
def dp_of(lam, G):
    k = lam * lam - 1; f = lambda r: ((r * r / (r * r - k)) - ((r * r - k) / (r * r))) / r
    return G * quad(f, lam, 1e3, limit=400)[0]
lam = np.linspace(0.97, 0.3, 60); Gfe = MMHG / (2 * 0.0245)
ax.plot([dp_of(l, Gfe) / MMHG for l in lam], 100 * lam ** 2, color="#d94801", lw=2, label="neo-Hookean cavity, G_eff matched to the 3D FE (E=3 kPa)")
ax.plot([dp_of(l, 500.0) / MMHG for l in lam], 100 * lam ** 2, color="#fdae6b", lw=2, label="softer gel (E = 1.5 kPa)")
for v in (7, 15, 35): ax.axvline(-v, color="k", ls=":", lw=0.8)
ax.set_xlim(-40, 0); ax.set_ylim(0, 100); ax.set_xlabel("transmural pressure, lumen - gel exterior (mmHg)"); ax.set_ylabel("venous lumen area (% of molded)"); ax.legend(fontsize=7.8, loc="upper right"); ax.grid(alpha=0.3)
ax.set_title("E  Venous lumen under siphon suction (dotted: 7, 15, 35 mmHg)", loc="left", fontsize=10.5)
ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
txt = ["Key results (details: dilation_and_pressure_notes.md)", "",
       "Tube + inlet shunt compliance fits better than the lumped fit (cost %.2f vs %.2f)" % (tc["cost"], base["cost"]),
       "  needs C_in ~ %.0f uL/mmHg = ~1.2-1.6 m of the same 4 mm soft silicone on the inlet side" % tc["d"]["Cin"],
       "  (7-12 uL/mmHg per m for wall 1.0-0.8 mm, E 1.5-1 MPa).  Bubbles: 0.01-0.2 uL/mmHg: no.",
       "Outlet tube alone (no C_in): fit worse (cost %.2f), L -> %.2f m." % (tubeonly["cost"], tubeonly["d"]["Ltube"]),
       "Outlet length itself is NOT constrained (cost flat for 0.6-2.5 m).",
       "(Earlier fit: input at weight 0.2; the re-anchored fits are in final_reanchor_scenarios.png.)", "Data prefer E ~ 1.4-1.7 kPa, D_ven 0.6-1.0 mm (narrowed), D_art 0.8-1.8 mm, input p-p 2-2.5 mmHg.",
       "Flow amplitude: tube-only fits prefer <= 0.7x the assumed pulse flow (needs long tube).", "",
       "Mean drop 4.0 mmHg: as-designed 0.11 (viscous) + 0.01 (minor) at 0.06 mL/s;",
       "  would need Q = 0.9 mL/s, or a 0.27-0.57 mm equivalent restriction,",
       "  or ~7-15 bubble-Jamin thresholds (0.3-0.6 mmHg each), or +5.4 cmH2O offset.",
       "Full siphon (>= 7 mmHg) contradicts +1.08 mmHg at the tap unless a",
       "  throttled end (~0.3 mm), 11+ cmH2O sensor offset, or air in the return."]
# wrap every line to the axes width (the box was clipped on the right): ~84 monospace characters fit at 7 pt in this panel
wrapped = "\n".join("\n".join(textwrap.wrap(l, 84, subsequent_indent="    ")) if l.strip() else "" for l in txt)
ax.text(0.0, 1.0, wrapped, va="top", fontsize=7.0, family="DejaVu Sans Mono", linespacing=1.35, clip_on=False)
fig.text(0.01, 0.985, "Coupled model with a soft-silicone return/inlet line, free gel-lumen diameters and flow amplitude", fontsize=15, weight="bold", va="top")
fig.text(0.01, 0.945, "PREDICTED: STL bores, gel compliance (3D FE, E in kPa), tube law (Lame + Womersley transmission line).  ASSUMED: tube ID 4 mm, wall 1 mm, E_sil 1.5 MPa, loss tan 0.05, luer-barb end 0.14 mmHg s/mL (estimate), pump waveform.\n"
         "FITTED: E, D_art, D_ven (0.4-1.8 mm), inlet shunt C_in, tube length.  Fits are multi-start local searches; parameter ranges in the notes come from the spread across the L profile, not from a formal CI.", fontsize=9, va="top", color="0.25", linespacing=1.4)
fig.savefig(os.path.join(OUT, "final_coupled_outlet.png"), dpi=100); print("ok")
