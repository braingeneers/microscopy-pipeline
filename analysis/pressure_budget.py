#!/usr/bin/env python3
"""B1/B2/B3 static budgets: path segments + minor losses, restriction/Q/offset equivalents, siphon, venous-lumen collapse.  python pressure_budget.py"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
MU, RHO, G, MMHG = 1e-3, 1000.0, 9.81, 133.322
Rq = lambda D, L: 128 * MU * L / (np.pi * D ** 4)          # Pa s/m^3, D,L in m
# (name, D_in mm, D_out mm (flow dir), L mm of the following uniform/tapered run, nominal)  -- from bore_scan.py (0.02 mm sections) and the core path
SEG = [("inlet barb: taper 2.33->1.54 (outside->in)", 1.935, 2.7), ("arterial stub", 2.49, 18.4), ("gel lumen (arterial, molded)", 1.8, 22.9),
       ("arterial stub (to U-bend)", 2.49, 17.0), ("U-bend sleeve/tube", 3.2, 20.4), ("venous stub (to gel)", 3.49, 16.2), ("gel lumen (venous, molded)", 1.8, 22.9),
       ("venous stub (to port)", 3.49, 12.4), ("outlet barb: 3.49 -> step 2.54 -> flare 3.44", 3.0, 3.3)]
# local area changes in flow order: (name, D_up, D_dn)
EVT = [("barb throat 1.54 -> arterial stub 2.49 (sudden expansion)", 1.54, 2.49), ("stub 2.49 -> gel lumen 1.8 (sudden contraction)", 2.49, 1.8), ("gel lumen 1.8 -> stub 2.49 (expansion)", 1.8, 2.49),
       ("stub 2.49 -> U-bend 3.2 (expansion)", 2.49, 3.2), ("U-bend 3.2 -> stub 3.49 (expansion)", 3.2, 3.49), ("stub 3.49 -> gel lumen 1.8 (contraction)", 3.49, 1.8),
       ("gel lumen 1.8 -> stub 3.49 (expansion)", 1.8, 3.49), ("stub 3.49 -> outlet barb 2.54 (contraction)", 3.49, 2.54)]
def Kloss(Du, Dd, Re_d):
    b = (min(Du, Dd) / max(Du, Dd)) ** 2
    if Dd < Du: return 0.5 * (1 - b) + 1.2 * (1 if Re_d < 2000 else 0)       # contraction (+ developing-flow/Hagenbach-like laminar term, ~1.2 on the small bore)
    return (1 - b) ** 2                                                     # Borda-Carnot expansion
def table(Qm=0.06e-6, pk=5.0, quiet=False):
    Rv = sum(Rq(D * 1e-3, L * 1e-3) for _, D, L in SEG); dpv_mean = Rv * Qm / MMHG
    out = {}
    for lab, Q in (("mean", Qm), ("peak", pk * Qm)):
        km = 0; rows = []
        for n, Du, Dd in EVT:
            v = Q / (np.pi * (min(Du, Dd) * 1e-3) ** 2 / 4); Re = RHO * v * min(Du, Dd) * 1e-3 / MU
            dp = Kloss(Du, Dd, Re) * 0.5 * RHO * v * v / MMHG; km += dp; rows.append((n, v, Re, dp))
        out[lab] = (km, rows)
    return Rv, dpv_mean, out
def quad_drop(Q): Rv = table(Q)[0]; return Rv * Q / MMHG, table(Q)[2]["mean"][0]
if __name__ == "__main__":
    Rv, dpv, out = table()
    print("viscous path resistance (fine bores) %.3f mmHg s/mL -> mean drop %.3f mmHg at 0.06 mL/s" % (Rv / 1.33322e8, dpv))
    for lab in ("mean", "peak"):
        km, rows = out[lab]; print("minor losses at %s flow: total %.3f mmHg" % (lab, km))
        for r in rows: print("   %-62s v %.3f m/s Re %5.0f dP %.4f mmHg" % r)
    print("\nrequired equivalents for a 4.0 mmHg mean in->out drop:")
    for Q in (0.02e-6, 0.06e-6, 0.1e-6, 0.2e-6):
        R4 = 4 * MMHG / Q
        print(" Q=%.2f mL/s: R_req %.1f mmHg s/mL (as-designed %.2f); dP_designed visc %.3f + minor %.3f; equivalent long restriction D: " % (Q * 1e6, R4 / 1.33322e8, Rv / 1.33322e8, Rv * Q / MMHG, table(Q)[2]["mean"][0]) +
              ", ".join("L=%g mm -> %.2f mm" % (L, (128 * MU * L * 1e-3 / (np.pi * R4)) ** 0.25 * 1e3) for L in (1, 5, 23)) +
              "; orifice(K=1) d=%.2f mm" % (np.sqrt(4 * Q / np.pi / np.sqrt(2 * 4 * MMHG / RHO)) * 1e3) + "; Re_gel_peak=%.0f" % (4 * RHO * 5 * Q / (np.pi * 1.8e-3 * MU)))
    f = lambda Q: sum(quad_drop(Q)) - 4.0
    try: print("flow at which AS-DESIGNED geometry gives 4.0 mmHg (visc+minor): %.2f mL/s" % (brentq(f, 0.02e-6, 20e-6) * 1e6))
    except Exception as e: print(e)
    print("  tube-flow check: 3-roller pump, 1.758 Hz pulse -> %.1f rpm; Q=0.06 mL/s -> %.3f mL per roller pulse" % (60 * 1.758 / 3, 0.06 / 1.758))
    print("\nsensor offsets: 4.0 mmHg = %.2f cmH2O; 1 cmH2O = 0.736 mmHg; 3 cmH2O = 2.2 mmHg" % (4 / 0.736))
    # return line / siphon
    print("\nreturn tube (ID 4 mm) viscous R per m: %.3f mmHg s/mL ; at 0.06 mL/s per m: %.3f mmHg" % (Rq(4e-3, 1.0) / 1.33322e8, Rq(4e-3, 1.0) * 0.06e-6 / MMHG))
    print("gravity-driven full-bore capacity of a vertical 4 mm tube (Poiseuille): %.1f mL/s  -> at 0.06 mL/s the line cannot run full by gravity alone: free-fall (annular film/slug) flow unless outlet restricted/submerged" % (np.pi * (2e-3) ** 4 * RHO * G / (8 * MU) * 1e6))
    for dp in (7, 10, 15, 25, 35):
        dh = dp * MMHG / (RHO * G) * 100; print(" siphon %.0f mmHg = dh %.1f cm; to read +1.08 at the tap needs: return-line R %.0f mmHg s/mL (=%.0f m of 4 mm tube) OR offset %.1f mmHg (%.1f cmH2O) OR throttled end d(5 mm long)=%.2f mm" % (
              dp, dh, (dp + 1.08) / 0.06, (dp + 1.08) / 0.06 / (Rq(4e-3, 1) / 1.33322e8), dp + 1.08, (dp + 1.08) / 0.736, (128 * MU * 5e-3 / (np.pi * (dp + 1.08) * MMHG / 0.06e-6)) ** 0.25 * 1e3))
    # venous lumen: neo-Hookean plane-strain cylindrical cavity, G_eff matched to FE small-strain slope
    def dp_of(lam, G):             # lam = a/A ; transmural pressure (p_lumen - p_far) in Pa
        k = lam * lam - 1
        f = lambda r: ((r * r / (r * r - k)) - ((r * r - k) / (r * r))) / r         # R^2 = r^2 - (a^2-A^2) (A=1)
        return G * (quad(f, lam, 1e3, limit=400)[0])
    Gfe = MMHG / (2 * 0.0245)                       # FE: radial wall displacement 2.45 % of D?/mmHg at E=3kPa -> G_eff (Pa)
    print("\nvenous lumen collapse (neo-Hookean cylindrical cavity, G_eff=%.0f Pa matched to FE 2.45 %%/mmHg at E=3 kPa; E=3kPa infinite-medium G would be 1000 Pa):" % Gfe)
    for lam in (0.9, 0.8, 0.7, 0.65, 0.5, 0.3):
        print("  a/A=%.2f (area %.0f %% of original): transmural %.1f mmHg (G_eff) | %.1f mmHg (G=1 kPa)" % (lam, 100 * lam ** 2, dp_of(lam, Gfe) / MMHG, dp_of(lam, 1000.0) / MMHG))
    print("  small-strain: infinite medium G=1 kPa dR/R = p/2G = %.1f %%/mmHg ; FE (bonded to rigid plastic) 2.45 %%/mmHg" % (100 * MMHG / 2000))
    print("poroelastic: D=k M/mu ~ 1e-16*3e3/1e-3 = 3e-10 m2/s -> 1 mm in %.1f h, 5 mm in %.1f h" % (1e-6 / 3e-10 / 3600, 25e-6 / 3e-10 / 3600))
    k = 1e-16; dP = 8 * MMHG; Aw = np.pi * 1.8e-3 * 0.023
    print("Darcy seepage media->venous lumen at 8 mmHg over ~4 mm: flux %.1e m/s, total %.1e mL/s (%.0e of Q) ; k=1e-15: x10" % (k / MU * dP / 4e-3, k / MU * dP / 4e-3 * Aw * 1e6, k / MU * dP / 4e-3 * Aw * 1e6 / 0.06))
    print("media head: 2-5 mm = %.2f-%.2f mmHg" % (2e-3 * RHO * G / MMHG, 5e-3 * RHO * G / MMHG))
    print("bubble: C=V/(P_abs): 1 uL air = %.4f uL/mmHg ; 3.1 uL/mmHg needs %.1f mL air" % (1 / 760, 3.1 * 760 / 1000))
