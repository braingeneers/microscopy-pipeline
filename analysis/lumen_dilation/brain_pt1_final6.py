#!/usr/bin/env python3
"""Pt1_V3 final selection (3 arteries + 3 veins chosen by the user from the user_V3 and user_V3_search runs). Layout: a field image with numbered boxes,
b stacked 5-cycle waveforms (own y-axes, 95% CI), c peak-to-peak with 95% CI. usage: brain_pt1_final6.py <brain_dilation_dir> <out_png>"""
import json, sys, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
D, OUT = sys.argv[1:3]
RA = json.load(open(f"{D}/user_V3/clips/Pt1_V3/results.json")); RB = json.load(open(f"{D}/user_V3_search/clips/Pt1_V3/results.json"))
assert all(RA[k] == RB[k] for k in ("crop", "field_origin_native", "work_scale"))
allv = {v["name"]: v for v in RA["vessels"] + RB["vessels"]}
SEL = [("ArU9", "#cb181d", "U9"), ("ArU10b", "#7f2704", "U10b"), ("ArU13", "#fd8d3c", "U13"), ("VnU1", "#08306b", "U1"), ("VnU5p50", "#4292c6", "U5p50"), ("VnU7p150", "#6a51a3", "U7p150")]
img = cv2.cvtColor(cv2.imread(f"{D}/user_V3/clips/Pt1_V3/field_native.png"), cv2.COLOR_BGR2RGB)
cx, cy = RA["crop"][:2]; bx, by = RA["field_origin_native"][:2]; sc = RA["work_scale"]; x5 = np.arange(0, 5, 1/64)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.linewidth": 0.8})
fig = plt.figure(figsize=(11.5, 7.0)); gs = fig.add_gridspec(len(SEL), 3, width_ratios=[1.5, 1.15, 0.9], wspace=0.32, hspace=0.5)
a = fig.add_subplot(gs[:, 0]); a.imshow(img); a.axis("off"); s = fig.add_subplot(gs[:, 2]); axb = []
for i, (nm, col, lab) in enumerate(SEL):
    v = allv[nm]
    p0 = np.array(v["p0"])/sc+[cx, cy]-[bx, by]; p1 = np.array(v["p1"])/sc+[cx, cy]-[bx, by]; w = v["mean_w_native_px"]
    u = (p1-p0)/np.linalg.norm(p1-p0); n = np.array([-u[1], u[0]]); box = np.array([p0-n*1.5*w, p1-n*1.5*w, p1+n*1.5*w, p0+n*1.5*w])
    a.add_patch(Polygon(box, closed=True, fill=False, ec=col, lw=1.3)); c = box.mean(0)
    a.text(c[0]-12, c[1]-12, str(i+1), color=col, fontsize=11, fontweight="bold", bbox=dict(fc="w", alpha=0.7, ec="none", pad=1))
    b = fig.add_subplot(gs[i, 1]); axb.append(b); nb = len(v["waveform"]); ph = (np.arange(nb)+0.5)/nb; xp = np.r_[ph-1, ph, ph+1]; o = np.argsort(xp)
    f = lambda y: np.interp(x5 % 1, xp[o], np.tile(np.array(y), 3)[o])
    b.fill_between(x5, f(v["wave_lo"]), f(v["wave_hi"]), color=col, alpha=0.3, lw=0); b.plot(x5, f(v["waveform"]), color=col, lw=1.4); b.axhline(0, color="0.7", lw=0.5)
    b.set_xlim(0, 5); b.set_ylabel("%d  (%%)" % (i+1), color=col, fontsize=8); b.spines[["top", "right"]].set_visible(False)
    if i < len(SEL)-1: b.set_xticks([])
    else: b.set_xlabel("Cardiac cycles")
    xx = (i-1)*0.14 if i < 3 else 1+(i-4)*0.14; lo, hi = v["pp_ci"]; pp = v["pp_pct"]
    s.errorbar([xx], [pp], yerr=[[pp-lo], [hi-pp]], fmt="o", color=col, capsize=3, ms=6, lw=1.3); s.text(xx, hi+0.1, str(i+1), color=col, ha="center", fontsize=8)
    print(i+1, lab, v["type_guess"], "w %.1f px  pp %.2f [%.2f, %.2f]" % (w, pp, lo, hi))
s.set_xlim(-0.6, 1.6); s.set_ylim(0, None); s.set_xticks([0, 1]); s.set_xticklabels(["Artery", "Vein"]); s.set_ylabel("Peak-to-peak dilation (% of diameter)"); s.spines[["top", "right"]].set_visible(False)
for ax, l in ((a, "a"), (axb[0], "b"), (s, "c")): ax.text(0.0, 1.04, l, transform=ax.transAxes, fontsize=13, fontweight="bold")
fig.text(0.01, 0.01, "Pt1_V3", fontsize=8, color="0.35"); fig.savefig(OUT, dpi=250, bbox_inches="tight")
