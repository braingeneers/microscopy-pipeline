#!/usr/bin/env python3
"""User-marked Pt1_V3 segments: table of all segments + figure (a field with numbered boxes, b stacked 5-cycle waveforms with 95% CI,
c p-p with 95% CI grouped Artery/Vein) in the layout of brain_pt1_best_view.py. Only segments that pass the raw rule and are not flagged as bad fits are plotted.
usage: brain_user_v3_figure.py <user_V3_dir> <out_png> [--exclude U3,U5 ...]   (user_V3_dir holds clips/Pt1_V3/results.json and segmap.json)"""
import json, sys, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
D, OUT = sys.argv[1:3]; EXC = set(sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[3] == "--exclude" else set()
R = json.load(open(f"{D}/clips/Pt1_V3/results.json")); M = {m["run"]: m for m in json.load(open(f"{D}/segmap.json"))}
img = cv2.cvtColor(cv2.imread(f"{D}/clips/Pt1_V3/field_native.png"), cv2.COLOR_BGR2RGB)
V = [v for v in R["vessels"] if v["raw_detected_full"] and M[v["name"]]["user"] not in EXC]
V.sort(key=lambda v: (v["type_guess"] != "artery", int("".join(ch for ch in M[v["name"]]["user"][1:].split("p")[0].split("m")[0] if ch.isdigit()))))
cx, cy = R["crop"][:2]; bx, by = R["field_origin_native"][:2]; sc = R["work_scale"]
AC = ["#cb181d", "#7f2704", "#d94801", "#e7298a", "#fd8d3c", "#a50f15", "#9e0142", "#ef6548", "#b30000", "#fc4e2a", "#800026"]; VC = ["#08306b", "#4292c6", "#6a51a3", "#2171b5", "#084594", "#807dba", "#41b6c4"]
na = nv = 0; cols = []
for v in V:
    if v["type_guess"] == "artery": cols.append(AC[na % len(AC)]); na += 1
    else: cols.append(VC[nv % len(VC)]); nv += 1
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.linewidth": 0.8})
fig = plt.figure(figsize=(11.5, max(4, 1.1*len(V)))); gs = fig.add_gridspec(len(V), 3, width_ratios=[1.5, 1.15, 0.9], wspace=0.32, hspace=0.5)
a = fig.add_subplot(gs[:, 0]); a.imshow(img); a.axis("off"); s = fig.add_subplot(gs[:, 2]); x5 = np.arange(0, 5, 1/64); ia = iv = 0
for i, (v, col) in enumerate(zip(V, cols)):
    p0 = np.array(v["p0"])/sc+[cx, cy]-[bx, by]; p1 = np.array(v["p1"])/sc+[cx, cy]-[bx, by]; w = v["mean_w_native_px"]
    u = (p1-p0)/np.linalg.norm(p1-p0); n = np.array([-u[1], u[0]]); box = np.array([p0-n*1.5*w, p1-n*1.5*w, p1+n*1.5*w, p0+n*1.5*w])
    a.add_patch(Polygon(box, closed=True, fill=False, ec=col, lw=1.3)); c = box.mean(0)
    a.text(c[0]-12, c[1]-12, str(i+1), color=col, fontsize=10, fontweight="bold", bbox=dict(fc="w", alpha=0.7, ec="none", pad=1))
    b = fig.add_subplot(gs[i, 1]); nb = len(v["waveform"]); ph = (np.arange(nb)+0.5)/nb; xp = np.r_[ph-1, ph, ph+1]; o = np.argsort(xp)
    f = lambda y: np.interp(x5 % 1, xp[o], np.tile(np.array(y), 3)[o])
    b.fill_between(x5, f(v["wave_lo"]), f(v["wave_hi"]), color=col, alpha=0.3, lw=0); b.plot(x5, f(v["waveform"]), color=col, lw=1.4); b.axhline(0, color="0.7", lw=0.5)
    b.set_xlim(0, 5); b.set_ylabel("%d  (%%)" % (i+1), color=col, fontsize=8); b.spines[["top", "right"]].set_visible(False)
    if i < len(V)-1: b.set_xticks([])
    else: b.set_xlabel("Cardiac cycles")
    if v["type_guess"] == "artery": xx = (ia-(na-1)/2)*0.14; ia += 1
    else: xx = 1+(iv-(nv-1)/2)*0.14; iv += 1
    lo, hi = v["pp_ci"]; pp = v["pp_pct"]
    s.errorbar([xx], [pp], yerr=[[pp-lo], [hi-pp]], fmt="o", color=col, capsize=3, ms=6, lw=1.3); s.text(xx, hi+0.08, str(i+1), color=col, ha="center", fontsize=8)
s.set_xlim(-0.6, 1.6); s.set_ylim(0, None); s.set_xticks([0, 1]); s.set_xticklabels(["Artery", "Vein"]); s.set_ylabel("Peak-to-peak dilation (% of diameter)"); s.spines[["top", "right"]].set_visible(False)
for ax, l in ((a, "a"), (fig.axes[2], "b"), (s, "c")): ax.text(0.0, 1.04, l, transform=ax.transAxes, fontsize=13, fontweight="bold")
fig.text(0.01, 0.01, "Pt1_V3, user-marked segments: " + ", ".join(f"{i+1}={M[v['name']]['user']}" for i, v in enumerate(V)), fontsize=7, color="0.35")
fig.savefig(OUT, dpi=200, bbox_inches="tight")
