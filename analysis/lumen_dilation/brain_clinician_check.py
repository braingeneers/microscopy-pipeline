#!/usr/bin/env python3
"""clinician_check_<clip>.png: segments excluded as 'ambiguous' artery/vein calls, shown at native resolution with a clean and an outlined inset
each, plus p-p % (95% CI) and the raw-rule pass/fail on the full window and on each time half. usage: brain_clinician_check.py RESULTS_DIR(clips parent) OUT_DIR"""
import json, os, sys, glob
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def poly_native(v, R, pad=1.0):
    sc = R["work_scale"]; cx, cy = R["crop"][:2]; p0 = np.array(v["p0"])/sc+[cx, cy]; p1 = np.array(v["p1"])/sc+[cx, cy]
    t = (p1-p0)/np.hypot(*(p1-p0)); n = np.array([-t[1], t[0]]); H = (0.75*v["mean_w_native_px"]+6)*pad
    return np.array([p0+n*H, p1+n*H, p1-n*H, p0-n*H, p0+n*H]), (p0+p1)/2

def main(rd, out):
    for f in sorted(glob.glob(os.path.join(rd, "clips", "*", "results.json"))):
        R = json.load(open(f)); cdir = os.path.dirname(f); clip = R["clip"]
        vs = [v for v in R["vessels"] if v.get("ambiguous")]
        if not vs: continue
        img = cv2.cvtColor(cv2.imread(os.path.join(cdir, "field_native.png")), cv2.COLOR_BGR2RGB); bx0, by0, bw, bh = R["field_origin_native"]
        n = len(vs); fig = plt.figure(figsize=(24, max(11, 3.3*n)))
        gs = fig.add_gridspec(n, 3, left=0.01, right=0.99, top=0.96, bottom=0.01, width_ratios=[1, 1, 1.15], hspace=0.12, wspace=0.03)
        gl = fig.add_gridspec(1, 1, left=0.01, right=0.50, top=0.96, bottom=0.02)
        # field panel on the left half; insets on right half
        gs = fig.add_gridspec(n, 3, left=0.52, right=0.995, top=0.96, bottom=0.01, width_ratios=[1, 1, 0.95], hspace=0.12, wspace=0.03)
        ax = fig.add_subplot(gl[0]); ax.imshow(img, extent=[bx0, bx0+bw, by0+bh, by0]); ax.axis("off")
        ax.set_title(f"{clip}: segments with an unclear artery/vein call (thin outlines, numbered)", fontsize=12, loc="left")
        for i, v in enumerate(vs):
            poly, mid = poly_native(v, R); ax.plot(poly[:, 0], poly[:, 1], "-", color="#ffee00", lw=0.7)
            ax.text(*(mid+np.array([0, -0.75*v["mean_w_native_px"]-26])), f"{i+1} {v['name']}", color="#ffee00", fontsize=11, weight="bold", ha="center", va="center", bbox=dict(fc="k", ec="none", pad=0.8, alpha=0.55))
        for i, v in enumerate(vs):
            poly, mid = poly_native(v, R); L = v["length_native_px"]; half = max(L/2, 60)+50
            x0, x1 = int(mid[0]-half), int(mid[0]+half); y0, y1 = int(mid[1]-half), int(mid[1]+half)
            for j, outl in enumerate((False, True)):
                a = fig.add_subplot(gs[i, j]); a.imshow(img, extent=[bx0, bx0+bw, by0+bh, by0], interpolation="lanczos"); a.set_xlim(x0, x1); a.set_ylim(y1, y0); a.set_xticks([]); a.set_yticks([])
                for s in a.spines.values(): s.set_visible(False)
                if outl: a.plot(poly[:, 0], poly[:, 1], "-", color="#ffee00", lw=0.6)
                a.set_title(f"{i+1} {v['name']}  ({'outlined' if outl else 'clean'}; {2*half:.0f} px native)", fontsize=8, loc="left")
            t = fig.add_subplot(gs[i, 2]); t.axis("off"); h = v["halves"]
            ok = lambda b: "PASS" if b else "fail"
            txt = (f"{i+1}  {v['name']}   width {v['mean_w_native_px']:.0f} px native\n\n"
                   f"p-p {v['pp_pct']:.2f} %  (95% CI {v['pp_ci'][0]:.2f} - {v['pp_ci'][1]:.2f})\n"
                   f"null 95th pct {v['null_p95']:.2f} %\n\n"
                   f"full window:  {ok(v['raw_detected_full'])}\n"
                   f"half 1:  p-p {h[0]['pp_pct']:.2f} % [{h[0]['pp_ci'][0]:.2f}, {h[0]['pp_ci'][1]:.2f}]\n   null95 {h[0]['null_p95']:.2f}   {ok(h[0]['detected'])}\n"
                   f"half 2:  p-p {h[1]['pp_pct']:.2f} % [{h[1]['pp_ci'][0]:.2f}, {h[1]['pp_ci'][1]:.2f}]\n   null95 {h[1]['null_p95']:.2f}   {ok(h[1]['detected'])}\n"
                   f"half-waveform r = {v['half_waveform_corr']:.2f}\n\n"
                   f"{'passes all statistical tests' if (v['raw_detected_full'] and h[0]['detected'] and h[1]['detected'] and v['half_waveform_corr'] > 0.5) else 'fails at least one statistical test'}")
            t.text(0, 0.98, txt, va="top", family="monospace", fontsize=9)
        fig.savefig(os.path.join(out, f"clinician_check_{clip}.png"), dpi=70); plt.close(fig); print("wrote", clip, [v["name"] for v in vs])

if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
