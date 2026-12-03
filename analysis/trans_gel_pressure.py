#!/usr/bin/env python3
"""Trans-gel differential-pressure (ΔP) pipeline for the bioreactor devices.

For each organoid, two ROIs straddle it along the device's skewed rib lattice:
an "above" box and a "below" box. The signed tissue displacement is measured in
each (PCA-projected optical flow, integrated, band-limited, with whole-device
vibration regressed out using a rigid "housing" ROI), and

    ΔP(organoid) = displacement(above) − displacement(below)

is taken as a proxy for the trans-gel pressure drop across that organoid. The
cycle-averaged ΔP waveform (mean ± SD over perfusion cycles) and its peak-to-peak
amplitude are saved per rep; `envelopes` tiles them into a grid.

ROIs follow the skew lattice: organoid i (i = 0..3) centre O + i·u, with the
above/below boxes at O + i·u ± v (each BW×BH). within-vessel sets the perfusion
rate f0; housing is the vibration regressor. (Same geometry as
analysis/draw_fig2_rois.py.)

    python analysis/trans_gel_pressure.py analyze --rep rep1 --video rep1.mov --out dp
    python analysis/trans_gel_pressure.py envelopes --pkldir dp --out dp/dp_envelopes.png

Note on orientation: the flexible perfusion tube and the rigid U-bend are on
opposite sides (see --tube-side / TUBE_FLEX); columns here are ordered by organoid
id, not by distance from the inlet, pending confirmation of which line is the inlet.
"""
from __future__ import annotations
import argparse, os, glob, pickle, sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import cv2
cv2.setNumThreads(1)
sys.path.insert(0, "/home/user/microscopy-pipeline")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pulsatility import load_video_gray, stabilize_frames, highpass
from figures import _bandlimit, _cycles, _spectrum, _regress_out

# skew-lattice + reference ROIs per rep (fractions of frame)
CFG = {
 "rep1": dict(O=(0.420, 0.430), u=(0.063, 0.030),  v=(0.020, -0.070),
              wv=(0.045, 0.33, 0.165, 0.17), hou=(0.36, 0.75, 0.24, 0.10)),
 "rep2": dict(O=(0.29, 0.37),  u=(0.080, -0.013), v=(0.013, -0.072),
              wv=(0.900, 0.290, 0.100, 0.120), hou=(0.390, 0.845, 0.220, 0.110)),
 "rep3": dict(O=(0.35, 0.40),  u=(0.073, 0.020),  v=(0.020, -0.073),
              wv=(0.000, 0.330, 0.110, 0.130), hou=(0.350, 0.850, 0.200, 0.100)),
}
BW, BH = 0.050, 0.040
PER = 100
# side the flexible perfusion tube is on (the rigid U-bend is opposite)
TUBE_FLEX = {"rep1": "right", "rep2": "left", "rep3": "right"}


def _rois(rep):
    C = CFG[rep]
    R = {"within-vessel": "%.4f,%.4f,%.4f,%.4f" % C["wv"],
         "housing": "%.4f,%.4f,%.4f,%.4f" % C["hou"]}
    Ox, Oy = C["O"]; ux, uy = C["u"]; vx, vy = C["v"]
    for i in range(4):
        ox, oy = Ox + i * ux, Oy + i * uy
        ax, ay = ox + vx, oy + vy
        bx, by = ox - vx, oy - vy
        R[f"above_o{i+1}"] = "%.4f,%.4f,%.4f,%.4f" % (ax - BW / 2, ay - BH / 2, BW, BH)
        R[f"below_o{i+1}"] = "%.4f,%.4f,%.4f,%.4f" % (bx - BW / 2, by - BH / 2, BW, BH)
    return R


def _rect_mask(shape, spec):
    H, W = shape
    x, y, w, h = [float(v) for v in spec.split(",")]
    m = np.zeros((H, W), bool)
    m[int(y * H):int((y + h) * H), int(x * W):int((x + w) * W)] = True
    return m


def analyze(video, rep, out_dir, max_frames=900):
    os.makedirs(out_dir, exist_ok=True)
    rois = _rois(rep)
    frames, fps, scale = load_video_gray(video, resize_width=320, frame_stride=2,
                                         max_frames=max_frames, return_scale=True)
    frames = stabilize_frames(frames, mode="euclidean", reference="mid")
    masks = {k: _rect_mask(frames[0].shape, v) for k, v in rois.items()}
    names = list(masks)
    N = len(frames) - 1
    mu = {n: np.zeros(N) for n in names}
    mv = {n: np.zeros(N) for n in names}
    prev = cv2.GaussianBlur(frames[0], (0, 0), 1.0)
    for i in range(1, len(frames)):
        cur = cv2.GaussianBlur(frames[i], (0, 0), 1.0)
        fl = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        u, v = fl[..., 0], fl[..., 1]
        for n in names:
            m = masks[n]; mu[n][i - 1] = u[m].mean(); mv[n][i - 1] = v[m].mean()
        prev = cur

    def signed(n):
        A = np.stack([mu[n] - mu[n].mean(), mv[n] - mv[n].mean()], 1)
        w, V = np.linalg.eigh(A.T @ A)
        return A @ V[:, int(np.argmax(w))]

    sig = {n: signed(n) for n in names}
    f, p = _spectrum(sig["within-vessel"], fps)
    bpm = f * 60; sel = (bpm >= 40) & (bpm <= 160)
    f0 = f[sel][np.argmax(p[sel])]
    hz = np.cumsum(sig["housing"] - sig["housing"].mean())

    def disp(n, ref=None):
        x = _regress_out(_bandlimit(highpass(np.cumsum(sig[n] - sig[n].mean()), fps, 12.0), fps, f0), hz)[0]
        if ref is not None and np.corrcoef(x[:len(ref)], ref[:len(x)])[0, 1] < 0:
            x = -x
        return x

    wv_d = disp("within-vessel")
    D = {n: disp(n, ref=wv_d) for n in names if n != "housing"}
    mean = np.zeros((4, PER)); sd = np.zeros((4, PER)); amp = np.zeros(4); snr = np.zeros(4)
    for i in range(4):
        dp = D[f"above_o{i+1}"] - D[f"below_o{i+1}"]
        C = _cycles(dp, fps, f0, PER)
        if len(C) == 0:
            continue
        m = C.mean(0); mean[i] = m; sd[i] = C.std(0)
        amp[i] = float(np.ptp(m))
        resid = C - m
        snr[i] = float(np.ptp(m) / (resid.std() + 1e-9))
    rec = dict(rep=rep, f0_bpm=round(float(f0 * 60), 1), order=[f"o{i+1}" for i in range(4)],
               mean=mean, sd=sd, amp=[round(float(a), 4) for a in amp],
               snr=[round(float(s), 2) for s in snr], tube_flex=TUBE_FLEX[rep], n_frames=len(frames))
    pkl = os.path.join(out_dir, f"{rep}_dp.pkl")
    pickle.dump(rec, open(pkl, "wb"))
    print(f"[{rep}] f0={rec['f0_bpm']}bpm tube(flex)={rec['tube_flex']} "
          f"ΔP amp o1..o4={rec['amp']} SNR={rec['snr']} -> {pkl}")
    return rec


def envelopes(pkldir, out, loops=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    recs = {}
    for p in sorted(glob.glob(os.path.join(pkldir, "*_dp.pkl"))):
        r = pickle.load(open(p, "rb")); recs[r["rep"]] = r
    reps = [r for r in ("rep1", "rep2", "rep3") if r in recs]
    COL = {"rep1": "#1f6feb", "rep2": "#d1242f", "rep3": "#2da44e"}
    ph = np.append(np.linspace(0, loops, PER * loops, endpoint=False), loops)
    fig = plt.figure(figsize=(11, 2.6 * len(reps)))
    gs = GridSpec(len(reps), 4, figure=fig, hspace=0.5, wspace=0.28,
                  top=0.9, bottom=0.09, left=0.08, right=0.98)
    for ri, rep in enumerate(reps):
        d = recs[rep]
        ylim = 1.1 * max(np.abs(d["mean"][i]).max() + d["sd"][i].max() for i in range(4))
        for ci in range(4):
            ax = fig.add_subplot(gs[ri, ci])
            m = np.append(np.tile(d["mean"][ci], loops), d["mean"][ci][0])
            s = np.append(np.tile(d["sd"][ci], loops), d["sd"][ci][0])
            ax.fill_between(ph, m - s, m + s, color=COL[rep], alpha=0.18, lw=0)
            ax.plot(ph, m, color=COL[rep], lw=1.4)
            ax.axhline(0, color="0.6", lw=0.5)
            ax.set_ylim(-ylim, ylim); ax.set_xlim(0, loops); ax.set_xticks(range(loops + 1))
            ax.text(0.03, 0.92, f"o{ci+1}", transform=ax.transAxes, color=COL[rep], va="top", fontweight="bold")
            ax.text(0.97, 0.92, f"amp {d['amp'][ci]:.2f}", transform=ax.transAxes, color="0.4", ha="right", va="top", fontsize=7)
            if ci == 0:
                ax.set_ylabel(f"{rep}\n(flex tube {d['tube_flex']})\nΔP (a.u.)")
            else:
                ax.set_yticklabels([])
            if ri == 0:
                ax.set_title(f"organoid o{ci+1}", fontsize=9)
            if ri == len(reps) - 1:
                ax.set_xlabel("perfusion cycles")
    fig.suptitle("Trans-gel ΔP waveform (mean ± SD over the perfusion cycle), per organoid", y=0.965, fontsize=12)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)
    for rep in reps:
        print(rep, "amp(o1..o4)", recs[rep]["amp"], "f0", recs[rep]["f0_bpm"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Trans-gel differential-pressure pipeline.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze"); a.add_argument("--rep", required=True, choices=list(CFG))
    a.add_argument("--video", required=True); a.add_argument("--out", default="dp")
    a.add_argument("--max-frames", type=int, default=900)
    e = sub.add_parser("envelopes"); e.add_argument("--pkldir", default="dp")
    e.add_argument("--out", default="dp/dp_envelopes.png"); e.add_argument("--loops", type=int, default=3)
    args = ap.parse_args(argv)
    if args.cmd == "analyze":
        analyze(args.video, args.rep, args.out, args.max_frames)
    else:
        envelopes(args.pkldir, args.out, args.loops)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
