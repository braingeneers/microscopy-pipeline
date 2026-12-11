#!/usr/bin/env python3
"""Draw the study's ROIs on representative frames.

Two ROI schemes on the same bioreactor devices, plus the human cortex box:

* Figure 2 ROIs - axis-aligned boxes (x, y, w, h as fraction of frame). The
  organoid boxes carry each organoid's own pulsatility; within-vessel sets the
  perfusion rate; housing is the vibration regressor. These mirror the sets in
  analysis/run_bioreactor.py, run_signed_projection.py and
  run_human_surgical_signed.py (kept here so the overlay is self-contained).

* Pressure / trans-gel dP ROIs - a skewed above/below box pair straddling each
  organoid, following the device's rib lattice: for organoid i (i = 0..3) the
  centres are O + i*u (organoid), O + i*u + v (above) and O + i*u - v (below),
  each box BW x BH. The dP signal is displacement(above) - displacement(below).
  (These were previously only in scratch; committed here so the geometry is kept.)

Frames are private (the source videos are not committed); pass a directory of
single frames named rep1/rep2/rep3/pt1/pt2/pt4 (.png or .jpg).

    python analysis/draw_fig2_rois.py --frames ./frames --out ./roi_overlays
"""
from __future__ import annotations
import argparse, os
import numpy as np
import cv2

# BGR
GREEN=(60,220,60); BLUE=(230,120,40); ORANGE=(0,165,255); MAG=(200,60,200)
GRAY=(150,150,150); CYAN=(230,200,0); YEL=(0,255,255); WHITE=(255,255,255)

# ---- Figure 2 ROIs (x, y, w, h in fraction of frame) ----
FIG2_BIO = {
 "rep1": {"o1":(0.378,0.398,0.082,0.045), "o2":(0.458,0.418,0.082,0.045),
          "within-vessel":(0.045,0.33,0.165,0.17), "open-field":(0.44,0.225,0.30,0.095),
          "housing":(0.36,0.75,0.24,0.10)},
 "rep2": {"o1":(0.260,0.340,0.060,0.060), "o2":(0.330,0.340,0.060,0.060),
          "o3":(0.420,0.320,0.060,0.060), "o4":(0.500,0.300,0.060,0.060),
          "within-vessel":(0.900,0.290,0.100,0.120), "housing":(0.390,0.845,0.220,0.110)},
 "rep3": {"o1":(0.320,0.353,0.060,0.095), "o2":(0.393,0.373,0.060,0.095),
          "o3":(0.467,0.393,0.060,0.095), "o4":(0.540,0.413,0.060,0.095),
          "within-vessel":(0.000,0.330,0.110,0.130), "housing":(0.350,0.850,0.200,0.100)},
}
HUMAN = {"pt1":(0.40,0.30,0.24,0.34), "pt2":(0.436,0.400,0.247,0.440), "pt4":(0.46,0.18,0.20,0.28)}

# ---- Pressure / trans-gel dP ROIs (skewed lattice) ----
DP = {
 "rep1": dict(O=(0.420,0.430), u=(0.063,0.030),  v=(0.020,-0.070),
              wv=(0.045,0.33,0.165,0.17), hou=(0.36,0.75,0.24,0.10)),
 "rep2": dict(O=(0.29,0.37),  u=(0.080,-0.013), v=(0.013,-0.072),
              wv=(0.900,0.290,0.100,0.120), hou=(0.390,0.845,0.220,0.110)),
 "rep3": dict(O=(0.35,0.40),  u=(0.073,0.020),  v=(0.020,-0.073),
              wv=(0.000,0.330,0.110,0.130), hou=(0.350,0.850,0.200,0.100)),
}
BW, BH = 0.050, 0.040


def _rect(img, spec, col, tag, th=3, tagcol=None):
    H, W = img.shape[:2]; x, y, w, h = spec
    cv2.rectangle(img, (int(x*W), int(y*H)), (int((x+w)*W), int((y+h)*H)), col, th)
    if tag:
        cv2.putText(img, tag, (int(x*W)+3, int(y*H)-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, tagcol or col, 2, cv2.LINE_AA)


def _p(W, H, fx, fy):
    return (int(fx*W), int(fy*H))


def draw_fig2_bio(frame, rep):
    img = frame.copy()
    for k, spec in FIG2_BIO[rep].items():
        col = GREEN if k.startswith("o") else {"within-vessel": MAG, "housing": GRAY, "open-field": CYAN}[k]
        _rect(img, spec, col, k.upper() if k.startswith("o") else k)
    return img


def draw_dp(frame, rep):
    img = frame.copy(); H, W = img.shape[:2]; C = DP[rep]
    Ox, Oy = C["O"]; ux, uy = C["u"]; vx, vy = C["v"]
    _rect(img, C["wv"], MAG, "within-vessel"); _rect(img, C["hou"], GRAY, "housing")
    cv2.line(img, _p(W, H, Ox, Oy), _p(W, H, Ox+3*ux, Oy+3*uy), YEL, 2, cv2.LINE_AA)
    for i in range(4):
        ox, oy = Ox+i*ux, Oy+i*uy
        ax, ay = ox+vx, oy+vy; bx, by = ox-vx, oy-vy
        cv2.line(img, _p(W, H, ax, ay), _p(W, H, bx, by), YEL, 1, cv2.LINE_AA)
        _rect(img, (ax-BW/2, ay-BH/2, BW, BH), GREEN, f"a{i+1}")
        _rect(img, (bx-BW/2, by-BH/2, BW, BH), BLUE, f"b{i+1}")
        cv2.circle(img, _p(W, H, ox, oy), 6, ORANGE, -1, cv2.LINE_AA)
        cv2.putText(img, f"o{i+1}", (int(ox*W)+7, int(oy*H)+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ORANGE, 2, cv2.LINE_AA)
    return img


def _header(img, text):
    W = img.shape[1]; bar = np.full((44, W, 3), 245, np.uint8)
    cv2.putText(bar, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def _fit(img, w):
    return cv2.resize(img, (w, int(img.shape[0]*w/img.shape[1])), interpolation=cv2.INTER_AREA)


def _read(frames_dir, stem):
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(frames_dir, stem + ext)
        if os.path.exists(p):
            return cv2.imread(p)
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Draw Figure 2 and pressure ROIs on frames.")
    ap.add_argument("--frames", required=True, help="dir with rep1/rep2/rep3/pt1/pt2/pt4 frames")
    ap.add_argument("--out", required=True, help="output dir")
    ap.add_argument("--panel-width", type=int, default=820)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    PW = a.panel_width

    rows = []
    for rep in ("rep1", "rep2", "rep3"):
        f = _read(a.frames, rep)
        if f is None:
            print("missing", rep); continue
        left = _header(_fit(draw_fig2_bio(f, rep), PW), f"{rep}  -  Figure 2 ROIs")
        right = _header(_fit(draw_dp(f, rep), PW), f"{rep}  -  Pressure ROIs (trans-gel dP)")
        rows.append(np.hstack([left, np.full((left.shape[0], 8, 3), 255, np.uint8), right]))
    if rows:
        gap = np.full((10, rows[0].shape[1], 3), 255, np.uint8)
        grid = rows[0]
        for r in rows[1:]:
            grid = np.vstack([grid, gap, r])
        cv2.imwrite(os.path.join(a.out, "bio_fig2_vs_pressure.png"), grid)
        print("wrote bio_fig2_vs_pressure.png", grid.shape)

    hp = []
    for pt, lab in (("pt1", "Patient 1"), ("pt2", "Patient 2"), ("pt4", "Patient 4")):
        f = _read(a.frames, pt)
        if f is None:
            print("missing", pt); continue
        img = f.copy(); _rect(img, HUMAN[pt], BLUE, "cortex", 3, WHITE)
        hp.append(_header(_fit(img, 640), f"{lab}  -  Figure 2 cortex ROI"))
    if hp:
        hh = max(p.shape[0] for p in hp)
        hp = [cv2.copyMakeBorder(p, 0, hh-p.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in hp]
        strip = hp[0]
        for p in hp[1:]:
            strip = np.hstack([strip, np.full((hh, 8, 3), 255, np.uint8), p])
        cv2.imwrite(os.path.join(a.out, "human_fig2_rois.png"), strip)
        print("wrote human_fig2_rois.png", strip.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
