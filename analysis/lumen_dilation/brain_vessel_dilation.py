#!/usr/bin/env python3
"""Cardiac-cycle dilation of cortical surface (pial) vessels from an intra-operative video.

Per clip:
  1. probe + decode a cropped / down-scaled green-channel working copy with ffmpeg (no 4K frames in RAM)
  2. characterise the clip (global stability, sharpness, glare, usable window) and pick the best window
  3. tissue-motion signal (whole-ROI ECC translation) -> pulse + respiration frequency, cardiac phase
  4. choose straight vessel segments (auto from a multi-scale ridge map, or from --vessels JSON)
  5. per vessel: local patch registration (ECC translation, i.e. vessel's own frame), perpendicular
     profiles along the segment, per-frame fit of a Gaussian-blurred top-hat (erf edges) -> diameter;
     cross-checks: free-blur fit, gradient-peak width (threshold-free), half-maximum width
  6. beat-average on cardiac phase, bootstrap CI over beats, circular-shift null, split-half (interleaved
     profiles) agreement, A/B coherence, phase vs tissue motion, artefact diagnostics
Outputs per clip: <out>/clips/<clip>/{results.json, notes.md, summary.png, vessels.json}

Combine several clip results:  brain_vessel_dilation.py --combine <out>   (writes brain_dilation_summary.png,
brain_dilation_results.json, brain_dilation_notes.md in <out>)

Pixels are reported at NATIVE video resolution (work-pixels / work scale) so clips are comparable.
Usage:  python3 -I brain_vessel_dilation.py VIDEO --out OUT [--roi x0,y0,x1,y1 (fractions)] [--vessels vessels.json]
"""
import argparse, glob, json, os, re, subprocess, sys, time
import numpy as np, cv2
from scipy import signal, ndimage, special
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

FFMPEG = None
def ffmpeg_exe():
    global FFMPEG
    if FFMPEG is None:
        try:
            import imageio_ffmpeg; FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            FFMPEG = "ffmpeg"
    return FFMPEG

# ----------------------------------------------------------------------------- decode / probe
def probe(video):
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", video], capture_output=True, text=True).stderr
    m = re.search(r"Video:.*?, (\d{2,5})x(\d{2,5})", r); W, H = int(m.group(1)), int(m.group(2))
    fps = float(re.search(r"([\d.]+) fps", r).group(1))
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r); dur = int(d.group(1))*3600+int(d.group(2))*60+float(d.group(3))
    codec = re.search(r"Video: (\w+)", r).group(1)
    return dict(width=W, height=H, fps=fps, duration=dur, codec=codec, n_frames=int(round(dur*fps)))

def decode_work(video, info, roi, scale, workdir, max_sec=None):
    """Green plane of cropped ROI, scaled by `scale`, uint8 (T,h,w). Cached as raw file."""
    W, H = info["width"], info["height"]
    x0, y0, x1, y1 = roi; cx, cy = int(round(x0*W))//2*2, int(round(y0*H))//2*2
    cw, ch = int(round((x1-x0)*W))//2*2, int(round((y1-y0)*H))//2*2
    ww, wh = int(cw*scale)//2*2, int(ch*scale)//2*2
    tag = f"{cx}_{cy}_{cw}_{ch}_{ww}x{wh}"
    os.makedirs(workdir, exist_ok=True)
    path = os.path.join(workdir, f"work_{tag}.u8")
    meta = dict(crop=(cx, cy, cw, ch), work=(ww, wh), scale=ww/cw, path=path)
    if not os.path.exists(path):
        cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", video] + (["-t", str(max_sec)] if max_sec else []) + \
              ["-an", "-vf", f"crop={cw}:{ch}:{cx}:{cy},scale={ww}:{wh}:flags=area,format=gbrp,extractplanes=g",
               "-pix_fmt", "gray", "-f", "rawvideo", "-"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE); fs = ww*wh
        with open(path + ".part", "wb") as f:
            while True:
                b = p.stdout.read(fs*50)
                if not b: break
                f.write(b)
        p.wait(); os.replace(path + ".part", path)
    n = os.path.getsize(path)//(ww*wh)
    G = np.memmap(path, np.uint8, "r", shape=(n, wh, ww))
    return G, meta

def ref_rgb(video, info, meta, t, out_png):
    cx, cy, cw, ch = meta["crop"]; ww, wh = meta["work"]
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", video, "-frames:v", "1",
                    "-vf", f"crop={cw}:{ch}:{cx}:{cy},scale={ww}:{wh}:flags=area", "-y", out_png], check=True)
    return cv2.cvtColor(cv2.imread(out_png), cv2.COLOR_BGR2RGB)

# ----------------------------------------------------------------------------- helpers
def dog(img, s1=1.0, s2=10.0):
    img = img.astype(np.float32)
    return cv2.GaussianBlur(img, (0, 0), s1) - cv2.GaussianBlur(img, (0, 0), s2)

CRIT = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
def ecc_shift(templ, img, init=(0., 0.)):
    w = np.array([[1, 0, init[0]], [0, 1, init[1]]], np.float32)
    try:
        cc, w = cv2.findTransformECC(templ, img, w, cv2.MOTION_TRANSLATION, CRIT, None, 3)
        return float(w[0, 2]), float(w[1, 2]), float(cc)
    except cv2.error:
        return np.nan, np.nan, np.nan

def bandpass(x, fs, lo, hi, order=3):
    sos = signal.butter(order, [lo, hi], "bandpass", fs=fs, output="sos"); return signal.sosfiltfilt(sos, x)
def highpass(x, fs, fc, order=3):
    sos = signal.butter(order, fc, "highpass", fs=fs, output="sos"); return signal.sosfiltfilt(sos, x)
def fill_nan(x):
    x = np.array(x, float); bad = ~np.isfinite(x)
    if bad.all(): return np.zeros_like(x)
    if bad.any(): x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad])
    return x

# ----------------------------------------------------------------------------- 2. characterisation
def characterise(G, fs, step=1):
    T = len(G); sh = np.full((T, 2), np.nan); sharp = np.zeros(T); bright = np.zeros(T); sat = np.zeros(T); cc = np.zeros(T)
    ref = np.median(G[::max(1, T//40)], axis=0).astype(np.uint8)
    d = lambda im: dog(cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 1.5, 12)
    tr = d(ref); prev = (0., 0.)
    for i in range(T):
        fr = np.asarray(G[i]); x, y, c = ecc_shift(tr, d(fr), prev)
        if np.isfinite(x): prev = (x, y); sh[i] = (2*x, 2*y)          # back to work px
        else: prev = (0., 0.)
        cc[i] = c; sharp[i] = cv2.Laplacian(fr, cv2.CV_32F).var(); bright[i] = fr.mean(); sat[i] = (fr >= 250).mean()
    return dict(shift=sh, sharp=sharp, bright=bright, sat=sat, ecc_cc=cc, ref=ref)

def frame_quality(ch, fs):
    """good = shift near its 2 s running median (no jerk), sharp, not blurred/lost."""
    sh = ch["shift"].copy()
    for k in range(2): sh[:, k] = fill_nan(sh[:, k])
    w = int(fs*2)|1
    dev = np.hypot(*(sh - np.stack([ndimage.median_filter(sh[:, k], w, mode="nearest") for k in range(2)], 1)).T)
    sm = ndimage.median_filter(ch["sharp"], int(fs*3)|1, mode="nearest")
    good = (dev < 3.0) & (ch["sharp"] > 0.75*sm) & np.isfinite(ch["shift"][:, 0]) & (ch["ecc_cc"] > 0.3)
    return good, dev, sh

def pick_window(good, ch, fs, win_s):
    T = len(good); L = min(T, int(win_s*fs)); best = (None, 1e9)
    sh = ch["shift"]
    for s in range(0, T-L+1, int(fs*2)):
        g = good[s:s+L]; x = fill_nan(sh[s:s+L, 0]); y = fill_nan(sh[s:s+L, 1])
        drift = np.hypot(np.ptp(ndimage.uniform_filter1d(x, int(fs*3))), np.ptp(ndimage.uniform_filter1d(y, int(fs*3))))
        sc = (1-g.mean())*10 + drift/10 + np.std(ch["bright"][s:s+L])/20
        if sc < best[1]: best = ((s, s+L), sc)
    return best[0], best[1]

# ----------------------------------------------------------------------------- 3. pulse / respiration
def pulse_analysis(G, win, ch, fs, hr_band=(0.8, 2.5), resp_band=(0.1, 0.5), roi_local=None):
    s0, s1 = win; T = s1-s0
    ref = np.median(G[s0:s1:max(1, T//40)], axis=0).astype(np.uint8)
    d = lambda im: dog(cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 1.5, 12)
    tr = d(ref); prev = (0., 0.); sh = np.full((T, 2), np.nan)
    for i in range(T):
        x, y, c = ecc_shift(tr, d(np.asarray(G[s0+i])), prev)
        if np.isfinite(x): prev = (x, y); sh[i] = (2*x, 2*y)
    sh = np.stack([fill_nan(sh[:, 0]), fill_nan(sh[:, 1])], 1)
    inten = np.array([np.asarray(G[s0+i][::4, ::4]).mean() for i in range(T)])
    hp = np.stack([highpass(sh[:, k], fs, 0.08) for k in range(2)], 1)
    u, s, vt = np.linalg.svd(hp - hp.mean(0), full_matrices=False)
    # choose motion axis with the strongest cardiac peak among PC1/PC2/x/y/intensity
    cands = {"pc1": u[:, 0]*s[0], "pc2": u[:, 1]*s[1], "x": hp[:, 0], "y": hp[:, 1], "intensity": highpass(inten, fs, 0.08)}
    res = {}
    for k, v in cands.items():
        f, P = signal.welch(v - v.mean(), fs, nperseg=min(T, int(fs*20)), noverlap=None)
        m = (f >= hr_band[0]) & (f <= hr_band[1]); pk, _ = signal.find_peaks(P[m]); i = pk[np.argmax(P[m][pk])] if len(pk) else np.argmax(P[m]); fh = f[m][i]     # interior peak only: avoids the band edge sitting on the respiration skirt
        near = (np.abs(f-fh) < 0.12); far = m & ~(np.abs(f-fh) < 0.3)
        res[k] = dict(f=float(fh), snr=float(P[m][i]/np.median(P[far])) if far.any() else np.nan, f_axis=f, P=P)
    best = max(("pc1", "pc2", "x", "y"), key=lambda k: res[k]["snr"])
    fh = res[best]["f"]; sig = cands[best]
    f, P = signal.welch(sig - sig.mean(), fs, nperseg=min(T, int(fs*20)))
    mr = (f >= resp_band[0]) & (f <= resp_band[1]); fr = float(f[mr][np.argmax(P[mr])])
    # refine HR to a finer grid (zero-padded periodogram peak)
    nfft = 2**int(np.ceil(np.log2(T*8))); pg = np.abs(np.fft.rfft((sig-sig.mean())*np.hanning(T), nfft))**2; ff = np.fft.rfftfreq(nfft, 1/fs)
    mm = (ff > fh-0.15) & (ff < fh+0.15); fh = float(ff[mm][np.argmax(pg[mm])])
    bp = bandpass(sig, fs, max(0.4, fh-0.35), fh+0.35)
    phase = np.angle(signal.hilbert(bp))                 # 0 at maximum of band-passed motion
    return dict(f_hr=fh, bpm=fh*60, f_resp=fr, snr=res[best]["snr"], axis=best, snr_all={k: res[k]["snr"] for k in cands},
                motion=sig, motion_bp=bp, phase=np.mod(phase, 2*np.pi), shift=sh, f_axis=f, P_motion=P, intensity=inten)

# ----------------------------------------------------------------------------- 4. vessel selection
def ridge_map(g, sigmas=(1.5, 2.2, 3.2, 4.5, 6.5)):
    from skimage.feature import hessian_matrix, hessian_matrix_eigvals
    gn = g.astype(np.float32)/(cv2.GaussianBlur(g.astype(np.float32), (0, 0), 25)+5)
    R = np.zeros(g.shape, np.float32); S = np.zeros(g.shape, np.float32)
    for s in sigmas:
        H = hessian_matrix(gn, sigma=s, order="rc", use_gaussian_derivatives=False)
        ev = hessian_matrix_eigvals(H); l1 = ev[0]; l2 = ev[1]            # l1 >= l2
        r = np.clip(l1, 0, None)*s*s*np.exp(-(np.abs(l2)/(np.abs(l1)+1e-6))**2/0.5*0.0)
        r = r*(np.abs(l2) < 0.6*np.abs(l1))                                # line-like only
        up = r > R; R[up] = r[up]; S[up] = s
    return R, S

def auto_vessels(gmean, rgb, field=None, n_vein=4, n_art=4, edge=20, bor_thr=1.0):
    from skimage.morphology import skeletonize
    from skimage.filters import apply_hysteresis_threshold
    from skimage.measure import label
    R, S = ridge_map(gmean)
    valid = np.zeros(R.shape, bool); valid[edge:-edge, edge:-edge] = True
    glare = cv2.dilate((gmean >= 245).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    bright_tissue = cv2.GaussianBlur(gmean.astype(np.float32), (0, 0), 20) > 60
    valid &= ~glare & bright_tissue
    if field is not None: valid &= field
    hi = np.percentile(R[valid], 98.5); lo = np.percentile(R[valid], 92)
    mask = apply_hysteresis_threshold(R, lo, hi) & valid
    sk = skeletonize(mask)
    nb = ndimage.convolve(sk.astype(np.uint8), np.ones((3, 3)), mode="constant") - 1
    junc = sk & (nb >= 3); jd = cv2.dilate(junc.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    br = sk & ~jd; lab = label(br, connectivity=2)
    cands = []
    for l in range(1, lab.max()+1):
        ys, xs = np.nonzero(lab == l)
        if len(xs) < 22: continue
        pts = order_path(xs, ys)
        if pts is None: continue
        sg = float(np.median(S[ys, xs])); Lseg = int(np.clip(9*sg*1.2+10, 26, 70))
        if len(pts) < Lseg: Lseg = len(pts)
        if Lseg < 22: continue
        best = None
        for a in range(0, len(pts)-Lseg+1, 3):
            seg = pts[a:a+Lseg]; c = seg.mean(0); u, s, vt = np.linalg.svd(seg-c); dev = (seg-c)@vt[1]
            rms = np.sqrt((dev**2).mean())
            if rms > 1.3 or s[0] < 0.9*np.sqrt(len(seg))*0.0: continue
            strength = float(np.mean([R[int(round(p[1])), int(round(p[0]))] for p in seg]))
            if best is None or strength > best[0]: best = (strength, seg[0].copy(), seg[-1].copy(), rms)
        if best is None: continue
        p0, p1 = best[1], best[2]; ln = np.hypot(*(p1-p0))
        if ln < 20: continue
        cands.append(dict(strength=best[0], p0=p0.tolist(), p1=p1.tolist(), sigma=sg, rms=best[3], length=float(ln)))
    # colour classify, then pick veins (purple) and arteries (red) spread over sizes inside the field
    for c in cands:
        c["w_px_work"] = 2.2*c["sigma"]; c["colour"] = classify(rgb, c, 1.0); c["is_purple"] = c["colour"]["b_over_r"] > bor_thr
        if field is not None:
            for q in (c["p0"], c["p1"]):
                x, y = int(round(q[0])), int(round(q[1]))
                if not field[min(max(y, 0), field.shape[0]-1), min(max(x, 0), field.shape[1]-1)]: c["strength"] = 0
    cands = [c for c in cands if c["strength"] > 0]
    def pick(cs, n):
        out = []
        for c in sorted(cs, key=lambda c: -c["strength"]*np.sqrt(c["length"])):
            mid = (np.array(c["p0"])+np.array(c["p1"]))/2
            if all(np.hypot(*(mid-(np.array(o["p0"])+np.array(o["p1"]))/2)) > 45 for o in out): out.append(c)
            if len(out) >= 3*n: break
        out = sorted(out, key=lambda c: -c["sigma"])
        return [out[i] for i in np.unique(np.linspace(0, len(out)-1, n).round().astype(int))] if len(out) > n else out
    chosen = pick([c for c in cands if c["is_purple"]], n_vein)+pick([c for c in cands if not c["is_purple"]], n_art)
    for i, c in enumerate(chosen): c["name"] = f"{'Vn' if c['is_purple'] else 'Ar'}{i+1}"
    return chosen, R

def order_path(xs, ys):
    pix = {(x, y) for x, y in zip(xs, ys)}
    nbrs = lambda p: [(p[0]+dx, p[1]+dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy) and (p[0]+dx, p[1]+dy) in pix]
    ends = [p for p in pix if len(nbrs(p)) == 1]
    if not ends: return None
    cur = ends[0]; seen = {cur}; path = [cur]
    while True:
        nx = [q for q in nbrs(cur) if q not in seen]
        if not nx: break
        cur = min(nx, key=lambda q: abs(q[0]-cur[0])+abs(q[1]-cur[1])); seen.add(cur); path.append(cur)
    return np.array(path, float)

def classify(rgb, v, scale):
    """colour at the centreline vs. adjacent tissue. purple/blue-ish & wide -> vein; red & thin -> artery-like."""
    p0, p1 = np.array(v["p0"]), np.array(v["p1"]); t = (p1-p0)/np.hypot(*(p1-p0)); n = np.array([-t[1], t[0]])
    cen, side = [], []
    for s in np.linspace(0, np.hypot(*(p1-p0)), 15):
        c = p0+t*s
        for o, lst in ((0, cen), (1.6*v["w_px_work"]+4, side), (-1.6*v["w_px_work"]-4, side)):
            q = c+n*o; x, y = int(round(q[0])), int(round(q[1]))
            if 0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]: lst.append(rgb[y, x].astype(float))
    cen, side = np.mean(cen, 0), np.mean(side, 0)
    br = cen[2]/(cen[0]+1e-6)                      # blue/red at centre: purple veins high, red arteries low
    return dict(b_over_r=float(br), centre_rgb=cen.tolist(), side_rgb=side.tolist(), redness=float(cen[0]/(cen.sum()+1e-6)))

# ----------------------------------------------------------------------------- 5. profile fitting
def tbh_model(P, x, with_jac=False, free_sigma=True):
    b, s, A, c, w, sg = [P[:, i:i+1] for i in range(6)]
    k = 1/(np.sqrt(2)*sg); u1 = (x[None]-c+w/2)*k; u2 = (x[None]-c-w/2)*k
    T = 0.5*(special.erf(u1)-special.erf(u2)); f = b+s*x[None]+A*T
    if not with_jac: return f
    g1 = 2/np.sqrt(np.pi)*np.exp(-u1**2); g2 = 2/np.sqrt(np.pi)*np.exp(-u2**2)
    J = [np.ones_like(f), np.broadcast_to(x[None], f.shape), T, A*0.5*(-g1+g2)*k, A*0.5*(g1+g2)*k/2]
    if free_sigma: J.append(A*0.5*(-u1*g1+u2*g2)/sg)
    return f, np.stack(J, -1)

def fit_profiles(Y, x, P0, free_sigma, iters=14):
    """Batch Levenberg-Marquardt. Y (N,L); P0 (N,6) [b,slope,A,c,w,sigma]. Returns P, rms residual."""
    P = P0.copy(); N = len(Y); nf = 6 if free_sigma else 5; lam = np.full(N, 1e-2)
    lo = np.array([-np.inf, -np.inf, -np.inf, x.min()+2, 0.6, 0.5]); hi = np.array([np.inf, np.inf, np.inf, x.max()-2, 0.9*(x.max()-x.min()), 6.0])
    f = tbh_model(P, x); cost = ((Y-f)**2).sum(1)
    for _ in range(iters):
        f, J = tbh_model(P, x, True, free_sigma); r = Y-f
        JTJ = np.einsum("nlp,nlq->npq", J, J); g = np.einsum("nlp,nl->np", J, r)
        A_ = JTJ + lam[:, None, None]*np.einsum("npp->np", JTJ)[:, :, None]*np.eye(nf)[None] + 1e-9*np.eye(nf)[None]
        try: dlt = np.linalg.solve(A_, g[..., None])[..., 0]
        except np.linalg.LinAlgError: break
        Pn = P.copy(); Pn[:, :nf] += dlt; Pn = np.clip(Pn, lo, hi)
        cn = ((Y-tbh_model(Pn, x))**2).sum(1); ok = cn < cost
        P[ok] = Pn[ok]; cost[ok] = cn[ok]; lam = np.where(ok, lam*0.3, lam*5).clip(1e-6, 1e6)
    return P, np.sqrt(cost/Y.shape[1])

def edge_metrics(Y, x, c0, w0):
    """Threshold-free gradient-peak width and half-max width (per profile). Y (N,L)."""
    dx = x[1]-x[0]; sm = ndimage.gaussian_filter1d(Y, 1.0/dx, axis=1, mode="nearest"); d = np.gradient(sm, dx, axis=1)
    N, L = Y.shape; idx = np.arange(L)[None]
    ic = int(np.argmin(np.abs(x-c0))); hw = int((0.5*w0+3)/dx); win_l = (idx >= ic-int((w0+0.9*w0+3)/dx)) & (idx <= ic-0.2*w0/dx)
    win_r = (idx <= ic+int((w0+0.9*w0+3)/dx)) & (idx >= ic+0.2*w0/dx)
    sgn = -1 if np.median(Y[:, max(ic-2, 0):ic+3]) < np.median(Y[:, :6]) else 1       # dark vessel: falling edge first
    dl = np.where(win_l, sgn*d, np.inf); dr = np.where(win_r, -sgn*d, np.inf)
    il = np.argmin(np.where(win_l, d*sgn, np.inf), 1) if sgn == 1 else np.argmin(np.where(win_l, d, np.inf), 1)
    ir = np.argmax(np.where(win_r, d, -np.inf), 1) if sgn == -1 else np.argmax(np.where(win_r, -d, -np.inf), 1)
    def para(i):
        i = np.clip(i, 1, L-2); a, b, c = [d[np.arange(N), i+k] for k in (-1, 0, 1)]
        den = a-2*b+c; off = np.where(np.abs(den) > 1e-9, 0.5*(a-c)/den, 0); return x[i]+np.clip(off, -1, 1)*dx
    wg = para(ir)-para(il)
    # half-maximum
    ends = np.concatenate([Y[:, :int(0.12*L)], Y[:, -int(0.12*L):]], 1).mean(1)
    cen = slice(max(ic-int(0.4*w0/dx), 0), ic+int(0.4*w0/dx)+1)
    ex = (sm[:, cen].min(1) if sgn == -1 else sm[:, cen].max(1)); th = 0.5*(ends+ex)
    am = ic-int(0.4*w0/dx)+np.argmin(sm[:, cen], 1) if sgn == -1 else ic-int(0.4*w0/dx)+np.argmax(sm[:, cen], 1)
    below = (sm < th[:, None]) if sgn == -1 else (sm > th[:, None])
    li = np.where(~below & (idx < am[:, None]), idx, -1).max(1); ri = np.where(~below & (idx > am[:, None]), idx, L+5).min(1)
    okh = (li >= 0) & (ri < L)
    li = np.clip(li, 0, L-2); ri = np.clip(ri, 1, L-1)
    def cross(i, j):
        a = sm[np.arange(N), i]; b = sm[np.arange(N), j]; return x[i]+(th-a)/(b-a+1e-9)*(x[j]-x[i])
    wh = cross(ri-1, ri)-cross(li, li+1); wh[~okh] = np.nan
    return wg, wh

def init_fit(mY, x):
    """multistart free-sigma fit of time-mean profiles (npr,L); returns params (sigma column set to fixed median) and sigma."""
    npr = len(mY); L = len(x); best = None
    ends = [0, 1, 2, L-1, L-2, L-3]; mid = slice(L//2-2, L//2+3)
    sgn = -1 if np.median(mY[:, mid]) < np.median(mY[:, ends]) else 1
    b0 = np.median(mY[:, ends], 1); Ai = (np.min(mY, 1) if sgn < 0 else np.max(mY, 1))-b0
    cc = x[np.argmin(mY.mean(0))] if sgn < 0 else x[np.argmax(mY.mean(0))]
    for wi in (2, 3, 4.5, 6.5, 9, 13, 18, 25, 35):
        if wi > 1.2*(x.max()-x.min())/2: continue
        P0 = np.stack([b0, np.zeros(npr), Ai, np.full(npr, cc), np.full(npr, wi), np.full(npr, 1.2)], 1)
        P, rm = fit_profiles(mY.astype(np.float64), x, P0, True)
        if best is None or np.median(rm) < best[0]: best = (np.median(rm), P)
    Pm = best[1]; sg0 = float(np.clip(np.median(Pm[:, 5]), 0.7, 4.0)); Pm[:, 5] = sg0
    return Pm, sg0

def measure_vessel(G, win, v, fs, meta, H=None, save_dbg=None):
    """Track patch, sample perpendicular profiles, fit. Returns per-frame arrays (len T of window)."""
    s0, s1 = win; T = s1-s0
    p0, p1 = np.array(v["p0"], float), np.array(v["p1"], float); Ls = np.hypot(*(p1-p0)); t = (p1-p0)/Ls; n = np.array([-t[1], t[0]])
    w0 = v.get("w_px_work", 2.4*v.get("sigma", 3.0)); w0 = max(w0, 2.5)
    H = H or float(np.clip(1.5*w0+4, 10, 60)); x = np.arange(-H, H+1e-6, 0.5)
    sp = 3.0; ctr = np.arange(1.0, Ls-1.0, sp); npr = len(ctr)
    if npr < 8: raise ValueError("segment too short")
    pad = int(H+12); xs = np.array([p0[0], p1[0]]); ys = np.array([p0[1], p1[1]])
    px0 = int(max(xs.min()-pad, 0)); py0 = int(max(ys.min()-pad, 0)); px1 = int(min(xs.max()+pad, G.shape[2])); py1 = int(min(ys.max()+pad, G.shape[1]))
    ref = np.median(G[s0:s1:max(1, T//30), py0:py1, px0:px1], axis=0).astype(np.float32); tr = dog(ref, 1.0, 8.0)
    # sampling grid (patch coords)
    offs = np.array([-0.5, 0.0, 0.5])
    pts = p0[None, None]+t[None, None]*(ctr[:, None, None]+offs[None, :, None]) + n[None, None]*0   # (npr,3,2)
    gx = pts[..., 0, None]+n[0]*x[None, None]; gy = pts[..., 1, None]+n[1]*x[None, None]           # (npr,3,L)
    gx = (gx-px0).reshape(-1, len(x)).astype(np.float32); gy = (gy-py0).reshape(-1, len(x)).astype(np.float32)
    Y = np.empty((T, npr, len(x)), np.float32); sat = np.zeros((T, npr), bool); sh = np.full((T, 2), np.nan); cc = np.zeros(T); prev = (0., 0.)
    for i in range(T):
        fr = np.asarray(G[s0+i, py0:py1, px0:px1]).astype(np.float32)
        a, b, c = ecc_shift(tr, dog(fr, 1.0, 8.0), prev)
        if np.isfinite(a): prev = (a, b); sh[i] = (a, b); cc[i] = c
        else: a, b = prev
        pr = cv2.remap(fr, gx+a, gy+b, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        pr3 = pr.reshape(npr, 3, -1); Y[i] = pr3.mean(1); sat[i] = pr3.max((1, 2)) >= 252
    mY = np.nanmean(Y[np.isfinite(sh[:, 0])], 0)          # (npr,L) time-mean profile
    Pm, sg0 = init_fit(mY, x)
    c0 = float(np.median(Pm[:, 3])); w_mean = float(np.median(Pm[:, 4]))
    Pm, _ = fit_profiles(mY.astype(np.float64), x, Pm, False)
    # all frames: fixed-sigma fit (primary) and free-sigma fit (diagnostic)
    N = T*npr; Yf = Y.reshape(N, -1).astype(np.float64); Pinit = np.tile(Pm, (T, 1)); Pinit[:, 5] = sg0
    Pfix = np.empty((N, 6)); rfix = np.empty(N); Pfree = np.empty((N, 6)); rfree = np.empty(N)
    for a in range(0, N, 30000):
        sl = slice(a, a+30000)
        Pfix[sl], rfix[sl] = fit_profiles(Yf[sl], x, Pinit[sl], False, iters=8)
        Pfree[sl], rfree[sl] = fit_profiles(Yf[sl], x, Pfix[sl], True, iters=5)
    wg, wh = edge_metrics(Yf, x, c0, w_mean)
    R = lambda a: a.reshape(T, npr)
    # reject: glare, fit failure (rms residual > 3x median), width at bound, tracking failure
    rm_med = np.median(rfix); okp = ~sat & (R(rfix) < 3*rm_med+2) & (R(Pfix[:, 4]) > 0.7) & (R(Pfix[:, 4]) < 1.8*H) & np.isfinite(sh[:, :1])
    out = dict(npr=npr, x=x, w=np.where(okp, R(Pfix[:, 4]), np.nan), c=np.where(okp, R(Pfix[:, 3]), np.nan), wfree=np.where(okp, R(Pfree[:, 4]), np.nan),
               sg=np.where(okp, R(Pfree[:, 5]), np.nan), A=np.where(okp, R(Pfix[:, 2]), np.nan), b=np.where(okp, R(Pfix[:, 0]), np.nan),
               wg=np.where(okp, R(wg), np.nan), wh=np.where(okp, R(wh), np.nan), shift=sh, ecc=cc, sat_frac=float(sat.mean()), ok_frac=float(okp.mean()),
               sigma_fixed=sg0, w_mean=w_mean, mean_profile=mY, kymo=np.nanmean(Y, 1), Pm=Pm, patch=(px0, py0, px1, py1), resid_rms=float(rm_med), H=H)
    if save_dbg: np.save(save_dbg, mY)
    return out

# ----------------------------------------------------------------------------- 6. beat statistics
NB = 16
_th = (np.arange(NB)+0.5)*2*np.pi/NB
_D = np.stack([np.ones(NB), np.cos(_th), np.sin(_th), np.cos(2*_th), np.sin(2*_th)], 1)
_fine = np.linspace(0, 2*np.pi, 256, endpoint=False)
_Df = np.stack([np.ones(256), np.cos(_fine), np.sin(_fine), np.cos(2*_fine), np.sin(2*_fine)], 1)

def beat_matrix(x, phase):
    """per-beat x per-phase-bin mean. phase in [0,2pi) per sample (monotone progressing)."""
    up = np.unwrap(phase); beat = np.floor((up-up[0])/(2*np.pi)).astype(int); beat -= beat.min()
    bi = np.minimum((phase/(2*np.pi)*NB).astype(int), NB-1); nbeat = beat.max()+1
    idx = beat*NB+bi; v = np.isfinite(x)
    s = np.bincount(idx[v], x[v], nbeat*NB).reshape(nbeat, NB); c = np.bincount(idx[v], minlength=nbeat*NB).reshape(nbeat, NB)
    M = np.where(c > 0, s/np.maximum(c, 1), np.nan)
    keep = (np.isfinite(M).sum(1) >= 0.8*NB); return M[keep]

def wave_stats(M):
    wv = np.nanmean(M, 0)
    if not np.isfinite(wv).all(): wv = fill_nan(np.r_[wv, wv, wv])[NB:2*NB]
    coef = np.linalg.lstsq(_D, wv, rcond=None)[0]; curve = _Df@coef
    return wv, float(curve.max()-curve.min()), coef

def boot_pp(M, nb=1000, rng=None):
    rng = rng or np.random.default_rng(0); n = len(M); out = np.empty(nb)
    for i in range(nb):
        out[i] = wave_stats(M[rng.integers(0, n, n)])[1]
    return out

def null_pp(x, phase, fs, nsh=300, rng=None, minshift_s=4.0):
    rng = rng or np.random.default_rng(1); T = len(x); out = np.empty(nsh)
    for i in range(nsh):
        sh = rng.integers(int(minshift_s*fs), T-int(minshift_s*fs)); out[i] = wave_stats(beat_matrix(np.roll(x, sh), phase))[1]
    return out

def analyse_series(w_all, wA, wB, phase, fs, f_hr, name=""):
    """w_*: (T,) diameter series (work px, NaN ok). returns dict with beat stats."""
    mean_d = float(np.nanmean(w_all)); res = dict(mean_w_work=mean_d)
    prep = lambda w: highpass(fill_nan(w), fs, max(0.5, 0.5*f_hr)) / mean_d*100
    mask = ~np.isfinite(w_all)
    def prep_nan(w):
        y = prep(w); y[~np.isfinite(w)] = np.nan; return y
    ya, yA, yB = prep_nan(w_all), prep_nan(wA), prep_nan(wB)
    M = beat_matrix(ya, phase); wv, pp, coef = wave_stats(M)
    bs = boot_pp(M); nl = null_pp(ya, phase, fs)
    MA, MB = beat_matrix(yA, phase), beat_matrix(yB, phase)
    wa, ppA, _ = wave_stats(MA); wb, ppB, _ = wave_stats(MB)
    # bootstrap CI of the waveform itself
    rng = np.random.default_rng(2); wb_boot = np.array([np.nanmean(M[rng.integers(0, len(M), len(M))], 0) for _ in range(500)])
    # coherence A/B at f_hr
    a, b = fill_nan(yA), fill_nan(yB); ff, Cxy = signal.coherence(a, b, fs, nperseg=int(fs*8))
    i = (ff > f_hr-0.12) & (ff < f_hr+0.12); ref = (ff > 3.0) & (ff < 8.0)
    ph = (np.arctan2(coef[2], coef[1])) % (2*np.pi)             # phase of fundamental peak relative to motion max
    res.update(waveform=wv.tolist(), wave_lo=np.nanpercentile(wb_boot, 2.5, 0).tolist(), wave_hi=np.nanpercentile(wb_boot, 97.5, 0).tolist(),
               pp_pct=pp, pp_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n_beats=int(len(M)),
               null_median=float(np.median(nl)), null_p95=float(np.percentile(nl, 95)), null_p99=float(np.percentile(nl, 99)),
               p_value=float((np.sum(nl >= pp)+1)/(len(nl)+1)),
               ppA=ppA, ppB=ppB, split_wave_corr=float(np.corrcoef(wa, wb)[0, 1]) if np.isfinite(wa).all() and np.isfinite(wb).all() else np.nan,
               split_diff_rms_pct=float(np.sqrt(np.nanmean(((wa-wb)/2)**2))),
               coh_AB_hr=float(Cxy[i].max()), coh_AB_ref=float(np.median(Cxy[ref])), phase_vs_motion_deg=float(np.degrees(ph)),
               lag_ms=float(ph/(2*np.pi)/f_hr*1000), fund_amp_pct=float(2*np.hypot(coef[1], coef[2])),
               mean_pct_series=ya)
    return res, M

def resid_stats(ya, shift, phase, fs, f_hr, nboot=1000):
    """cardiac-band width series with the vessel patch's own tracked translation (tx, ty and their velocities) regressed out.
    Rigid motion of the patch is removed from the width signal, so what is left is not explained by in-plane/out-of-plane motion that is linear in
    position or velocity. Conservative: true dilation that is in phase with the tissue motion is also (partly) removed."""
    fc = max(0.5, 0.5*f_hr); sh = np.stack([highpass(fill_nan(shift[:, k]), fs, fc) for k in range(2)], 1)
    vel = np.gradient(sh, axis=0)*fs/10.0; X = np.column_stack([sh, vel, np.ones(len(sh))]); ok = np.isfinite(ya)
    beta = np.linalg.lstsq(X[ok], ya[ok], rcond=None)[0]; r = ya-X@beta; r[~ok] = np.nan
    r2 = float(1-np.nanvar(r)/np.nanvar(ya))
    M = beat_matrix(r, phase); wv, pp, _ = wave_stats(M); bs = boot_pp(M, nboot); nl = null_pp(r, phase, fs)
    return dict(pp=float(pp), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], null_p95=float(np.percentile(nl, 95)), null_median=float(np.median(nl)),
                r2=r2, waveform=wv.tolist())

def ppstat(x, phase):
    return wave_stats(beat_matrix(x, phase))[1]


# ----------------------------------------------------------------------------- ROI review image
def sample_mean_profiles(img, v, H, step=0.5, sp=2.0):
    p0, p1 = np.array(v["p0"], float), np.array(v["p1"], float); Ls = np.hypot(*(p1-p0)); t = (p1-p0)/Ls; n = np.array([-t[1], t[0]])
    x = np.arange(-H, H+1e-6, step); ctr = np.arange(1.0, Ls-1.0, sp)
    gx = (p0[0]+t[0]*ctr[:, None]+n[0]*x[None]).astype(np.float32); gy = (p0[1]+t[1]*ctr[:, None]+n[1]*x[None]).astype(np.float32)
    return x, cv2.remap(img.astype(np.float32), gx, gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def snap_segment(g, v, search=9.0):
    """hand-placed endpoints -> shift each endpoint along the local normal onto the darkest (vessel-centre) position of the smoothed green image."""
    p0, p1 = np.array(v["p0"], float), np.array(v["p1"], float); t = (p1-p0)/np.hypot(*(p1-p0)); n = np.array([-t[1], t[0]])
    gs = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.8); offs = np.arange(-search, search+0.01, 0.5); new = []
    for p in (p0, p1):
        sc_ = []
        for o in offs:
            q = p+n*o+t[None]*np.arange(-5, 5.1, 1.0)[:, None]; sc_.append(cv2.remap(gs, q[:, 0:1].astype(np.float32).T, q[:, 1:2].astype(np.float32).T, cv2.INTER_LINEAR).mean())
        new.append(p+n*offs[int(np.argmin(sc_))])
    v["p0"], v["p1"] = [float(a) for a in new[0]], [float(a) for a in new[1]]

def compute_meta(info, roi, scale):
    W, H = info["width"], info["height"]; x0, y0, x1, y1 = roi
    cx, cy = int(round(x0*W))//2*2, int(round(y0*H))//2*2; cw, ch = int(round((x1-x0)*W))//2*2, int(round((y1-y0)*H))//2*2
    ww, wh = int(cw*scale)//2*2, int(ch*scale)//2*2
    return dict(crop=(cx, cy, cw, ch), work=(ww, wh), scale=ww/cw)

def default_scale(info, roi):
    return float(min(1.0, 1000.0/((roi[2]-roi[0])*info["width"])))

def review(video, out, roi, scale, field_frac, vessels_json, name, t=None, n_vein=4, n_art=4):
    info = probe(video); scale = scale or default_scale(info, roi); meta = compute_meta(info, roi, scale); sc = meta["scale"]
    cx, cy, cw, ch = meta["crop"]; ww, wh = meta["work"]; os.makedirs(out, exist_ok=True)
    t = t if t is not None else info["duration"]/2
    rgb = ref_rgb(video, info, meta, t, os.path.join(out, f"ref_{name}.png")); g = rgb[..., 1]
    fx0, fy0, fx1, fy1 = field_frac
    field = np.zeros((wh, ww), bool)
    fxa, fya = int((fx0*info["width"]-cx)*sc), int((fy0*info["height"]-cy)*sc); fxb, fyb = int((fx1*info["width"]-cx)*sc), int((fy1*info["height"]-cy)*sc)
    field[max(fya, 0):max(fyb, 0), max(fxa, 0):max(fxb, 0)] = True
    if vessels_json:
        vs = json.load(open(vessels_json))
        for v in vs:
            v["sigma"] = 3.0; v["w_px_work"] = v.get("w_fixed", v.get("w_px_work", 7.0))
            if v.pop("snap", True): snap_segment(g, v)
    else:
        vs, _ = auto_vessels(g, rgb, field, n_vein, n_art)
    for v in vs:      # width refinement from one frame (skipped when the picker gave w_fixed, work px)
        for _ in range(0 if "w_fixed" in v else 2):
            H = float(np.clip(1.5*v["w_px_work"]+4, 10, 60)); x, Y = sample_mean_profiles(g, v, H)
            Pm, _s = init_fit(Y, x); v["w_px_work"] = float(np.clip(np.median(Pm[:, 4]), 2.5, 80))
        v["colour"] = classify(rgb, v, sc); v["is_purple"] = v["colour"]["b_over_r"] > 1.0
        v["type_guess"] = "vein" if v["is_purple"] else "artery"; v["w_native_px"] = v["w_px_work"]/sc
        if v.get("type_hint"): v["type_guess"] = v["type_hint"]; v["is_purple"] = v["type_hint"] == "vein"
        v["confidence"] = "low" if v.get("type_hint") else ("medium" if v["w_native_px"] > 18 else "low") if v["is_purple"] else ("medium" if v["colour"]["b_over_r"] < 0.85 else "low")
    # native-resolution crop of the field, enlarged, with outlines
    bx0, by0 = int(fx0*info["width"]), int(fy0*info["height"]); bw, bh = int((fx1-fx0)*info["width"])//2*2, int((fy1-fy0)*info["height"])//2*2
    png = os.path.join(out, f"field_native_{name}.png")
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", video, "-frames:v", "1", "-vf", f"crop={bw}:{bh}:{bx0}:{by0}", "-y", png], check=True)
    img = cv2.cvtColor(cv2.imread(png), cv2.COLOR_BGR2RGB); os.remove(png)
    fig = plt.figure(figsize=(18, 18*bh/bw*0.62+0.5)); ax = fig.add_axes([0.03, 0.03, 0.70, 0.96]); ex = [(bx0-cx)*sc, (bx0-cx+bw)*sc, (by0-cy+bh)*sc, (by0-cy)*sc]
    ax.imshow(img, extent=ex); ax.set_xticks(np.arange(0, ww, 25)); ax.set_yticks(np.arange(0, wh, 25)); ax.grid(color="w", lw=0.25, alpha=0.5); ax.tick_params(labelsize=6); ax.set_xlim(ex[0], ex[1]); ax.set_ylim(ex[2], ex[3])
    lines = []
    for i, v in enumerate(vs):
        p0 = np.array(v["p0"]); p1 = np.array(v["p1"]); tt = (p1-p0)/np.hypot(*(p1-p0)); nn = np.array([-tt[1], tt[0]])
        Hn = (1.5*v["w_px_work"]+4); poly = np.array([p0+nn*Hn, p1+nn*Hn, p1-nn*Hn, p0-nn*Hn, p0+nn*Hn]); colr = "#00e5ff" if v["type_guess"] == "vein" else "#ffee00"
        ax.plot(poly[:, 0], poly[:, 1], "-", color=colr, lw=0.7); ax.text(*(p0+nn*Hn*1.05+[0, -4]), str(i+1), color=colr, fontsize=10, weight="bold")
        v["name"] = f"{'Vn' if v['type_guess']=='vein' else 'Ar'}{i+1}"
        lines.append(f"{i+1:>2} {v['name']}: {v['type_guess']} ({v['confidence']}) d~{v['w_native_px']:.0f}px  B/R={v['colour']['b_over_r']:.2f}")
    fig.text(0.755, 0.97, f"{name}\nframe t={t:.0f}s native res, field crop\n(cyan = judged vein, yellow = judged artery;\nrectangle = segment +/- 1 diameter margin)\n\n"+"\n".join(lines), va="top", fontsize=9, family="monospace")
    fig.savefig(os.path.join(out, f"brain_roi_review_{name}.png"), dpi=100); plt.close(fig)
    jp = os.path.join(out, f"vessels_{name}.json")
    json.dump([dict(name=v["name"], p0=[float(a) for a in v["p0"]], p1=[float(a) for a in v["p1"]], w_px_work=v["w_px_work"], w_fixed=v["w_px_work"], snap=False, **({"type_hint": v["type_hint"]} if v.get("type_hint") else {})) for v in vs], open(jp, "w"), indent=1)
    print(f"review: {len(vs)} candidates -> brain_roi_review_{name}.png, {jp}"); print("\n".join(lines)); return vs


# ----------------------------------------------------------------------------- GIF / MP4 per vessel
def pick_gif_vessels(rows):
    """best artery, best vein (largest p-p / noise floor, detected first), plus one 'upper bound only' vessel."""
    ratio = lambda v: (v["motion_regressed"]["pp"]/max(v["motion_regressed"]["null_p95"], 1e-6)) if "motion_regressed" in v else v["pp_pct"]/max(v["null_p95"], 1e-6)
    sel = []
    for t in ("artery", "vein"):
        c = [v for v in rows if _vtype(v) == t]; d = [v for v in c if v["verdict"] == "detected"]
        if c: sel.append(max(d or c, key=ratio))
    u = [v for v in rows if v["verdict"] != "detected" and v not in sel]
    if u: sel.append(max(u, key=lambda v: v["mean_w_native_px"]))
    return sel

def make_gifs(G, win, fs, sc, row, meas, phase, gdir, clip, speed_target=0.4, PW=500, PH=480, max_bytes=11.5e6, raw_cmp=True):
    from PIL import Image
    import imageio_ffmpeg
    s0, s1 = win; m = meas["m"]; pct = np.array(meas["pct"], float); T = s1-s0
    up = np.unwrap(phase); beat = np.floor((up-up[0])/(2*np.pi)).astype(int); starts = [int(np.argmax(beat == b)) for b in range(beat.max()+1)]
    best = None
    for k in range(len(starts)-5):
        i0, i1 = starts[k], starts[k+5]; nf = np.isnan(pct[i0:i1]).mean()
        if best is None or nf < best[0] - 1e-9: best = (nf, i0, i1)
    nf, i0, i1 = best; idx = np.arange(i0, i1); n = len(idx)
    p0, p1 = np.array(row["p0"], float), np.array(row["p1"], float); Ls = np.hypot(*(p1-p0)); t = (p1-p0)/Ls; nn = np.array([-t[1], t[0]]); Cm = (p0+p1)/2
    H = m["H"]; k = PW/(2*H); u = (np.arange(PW)-PW/2+0.5)/k; v = (np.arange(PH)-PH/2+0.5)/k
    base_x = (Cm[0]+nn[0]*u[None]+t[0]*v[:, None]).astype(np.float32); base_y = (Cm[1]+nn[1]*u[None]+t[1]*v[:, None]).astype(np.float32)
    sh = np.stack([fill_nan(m["shift"][:, 0]), fill_nan(m["shift"][:, 1])], 1)
    # raw axis-aligned crop (no rotation, no stabilisation, no filtering) of the same size in work px
    ax_ = (np.arange(PW)-PW/2+0.5)/k; ay_ = (np.arange(PH)-PH/2+0.5)/k
    rawx = (Cm[0]+ax_[None]+0*ay_[:, None]).astype(np.float32); rawy = (Cm[1]+0*ax_[None]+ay_[:, None]).astype(np.float32)
    f0 = np.asarray(G[s0+i0]).astype(np.float32); ref = cv2.remap(f0, (base_x+sh[i0, 0]).astype(np.float32), (base_y+sh[i0, 1]).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    lo, hi = np.percentile(ref, 1), np.percentile(ref, 99)
    to8 = lambda a: np.clip((a-lo)/(hi-lo+1e-6)*255, 0, 255).astype(np.uint8)
    # per-frame edge positions (profile coordinates) averaged over profiles
    cc = np.nanmean(m["c"], 1); ww = np.nanmean(m["w"], 1); cc = fill_nan(cc); ww = fill_nan(ww)
    # kymograph panel
    K = m["kymo"][i0:i1]; x = m["x"]; KW = 300; kl, kh = np.percentile(K, 1), np.percentile(K, 99)
    kim = cv2.resize(np.clip((K-kl)/(kh-kl+1e-6)*255, 0, 255).astype(np.uint8), (KW, PH), interpolation=cv2.INTER_CUBIC); kbgr = cv2.cvtColor(kim, cv2.COLOR_GRAY2BGR)
    kx = lambda pos: (pos-x[0])/(x[-1]-x[0])*(KW-1); ky = lambda i: (i+0.5)/n*PH
    pl = np.array([[kx(cc[i0+i]-ww[i0+i]/2), ky(i)] for i in range(n)], np.float32); pr = np.array([[kx(cc[i0+i]+ww[i0+i]/2), ky(i)] for i in range(n)], np.float32)
    cv2.polylines(kbgr, [pl.astype(np.int32)], False, (255, 255, 0), 1, cv2.LINE_AA); cv2.polylines(kbgr, [pr.astype(np.int32)], False, (255, 255, 0), 1, cv2.LINE_AA)
    # waveform panel (matplotlib, static) + cursor mapping
    _style(); typ = _vtype(row); col = (VEIN_C if typ == "vein" else ART_C)[1]
    fig, a = plt.subplots(figsize=(4.6, 4.8), dpi=100); cyc = (up[idx]-up[i0])/(2*np.pi)
    ph = (np.arange(NB)+0.5)/NB; xp = np.r_[ph-1, ph, ph+1]; o = np.argsort(xp); f = lambda y, xx: np.interp(xx % 1, xp[o], np.tile(np.array(y), 3)[o])
    xx = np.linspace(0, 5, 321); xx_mod = xx
    a.fill_between(xx, f(row["wave_lo"], xx), f(row["wave_hi"], xx), color=col, alpha=0.22, lw=0); a.plot(xx, f(row["waveform"], xx), color=col, alpha=0.55, lw=1.2)
    a.plot(cyc, pct[idx], color="k", lw=0.7); a.axhline(0, color="0.7", lw=0.4)
    a.set_xlim(0, 5); a.set_xlabel("Cardiac cycles"); a.set_ylabel("Diameter change (% of mean)"); fig.subplots_adjust(left=0.2, right=0.96, top=0.97, bottom=0.12)
    fig.canvas.draw(); wimg = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(), cv2.COLOR_RGB2BGR); wimg = cv2.resize(wimg, (460, PH))
    x_px = lambda c: a.transData.transform((c, 0))[0]*460/fig.canvas.get_width_height()[0]; ytop, ybot = a.transAxes.transform((0, 1))[1], a.transAxes.transform((0, 0))[1]
    Hf = fig.canvas.get_width_height()[1]; y0p, y1p = int((Hf-ytop)*PH/Hf), int((Hf-ybot)*PH/Hf); plt.close(fig)
    # fps / speed
    cands = [(d, 100.0/d) for d in (3, 4, 5, 6)]; d, ofps = min(cands, key=lambda c: abs(c[1]-speed_target*fs)); speed = ofps/fs
    seg_rows = (int(PH/2-Ls/2*k), int(PH/2+Ls/2*k)); edge_col = (255, 255, 0)
    def label(img, i):
        cv2.putText(img, f"{speed:.2f}x  t = {(s0+idx[i])/fs:6.2f} s", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    frames = []; frames_cmp = []
    for i, fi in enumerate(idx):
        fr = np.asarray(G[s0+fi]).astype(np.float32)
        st = cv2.remap(fr, (base_x+sh[fi, 0]).astype(np.float32), (base_y+sh[fi, 1]).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); sb = cv2.cvtColor(to8(st), cv2.COLOR_GRAY2BGR)
        rw = cv2.cvtColor(to8(cv2.remap(fr, rawx, rawy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)), cv2.COLOR_GRAY2BGR)
        r0, r1 = seg_rows; cv2.rectangle(sb, (2, r0), (PW-3, r1), (0, 220, 255), 1, cv2.LINE_AA)
        for sgn in (-1, 1):
            xe = int(round(PW/2+(cc[fi]+sgn*ww[fi]/2)*k)); cv2.line(sb, (xe, r0), (xe, r1), edge_col, 1, cv2.LINE_AA)
        label(sb, i)
        kb = kbgr.copy(); yy = int(ky(i)); cv2.line(kb, (0, yy), (KW-1, yy), (0, 0, 255), 1)
        wb = wimg.copy(); xc = int(x_px(cyc[i])); cv2.line(wb, (xc, y0p), (xc, y1p), (0, 0, 255), 1)
        frames.append(np.hstack([sb, kb, wb]))
        rw2 = rw.copy(); label(rw2, i); frames_cmp.append(np.hstack([rw2, sb]))
    def save(fr_list, stem):
        sc_ = 1.0
        for _ in range(4):
            W0, H0 = fr_list[0].shape[1], fr_list[0].shape[0]; W1, H1 = int(W0*sc_)//2*2, int(H0*sc_)//2*2
            ims = [Image.fromarray(cv2.cvtColor(cv2.resize(f_, (W1, H1), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)) for f_ in fr_list]
            pal = ims[len(ims)//2].quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
            q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]; gp = os.path.join(gdir, stem+".gif")
            q[0].save(gp, save_all=True, append_images=q[1:], duration=d*10, loop=0, optimize=False, disposal=1)
            if os.path.getsize(gp) < max_bytes: break
            sc_ *= 0.8
        w = imageio_ffmpeg.write_frames(os.path.join(gdir, stem+".mp4"), (W0//2*2, H0//2*2), fps=ofps, codec="libx264", pix_fmt_in="bgr24", quality=6, macro_block_size=2); w.send(None)
        for f_ in fr_list: w.send(np.ascontiguousarray(f_[:H0//2*2, :W0//2*2]))
        w.close()
    save(frames, f"brain_video_waveform_{clip}_{row['name']}")
    if typ == "artery" and raw_cmp: save(frames_cmp, f"brain_video_waveform_{clip}_{row['name']}_raw_vs_stabilised")
    print(f"  gif {row['name']}: cycles at t={(s0+i0)/fs:.1f}-{(s0+i1)/fs:.1f}s nan {nf:.2f} speed {speed:.2f}x", flush=True)


# ----------------------------------------------------------------------------- driver
def run_clip(video, out, roi, scale, vessels_json, win_s, max_sec, keep_work, name=None, field=None, gifs_only=False):
    t_start = time.time(); name = name or re.sub(r"[^A-Za-z0-9]+", "_", os.path.splitext(os.path.basename(video))[0]).strip("_")
    cdir = os.path.join(out, "clips", name); os.makedirs(cdir, exist_ok=True); workdir = os.path.join(out, "work")
    info = probe(video); fs = info["fps"]; print(name, info, flush=True)
    if scale is None:
        scale = default_scale(info, roi)
    G, meta = decode_work(video, info, roi, scale, workdir, max_sec); sc = meta["scale"]; T = len(G)
    print(f"  work {G.shape} scale {sc:.3f}  decode done {time.time()-t_start:.0f}s", flush=True)
    ch = characterise(G, fs); good, dev, shs = frame_quality(ch, fs)
    win, wscore = pick_window(good, ch, fs, win_s); s0, s1 = win
    pul = pulse_analysis(G, win, ch, fs)
    f_hr = pul["f_hr"]; print(f"  window {s0/fs:.1f}-{s1/fs:.1f}s  HR {pul['bpm']:.1f} bpm snr {pul['snr']:.1f} axis {pul['axis']}  resp {pul['f_resp']:.2f} Hz", flush=True)
    # reference frames
    gmean = np.median(G[s0:s1:max(1, (s1-s0)//30)], axis=0).astype(np.uint8)
    rgb = ref_rgb(video, info, meta, (s0+(s1-s0)//2)/fs, os.path.join(cdir, "ref_frame.png"))
    # native-resolution crop of the central field for the ROI panel
    fx0, fy0, fx1, fy1 = field or roi; bx0, by0 = int(fx0*info["width"]), int(fy0*info["height"]); bw, bh = int((fx1-fx0)*info["width"])//2*2, int((fy1-fy0)*info["height"])//2*2
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-ss", f"{(s0+(s1-s0)//2)/fs:.2f}", "-i", video, "-frames:v", "1", "-vf", f"crop={bw}:{bh}:{bx0}:{by0}", "-y", os.path.join(cdir, "field_native.png")], check=True)
    # vessels
    if vessels_json:
        vs = json.load(open(vessels_json)); R = None
        for v in vs: v.setdefault("sigma", 3.0)
    else:
        vs, R = auto_vessels(gmean, rgb)
    good_win = good[s0:s1]; phase = pul["phase"]; fsx = fs
    rows = []; series = {}; meas = {}
    if gifs_only:
        R0 = json.load(open(os.path.join(cdir, "results.json"))); keep_names = {r["name"] for r in pick_gif_vessels(R0["vessels"])}
        vs = [v for v in vs if v["name"] in keep_names]
    for v in vs:
        try:
            m = measure_vessel(G, win, v, fs, meta)
        except Exception as e:
            print("  vessel", v.get("name"), "failed:", e); continue
        w = m["w"]; ev = np.arange(m["npr"]); A, B = w[:, ev % 2 == 0], w[:, ev % 2 == 1]
        gw = np.where(good_win[:, None], w, np.nan)
        fr_ok = np.isfinite(gw).sum(1) >= max(3, 0.3*m["npr"])
        wall = np.where(fr_ok, np.nanmean(gw, 1), np.nan); wA = np.where(fr_ok, np.nanmean(np.where(good_win[:, None], A, np.nan), 1), np.nan)
        wB = np.where(fr_ok, np.nanmean(np.where(good_win[:, None], B, np.nan), 1), np.nan)
        if np.isfinite(wall).sum() < 0.3*len(wall) or m["ok_frac"] < 0.2:
            print("  ", v.get("name"), "skipped: fit failed on most frames (ok_frac %.2f)" % m["ok_frac"], flush=True); continue
        res, M = analyse_series(wall, wA, wB, phase, fs, f_hr)
        mean_w = res["mean_w_work"]; res["mean_w_native_px"] = mean_w/sc; res["pp_native_px"] = res["pp_pct"]/100*mean_w/sc
        res["pp_ci_native_px"] = [c/100*mean_w/sc for c in res["pp_ci"]]
        rs = resid_stats(res["mean_pct_series"], m["shift"], phase, fs, f_hr)
        # cross-checks (same statistic)
        chk = {}
        for k, key in (("free_sigma_fit", "wfree"), ("gradient_peak", "wg"), ("half_max", "wh")):
            ser = np.where(fr_ok, np.nanmean(np.where(good_win[:, None], m[key], np.nan), 1), np.nan)
            md = np.nanmean(ser); y = highpass(fill_nan(ser), fs, max(0.5, 0.5*f_hr))/md*100; y[~np.isfinite(ser)] = np.nan
            chk[k] = dict(mean_native_px=float(md/sc), pp_pct=float(ppstat(y, phase)))
        # nuisance waveforms: blur sigma (defocus), contrast depth |A|, baseline b, translation
        nuis = {}
        wav_w = np.array(res["waveform"])
        for k, key in (("blur_sigma", "sg"), ("depth", "A"), ("baseline", "b")):
            ser = np.where(fr_ok, np.nanmean(np.where(good_win[:, None], np.abs(m[key]) if key == "A" else m[key], np.nan), 1), np.nan)
            md = np.nanmean(ser); y = highpass(fill_nan(ser), fs, max(0.5, 0.5*f_hr))/md*100; y[~np.isfinite(ser)] = np.nan
            Mx = beat_matrix(y, phase); wvx, ppx, _ = wave_stats(Mx)
            nuis[k] = dict(pp_pct=float(ppx), corr_with_width_waveform=float(np.corrcoef(wvx, wav_w)[0, 1]) if np.isfinite(wvx).all() else np.nan)
        shx = np.stack([fill_nan(m["shift"][:, 0]), fill_nan(m["shift"][:, 1])], 1)
        hsh = np.stack([highpass(shx[:, k], fs, max(0.5, 0.5*f_hr)) for k in range(2)], 1)
        tm = hsh@np.linalg.svd(hsh-hsh.mean(0), full_matrices=False)[2][0]
        Mt = beat_matrix(tm, phase); wvt, ppt, _ = wave_stats(Mt)
        nuis["translation"] = dict(pp_px_native=float(ppt/sc), corr_with_width_waveform=float(np.corrcoef(wvt, wav_w)[0, 1]))
        # classification
        v["w_px_work"] = mean_w; cl = classify(rgb, v, sc)
        purple = cl["b_over_r"] > 1.0
        if v.get("type_hint"): purple = v["type_hint"] == "vein"
        typ = "vein" if purple else "artery"
        conf = "low" if v.get("type_hint") else ("medium" if mean_w/sc > 18 else "low") if purple else ("medium" if cl["b_over_r"] < 0.85 else "low")
        det_raw = (res["pp_pct"] > res["null_p95"]) and (res["pp_ci"][0] > res["null_median"]) and (res["split_wave_corr"] > 0.5 if np.isfinite(res["split_wave_corr"]) else False)
        det_res = (rs["pp"] > rs["null_p95"]) and (rs["ci"][0] > rs["null_median"])
        verdict = "detected" if (det_res and det_raw) else ("upper bound only (motion-confounded)" if det_raw else "upper bound only")
        upper = max(res["pp_ci"][1], res["null_p95"])
        row = dict(name=v["name"], p0=v["p0"], p1=v["p1"], type_guess=typ, type_confidence=conf, colour=cl, length_native_px=float(np.hypot(*(np.array(v["p1"])-np.array(v["p0"])))/sc),
                   n_profiles=m["npr"], sigma_blur_work=m["sigma_fixed"], ok_fraction=m["ok_frac"], glare_fraction=m["sat_frac"], resid_rms=m["resid_rms"],
                   cross_checks=chk, nuisance=nuis, verdict=verdict, upper_bound_pct=float(upper), motion_regressed=rs, **{k: res[k] for k in res if k != "mean_pct_series"})
        meas[v["name"]] = dict(m=m, pct=res["mean_pct_series"])
        rows.append(row); series[v["name"]] = dict(t=(np.arange(s1-s0)/fs).tolist(), w_native=(wall/sc).tolist(), pct=res["mean_pct_series"].tolist(),
                                                  wA=(wA/sc).tolist(), wB=(wB/sc).tolist())
        print(f"  {v['name']} {typ:12s} d={mean_w/sc:6.1f}px  pp={res['pp_pct']:.2f}% CI[{res['pp_ci'][0]:.2f},{res['pp_ci'][1]:.2f}] null95={res['null_p95']:.2f}  r_AB={res['split_wave_corr']:.2f}  {row['verdict']}", flush=True)
    gdir = cdir
    for r in pick_gif_vessels(rows):
        try: make_gifs(G, win, fs, sc, r, meas[r["name"]], phase, gdir, name)
        except Exception as e: print("  gif failed", r["name"], repr(e))
    if gifs_only: return None
    # characterisation summary
    shh = shs - ndimage.uniform_filter1d(shs, int(fs*2), axis=0)
    charac = dict(shift_hp_rms_work_px=float(np.sqrt(np.nanmean(shh**2))), shift_hp_rms_native_px=float(np.sqrt(np.nanmean(shh**2))/sc),
                  drift_ptp_native_px=float(np.hypot(*(np.ptp(shs, 0)))/sc), sharp_cv=float(np.std(ch["sharp"])/np.mean(ch["sharp"])),
                  sat_frac_mean=float(ch["sat"].mean()), sat_frac_max=float(ch["sat"].max()), bright_cv=float(np.std(ch["bright"])/np.mean(ch["bright"])),
                  good_frame_fraction=float(good.mean()),
                  bad_runs_s=[[float(a/fs), float(b/fs)] for a, b in runs(~good, fs, 1.0)][:20])
    # usable ranges
    usable = [[float(a/fs), float(b/fs)] for a, b in runs(good, fs, 5.0)]
    usab = score_clip(charac, rows, pul, (s1-s0)/fs)
    res_all = dict(clip=name, video=os.path.basename(video), info=info, roi_fraction=list(roi), field_origin_native=[bx0, by0, bw, bh], work_scale=sc, crop=meta["crop"], window_s=[s0/fs, s1/fs],
                   usable_ranges_s=usable[:20], characterisation=charac, pulse=dict(bpm=pul["bpm"], f_hr=f_hr, f_resp=pul["f_resp"], resp_per_min=pul["f_resp"]*60, snr=pul["snr"], axis=pul["axis"], snr_all=pul["snr_all"]),
                   vessels=rows, usability=usab, runtime_s=time.time()-t_start)
    json.dump(res_all, open(os.path.join(cdir, "results.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    json.dump([dict(name=r["name"], p0=r["p0"], p1=r["p1"]) for r in rows], open(os.path.join(cdir, "vessels.json"), "w"))
    plot_clip(cdir, rgb, rows, series, pul, ch, res_all, fs, win, R); json.dump(dict(h=pul["P_motion"].tolist(), f=pul["f_axis"].tolist()), open(os.path.join(cdir, "motion_psd.json"), "w"))
    write_notes(cdir, res_all)
    try: figure_clip(cdir); figure_supp(cdir)
    except Exception as e: print("figure_clip failed:", repr(e))
    if not keep_work:
        try: os.remove(meta["path"])
        except OSError: pass
    return res_all

def runs(mask, fs, min_s):
    out = []; i = 0; n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]: j += 1
            if (j-i)/fs >= min_s: out.append((i, j))
            i = j
        else: i += 1
    return out

def score_clip(ch, rows, pul, win_len):
    """transparent 0-1 sub-scores. stability: hp jitter in native px (<2 good); focus: sharpness CV; glare; vessels; pulse SNR"""
    stab = float(np.clip(1-ch["shift_hp_rms_native_px"]/6, 0, 1)); focus = float(np.clip(1-ch["sharp_cv"]/0.3, 0, 1))
    glare = float(np.clip(1-ch["sat_frac_mean"]/0.02, 0, 1)); pulse = float(np.clip(np.log10(max(pul["snr"], 1))/1.5, 0, 1))
    nv = len(rows); det = sum(r["verdict"] == "detected" for r in rows)
    vis = float(np.clip(nv/6, 0, 1)); dur = float(np.clip(win_len/60, 0, 1))
    tot = float(np.mean([stab, focus, glare, pulse, vis, dur]))
    return dict(stability=stab, focus=focus, glare=glare, pulse_snr=pulse, vessel_count=vis, duration=dur, n_vessels=nv, n_detected=det, total=tot)

# ----------------------------------------------------------------------------- plots / notes
COL = plt.rcParams["axes.prop_cycle"].by_key()["color"]
def plot_clip(cdir, rgb, rows, series, pul, ch, R, fs, win, ridge):
    fig = plt.figure(figsize=(18, 11)); gs = fig.add_gridspec(3, 4, height_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[0:2, 0:2]); ax.imshow(rgb)
    for i, r in enumerate(rows):
        ax.plot([r["p0"][0], r["p1"][0]], [r["p0"][1], r["p1"][1]], "-", color="yellow", lw=3.0)
        ax.plot([r["p0"][0], r["p1"][0]], [r["p0"][1], r["p1"][1]], "-", color=COL[i % 10], lw=1.6)
        ax.text(r["p0"][0], r["p0"][1]-6, f"{r['name']} {r['type_guess'][:6]}", color="w", fontsize=9, weight="bold", bbox=dict(fc=COL[i % 10], ec="none", alpha=0.85, pad=1))
    ax.set_title(f"{R['clip']}: window {win[0]/fs:.0f}-{win[1]/fs:.0f}s, HR {pul['bpm']:.0f}/min (resp {pul['f_resp']*60:.0f}/min)"); ax.axis("off")
    ax = fig.add_subplot(gs[0, 2]); ax.semilogy(pul["f_axis"], pul["P_motion"]); ax.axvline(pul["f_hr"], color="r", ls=":"); ax.axvline(pul["f_resp"], color="g", ls=":")
    ax.set_xlim(0, 5); ax.set_xlabel("Hz"); ax.set_title(f"tissue-motion spectrum ({pul['axis']}), HR SNR {pul['snr']:.0f}")
    ax = fig.add_subplot(gs[0, 3]); t = np.arange(len(ch["sharp"]))/fs; ax.plot(t, ch["shift"][:, 0], lw=.5, label="x"); ax.plot(t, ch["shift"][:, 1], lw=.5, label="y")
    ax.axvspan(win[0]/fs, win[1]/fs, color="g", alpha=.12); ax.set_title("global ROI shift (work px); green = analysed window"); ax.legend(fontsize=7); ax.set_xlabel("s")
    gb2 = gs[1, 2].subgridspec(max(len(rows), 1), 1, hspace=0.1); t0 = 4
    for i, r in enumerate(rows):
        a_ = fig.add_subplot(gb2[i, 0]); sr = series[r["name"]]; tt = np.array(sr["t"]); m_ = (tt > t0) & (tt < t0+8); a_.plot(tt[m_], np.array(sr["pct"])[m_], color=COL[i % 10], lw=.7)
        a_.set_ylabel(r["name"]+" %", fontsize=6); a_.tick_params(labelsize=5)
    ax = fig.add_subplot(gs[1, 3]); xs = np.arange(len(rows)); pp = [r["pp_pct"] for r in rows]; lo = [r["pp_pct"]-r["pp_ci"][0] for r in rows]; hi = [r["pp_ci"][1]-r["pp_pct"] for r in rows]
    ax.bar(xs, pp, yerr=[lo, hi], color=[COL[i % 10] for i in xs], capsize=3); ax.plot(xs, [r["null_p95"] for r in rows], "k_", ms=22, mew=2, label="noise floor (null p95)")
    ax.set_xticks(xs); ax.set_xticklabels([r["name"]+("*" if r["verdict"] == "detected" else "") for r in rows], fontsize=8); ax.set_ylabel("p-p dilation, % of diameter"); ax.legend(fontsize=7); ax.set_title("* = detected")
    n = len(rows); gb = gs[2, :].subgridspec(1, max(n, 1))
    for i, r in enumerate(rows):
        a = fig.add_subplot(gb[0, i]); ph = (np.arange(NB)+0.5)/NB; wv = np.array(r["waveform"]); a.plot(ph, wv, color=COL[i % 10], lw=1.5)
        a.fill_between(ph, r["wave_lo"], r["wave_hi"], color=COL[i % 10], alpha=.25); a.axhline(0, color="k", lw=.4); a.set_title(f"{r['name']}: {r['mean_w_native_px']:.0f}px\n{r['pp_pct']:.2f}% [{r['pp_ci'][0]:.2f},{r['pp_ci'][1]:.2f}]", fontsize=8)
        a.set_xlabel("cardiac phase", fontsize=7); a.tick_params(labelsize=6)
        if i == 0: a.set_ylabel("beat-avg, % of mean", fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(cdir, "diagnostics.png"), dpi=100); plt.close(fig)

def write_notes(cdir, R):
    p = R["pulse"]; main, _ = select_main(R) if R["vessels"] else ([], {}); ca = R["characterisation"]; u = R["usability"]
    L = [f"# {R['clip']}\n", f"Video {R['video']}: {R['info']['width']}x{R['info']['height']} @ {R['info']['fps']} fps, {R['info']['duration']:.1f} s, {R['info']['codec']}. ROI (fraction) {R['roi_fraction']}, work scale {R['work_scale']:.3f}; all pixel values below are native resolution.\n",
         f"Analysed window {R['window_s'][0]:.1f}-{R['window_s'][1]:.1f} s; usable ranges (s, >=5 s): {R['usable_ranges_s'][:8]}. Frames judged good: {ca['good_frame_fraction']:.2f}; high-pass global shift rms {ca['shift_hp_rms_native_px']:.1f} native px; mean saturated-pixel fraction {ca['sat_frac_mean']:.4f}.\n",
         f"Pulse {p['bpm']:.1f}/min ({p['f_hr']:.3f} Hz, spectral SNR {p['snr']:.1f}, axis {p['axis']}); respiration spectral peak {p['f_resp']:.2f} Hz ({p['resp_per_min']:.0f}/min). Usability scores: " + ", ".join(f"{k} {v:.2f}" for k, v in u.items() if k not in ("n_vessels", "n_detected")) + ".\n",
         "**Selection rule for the main figure.** " + SELECTION_RULE + "\n"]
    for t in ("artery", "vein"):
        k = sum(1 for i in main if _vtype(R["vessels"][i]) == t)
        if k < 3: L.append(f"Note: only {k} {t}(s) measured/good in this clip, so fewer than 3 are shown.\n")
    L += ["| main fig | vessel | type (confidence) | d native px | p-p % [95% CI] | null p95 % | motion-regressed p-p % [CI] (null p95) | r(A,B) | coh A/B | corr w/translation | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(R["vessels"]):
        mr = r.get("motion_regressed"); mrs = f"{mr['pp']:.2f} [{mr['ci'][0]:.2f}, {mr['ci'][1]:.2f}] ({mr['null_p95']:.2f})" if mr else "n/a"
        L.append(f"| {'yes' if i in main else 'no'} | {r['name']} | {r['type_guess']} ({r['type_confidence']}) | {r['mean_w_native_px']:.1f} | {r['pp_pct']:.2f} [{r['pp_ci'][0]:.2f}, {r['pp_ci'][1]:.2f}] | {r['null_p95']:.2f} | {mrs} | {r['split_wave_corr']:.2f} | {r['coh_AB_hr']:.2f} | {r['nuisance']['translation']['corr_with_width_waveform']:.2f} | {r['verdict']} |")
    L.append("\nLeast certain: vessels with confidence 'low' (artery/vein call from colour only; arterioles and venules are not separable by colour alone) and any vessel flagged motion-confounded.")
    open(os.path.join(cdir, "notes.md"), "w").write("\n".join(L)+"\n")


# ----------------------------------------------------------------------------- publication figures (read results.json only)
VEIN_C = ["#08306b", "#2171b5", "#4292c6", "#9ecae1", "#6a51a3", "#9e9ac8"]
ART_C = ["#7f2704", "#d94801", "#f16913", "#fdae6b", "#a63603", "#fdd0a2"]
SHOW_NOISE_FLOOR = os.environ.get("SHOW_NOISE_FLOOR", "0") == "1"   # off by default (user request)
SHOW_MOTION_OVERLAY = os.environ.get("SHOW_MOTION_OVERLAY", "0") == "1"   # off by default: tissue motion and dilation are both cardiac, so regression cannot separate them

def vessel_colours(vs):
    ci = {"vein": 0, "artery": 0}; out = []
    for v in vs:
        t = v["type_guess"].split()[0]; t = "vein" if t.startswith("vein") else "artery"
        pal = VEIN_C if t == "vein" else ART_C; out.append(pal[ci[t] % len(pal)]); ci[t] += 1
    return out

def _style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})

def _vtype(v): return "vein" if v["type_guess"].startswith("vein") else "artery"


def wave_stack(fig, cell, vs, cols, ids, ncyc=5, names=False):
    """separate stacked subplots (one per vessel, own y-axis in % change, shared cycle axis)."""
    n = max(len(ids), 1); gb = cell.subgridspec(n, 1, hspace=0.35); ph = (np.arange(NB)+0.5)/NB; xp = np.r_[ph-1, ph, ph+1]; o = np.argsort(xp)
    x5 = np.arange(0, ncyc, 1/64); f = lambda y: np.interp(x5 % 1, xp[o], np.tile(np.array(y), 3)[o]); axs = []
    for r, i in enumerate(ids):
        v, c = vs[i], cols[i]; a = fig.add_subplot(gb[r, 0], sharex=axs[0] if axs else None); axs.append(a)
        a.fill_between(x5, f(v["wave_lo"]), f(v["wave_hi"]), color=c, alpha=0.3, lw=0); a.plot(x5, f(v["waveform"]), color=c, lw=1.0)
        if SHOW_MOTION_OVERLAY and "motion_regressed" in v: a.plot(x5, f(v["motion_regressed"]["waveform"]), color="k", lw=0.7, ls="--")
        a.axhline(0, color="0.7", lw=0.4)
        m_ = max(np.nanmax(np.abs(np.r_[v["wave_lo"], v["wave_hi"]])), 0.02)*1.2; a.set_ylim(-m_, m_); a.set_xlim(0, ncyc)
        a.yaxis.set_major_locator(plt.MaxNLocator(3)); a.tick_params(labelsize=5.5, length=2); a.set_ylabel(f"{v['name'] if names else i+1}  (%)", fontsize=6, color=c, labelpad=1)
        a.spines["bottom"].set_visible(r == len(ids)-1)
        if r < len(ids)-1: a.tick_params(labelbottom=False, bottom=False)
    if axs: axs[-1].set_xlabel("Cardiac cycles")
    return axs

def figure_supp(cdir):
    """waveforms of measured vessels not shown in the main figure (same format, labelled by vessel name)."""
    R = normalise_types(json.load(open(os.path.join(cdir, "results.json")))); main, _ = select_main(R); rest_v = [v for i, v in enumerate(R["vessels"]) if i not in main]
    vs = rest_v; cols = vessel_colours(vs); rest = sorted(range(len(vs)), key=lambda i: (_vtype(vs[i]) != "artery", vs[i]["name"]))
    if not rest: return
    _style(); fig = plt.figure(figsize=(3.6, 0.9*len(rest)+0.6)); gs = fig.add_gridspec(1, 1, left=0.17, right=0.97, top=0.97, bottom=0.12)
    wave_stack(fig, gs[0], vs, cols, rest, names=True); fig.text(0.01, 0.01, R["clip"]+" (supplementary)", fontsize=5.5, color="0.35")
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})): fig.savefig(os.path.join(cdir, f"figure_{R['clip']}_supp.{ext}"), **kw)
    plt.close(fig)


SELECTION_RULE = ("Main figure shows up to 3 arteries and 3 veins per clip, chosen WITHOUT using the dilation result. Quality score per vessel = "
                  "1.0*(artery/vein call confidence 'medium') + ok_fraction - 4*glare_fraction - 0.5*resid_rms/median(resid_rms of the clip) "
                  "- 0.5*(distance of the segment midpoint from the field centre / half field diagonal); the 3 highest-scoring vessels of each type are shown "
                  "(fewer if fewer were measured). All other vessels are in the supplementary figure; every vessel stays in results.json and notes.md.")

def select_main(R):
    vs = R["vessels"]; fo = R["field_origin_native"]; sc = R["work_scale"]; cx, cy = R["crop"][:2]
    ctr = np.array([fo[0]+fo[2]/2, fo[1]+fo[3]/2]); half = np.hypot(fo[2], fo[3])/2; med = np.median([v["resid_rms"] for v in vs]) if vs else 1.0
    def score(v):
        mid = (np.array(v["p0"])+np.array(v["p1"]))/2/sc+[cx, cy]
        return (1.0*(v["type_confidence"] == "medium") + v["ok_fraction"] - 4*v["glare_fraction"] - 0.5*v["resid_rms"]/max(med, 1e-6) - 0.5*np.hypot(*(mid-ctr))/half)
    main = []
    for t in ("artery", "vein"):      # only vessels whose raw change passes the detection test are ever plotted in the main figure
        main += sorted([i for i, v in enumerate(vs) if _vtype(v) == t and raw_verdict(v) == "detected"], key=lambda i: -score(vs[i]))[:3]
    return main, {i: float(score(vs[i])) for i in range(len(vs))}

def raw_verdict(v):
    """detected = the RAW width change is above the noise floor (95th pct of time-shifted nulls), its CI lower end is above the null median,
    and two independent halves of the vessel segment agree (r > 0.5). The motion-regression criterion is deliberately NOT used: tissue motion
    and dilation are both cardiac-locked, so regressing one on the other also removes real dilation."""
    ok = np.isfinite(v["split_wave_corr"])
    det = (v["pp_pct"] > v["null_p95"]) and (v["pp_ci"][0] > v["null_median"]) and (v["split_wave_corr"] > 0.5 if ok else False)
    return "detected" if det else "upper bound only"

def normalise_types(R):
    """artery/vein call = the call made on the ROI review image (name prefix Vn/Ar, colour rule or manual hint); confidence 'medium' only if the
    colour at the centreline agrees (vein: B/R>1.0 and d>18 px; artery: B/R<0.85), otherwise 'low'."""
    for v in R["vessels"]:
        v["verdict_with_motion_regression"] = v["verdict"]; v["verdict"] = raw_verdict(v)
        vein = v["name"].startswith("Vn"); bor = v["colour"]["b_over_r"]
        v["type_guess"] = "vein" if vein else "artery"
        v["type_confidence"] = "medium" if ((vein and bor > 1.0 and v["mean_w_native_px"] > 18) or ((not vein) and bor < 0.85)) else "low"
    return R

def figure_clip(cdir):
    _style(); R = normalise_types(json.load(open(os.path.join(cdir, "results.json")))); main, scores = select_main(R)
    for i, v in enumerate(R["vessels"]): v["shown_in_main_figure"] = i in main; v["quality_score"] = scores[i]
    R["selection_rule"] = SELECTION_RULE; json.dump(R, open(os.path.join(cdir, "results.json"), "w"), indent=1)
    write_notes(cdir, R)
    if not main:
        for ext in ("png", "pdf"):
            p_ = os.path.join(cdir, f"figure_{R['clip']}.{ext}")
            if os.path.exists(p_): os.remove(p_)
        print(f"{R['clip']}: no vessel passes the detection test -> no main figure"); return
    vs = [R["vessels"][i] for i in main]; cols = vessel_colours(vs); sc = R["work_scale"]
    cx, cy, cw, ch = R["crop"]; bx0, by0, bw, bh = R["field_origin_native"]
    img = cv2.cvtColor(cv2.imread(os.path.join(cdir, "field_native.png")), cv2.COLOR_BGR2RGB)
    n = max(len(vs), 1); fig = plt.figure(figsize=(7.2, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 0.8], wspace=0.28, left=0.02, right=0.99, top=0.95, bottom=0.12)
    ax = fig.add_subplot(gs[0]); ax.imshow(img, extent=[bx0, bx0+bw, by0+bh, by0]); ax.set_xlim(bx0, bx0+bw); ax.set_ylim(by0+bh, by0); ax.axis("off")
    for i, (v, c) in enumerate(zip(vs, cols)):
        p0 = np.array(v["p0"])/sc+[cx, cy]; p1 = np.array(v["p1"])/sc+[cx, cy]; t = (p1-p0)/np.hypot(*(p1-p0)); nn = np.array([-t[1], t[0]])
        Hn = 1.5*v["mean_w_native_px"]+4/sc; poly = np.array([p0+nn*Hn, p1+nn*Hn, p1-nn*Hn, p0-nn*Hn, p0+nn*Hn])
        ax.plot(poly[:, 0], poly[:, 1], "-", color=c, lw=0.7); ax.text(*(p0+nn*(Hn+8)), str(i+1), color=c, fontsize=7, weight="bold", ha="center", va="center", bbox=dict(fc="w", ec="none", pad=0.6, alpha=0.7))
    fig.text(0.02, 0.965, "a", fontsize=10, weight="bold", va="center")
    shown = list(range(len(vs)))     # main list is already artery-first
    wave_stack(fig, gs[1], vs, cols, shown)
    fig.text(0.40, 0.965, "b", fontsize=10, weight="bold", va="center")
    a = fig.add_subplot(gs[2]); groups = {"artery": 1, "vein": 2}; cnt = {"artery": 0, "vein": 0}
    nt = {k: sum(_vtype(v) == k for v in vs) for k in groups}
    for i, (v, c) in enumerate(zip(vs, cols)):
        t = _vtype(v); k = cnt[t]; cnt[t] += 1; x = groups[t]+(k-(nt[t]-1)/2)*0.16
        det = v["verdict"] == "detected"
        a.errorbar(x, v["pp_pct"], yerr=[[v["pp_pct"]-v["pp_ci"][0]], [v["pp_ci"][1]-v["pp_pct"]]], fmt="o", ms=4.5, color=c, mfc=c if det else "w", mew=0.9, elinewidth=0.9, capsize=1.5)
        if SHOW_NOISE_FLOOR: a.plot([x-0.07, x+0.07], [v["null_p95"]]*2, "-", color="k", lw=1.2)
        if SHOW_MOTION_OVERLAY and "motion_regressed" in v: a.plot(x+0.0, v["motion_regressed"]["pp"], "D", ms=2.6, color="k", mfc="k", zorder=5)
        a.text(x, v["pp_ci"][1], str(i+1), fontsize=5.5, ha="center", va="bottom", color=c)
    a.set_xticks([1, 2]); a.set_xticklabels(["Artery", "Vein"]); a.set_xlim(0.4, 2.6); a.set_ylim(0, a.get_ylim()[1]*1.45); a.set_ylabel("Peak-to-peak dilation (% of diameter)")
    (a.plot([], [], "-", color="k", lw=1.2, label="Noise floor (null 95th pct)") if SHOW_NOISE_FLOOR else None); (a.plot([], [], "D", color="k", ms=2.6, ls="", label="Motion-regressed") if SHOW_MOTION_OVERLAY else None); a.plot([], [], "o", mfc="0.3", mec="0.3", ms=4, ls="", label="Detected"); a.plot([], [], "o", mfc="w", mec="0.3", ms=4, ls="", label="Upper bound only")
    a.legend(fontsize=5.5, frameon=False, loc="upper right", handletextpad=0.3, borderaxespad=0); fig.text(0.735, 0.965, "c", fontsize=10, weight="bold", va="center")
    fig.text(0.02, 0.01, R["clip"], fontsize=5.5, color="0.35")
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})): fig.savefig(os.path.join(cdir, f"figure_{R['clip']}.{ext}"), **kw)
    plt.close(fig)

def figure_combined(out, R, order):
    _style(); fig = plt.figure(figsize=(7.2, 3.6)); gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.28, left=0.07, right=0.99, top=0.93, bottom=0.30)
    a = fig.add_subplot(gs[0]); xt, xl = [], []; k = 0; patients = []
    for r in sorted(R, key=lambda r: r["clip"]):
        vs = [v for v in r["vessels"] if v.get("shown_in_main_figure", True)]; cols = vessel_colours(vs)
        for j, (v, c) in enumerate(zip(vs, cols)):
            x = k+(j-(len(vs)-1)/2)*0.1; det = v["verdict"] == "detected"
            a.errorbar(x, v["pp_pct"], yerr=[[v["pp_pct"]-v["pp_ci"][0]], [v["pp_ci"][1]-v["pp_pct"]]], fmt="o" if _vtype(v) == "vein" else "s", ms=3.6, color=c, mfc=c if det else "w", mew=0.8, elinewidth=0.7, capsize=0)
            if SHOW_NOISE_FLOOR: a.plot([x-0.045, x+0.045], [v["null_p95"]]*2, "-", color="k", lw=1.0)
            if SHOW_MOTION_OVERLAY and "motion_regressed" in v: a.plot(x, v["motion_regressed"]["pp"], "D", ms=2.0, color="k")
        xt.append(k); xl.append(re.sub(r"Human_Brain_Pulsatality_Aug\d+_", "", r["clip"]).replace("_brain_no_audio", "")); k += 1
    a.set_xticks(xt); a.set_xticklabels(xl, rotation=35, ha="right"); a.set_ylabel("Peak-to-peak dilation (% of diameter)"); a.set_ylim(bottom=0)
    a.plot([], [], "o", color=VEIN_C[1], ls="", ms=3.6, label="Vein"); a.plot([], [], "s", color=ART_C[1], ls="", ms=3.6, label="Artery"); (a.plot([], [], "-", color="k", lw=1, label="Noise floor") if SHOW_NOISE_FLOOR else None); a.plot([], [], "o", mfc="w", mec="0.3", ls="", ms=3.6, label="Upper bound only"); a.plot([], [], "D", color="k", ms=2.0, ls="", label="Motion-regressed")
    a.legend(fontsize=5.5, frameon=False, ncol=2, loc="upper right"); fig.text(0.005, 0.96, "a", fontsize=10, weight="bold")
    b = fig.add_subplot(gs[1])
    for r in R:
        vs = [v for v in r["vessels"] if v.get("shown_in_main_figure", True)]; cols = vessel_colours(vs)
        for v, c in zip(vs, cols):
            det = v["verdict"] == "detected"
            b.errorbar(v["mean_w_native_px"], v["pp_pct"], yerr=[[v["pp_pct"]-v["pp_ci"][0]], [v["pp_ci"][1]-v["pp_pct"]]], fmt="o" if _vtype(v) == "vein" else "s", ms=3.2, color=c, mfc=c if det else "w", mew=0.7, elinewidth=0.6)
            if SHOW_NOISE_FLOOR: b.plot(v["mean_w_native_px"], v["null_p95"], "_", color="k", ms=4)
            if SHOW_MOTION_OVERLAY and "motion_regressed" in v: b.plot(v["mean_w_native_px"], v["motion_regressed"]["pp"], "D", ms=1.8, color="k")
    b.set_xscale("log"); b.set_xticks([20, 30, 50, 80]); b.set_xticklabels(["20", "30", "50", "80"]); b.minorticks_off(); b.set_xlabel("Mean diameter (native pixels)"); b.set_ylabel("Peak-to-peak dilation (% of diameter)"); b.set_ylim(bottom=0); fig.text(0.60, 0.96, "b", fontsize=10, weight="bold")
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})): fig.savefig(os.path.join(out, f"brain_dilation_summary.{ext}"), **kw)
    plt.close(fig)

# ----------------------------------------------------------------------------- combine
def combine(out):
    files = sorted(glob.glob(os.path.join(out, "clips", "*", "results.json"))); R = [normalise_types(json.load(open(f))) for f in files]
    def pt(c):
        m = re.search(r"Pt(\d)", c); return f"Pt{m.group(1)}" if m else c
    for r in R: r["patient"] = pt(r["clip"])
    # rank clips: usability total + measured quality
    for r in R:
        det = [v for v in r["vessels"] if v["verdict"] == "detected"]
        r["n_detected"] = len(det); r["median_null_p95"] = float(np.median([v["null_p95"] for v in r["vessels"]])) if r["vessels"] else np.nan
        r["rank_score"] = r["usability"]["total"] + 0.15*len(det) - 0.05*(r["median_null_p95"] if np.isfinite(r["median_null_p95"]) else 1)
    order = sorted(R, key=lambda r: -r["rank_score"])
    fig = plt.figure(figsize=(18, 12)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
    ax = fig.add_subplot(gs[0, 0]); names = [r["clip"].replace("Human_Brain_Pulsatality_", "").replace("_brain_no_audio", "") for r in order]
    keys = ["stability", "focus", "glare", "pulse_snr", "vessel_count", "duration"]; M = np.array([[r["usability"][k] for k in keys] for r in order])
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto"); ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys, rotation=30, fontsize=8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{n}  [{r['usability']['total']:.2f}]" for n, r in zip(names, order)], fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w", fontsize=7)
    ax.set_title("clip usability sub-scores (0-1), ranked by combined score")
    ax = fig.add_subplot(gs[0, 1]); xs = []; lab = []; k = 0
    for ci, r in enumerate(order):
        for v in r["vessels"]:
            ax.bar(k, v["pp_pct"], color=COL[ci % 10], yerr=[[v["pp_pct"]-v["pp_ci"][0]], [v["pp_ci"][1]-v["pp_pct"]]], capsize=2)
            ax.plot([k-.4, k+.4], [v["null_p95"]]*2, "k-", lw=2); lab.append(f"{v['name']}{'*' if v['verdict']=='detected' else ''}"); xs.append(k); k += 1
        k += 1
    ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=5, rotation=90); ax.set_ylabel("cardiac p-p, % of diameter"); ax.set_title("per vessel (colour = clip, black = null p95 noise floor, * = detected)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL[i % 10]) for i in range(len(order))], labels=names, fontsize=6, loc="upper right")
    ax = fig.add_subplot(gs[1, :]); ax.axis("off")
    rows = [[n, r["patient"], f"{r['pulse']['bpm']:.0f}", f"{r['usability']['total']:.2f}", f"{r['n_detected']}/{len(r['vessels'])}",
             "; ".join(f"{v['name']}:{v['type_guess'].split()[0][:4]} {v['mean_w_native_px']:.0f}px {v['pp_pct']:.2f}%{'*' if v['verdict']=='detected' else ''}" for v in r["vessels"])] for n, r in zip(names, order)]
    tb = ax.table(cellText=rows, colLabels=["clip", "patient", "HR/min", "usability", "detected", "vessel: type diam px p-p% (* detected)"], loc="center", cellLoc="left", colWidths=[.13, .05, .05, .06, .06, .65])
    tb.auto_set_font_size(False); tb.set_fontsize(6.5); tb.scale(1, 2.2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "combined_diagnostics.png"), dpi=110); plt.close(fig); figure_combined(out, [dict(r, vessels=[v for v in r["vessels"] if v["verdict"] == "detected"]) for r in R], order)
    typ = {}
    for r in R:
        for v in r["vessels"]:
            if v["verdict"] == "detected": typ.setdefault(v["type_guess"].split()[0], []).append((r["patient"], v["pp_pct"]))
    pat = {}
    for r in R:
        for v in r["vessels"]: pat.setdefault(r["patient"], []).append(dict(clip=r["clip"], **{k: v[k] for k in ("name", "type_guess", "mean_w_native_px", "pp_pct", "pp_ci", "null_p95", "verdict")}))
    summ = dict(ranking=[dict(clip=r["clip"], patient=r["patient"], score=r["rank_score"], usability=r["usability"], n_detected=r["n_detected"], bpm=r["pulse"]["bpm"]) for r in order],
                by_patient=pat, detected_by_type={k: dict(n=len(v), median_pp_pct=float(np.median([x[1] for x in v])), min=float(np.min([x[1] for x in v])), max=float(np.max([x[1] for x in v]))) for k, v in typ.items()}, clips=R)
    json.dump(summ, open(os.path.join(out, "brain_dilation_results.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    L = ["# Brain vessel dilation: combined summary\n", "| rank | clip | patient | HR/min | usability | detected | n vessels |", "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(order): L.append(f"| {i+1} | {r['clip']} | {r['patient']} | {r['pulse']['bpm']:.0f} | {r['usability']['total']:.2f} | {r['n_detected']} | {len(r['vessels'])} |")
    L.append("\nSee clips/<clip>/notes.md for per-vessel tables.")
    open(os.path.join(out, "brain_dilation_notes.md"), "w").write("\n".join(L)+"\n")
    print(json.dumps(summ["ranking"], indent=1, default=str)); print(summ["detected_by_type"])

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?"); ap.add_argument("--out", default="."); ap.add_argument("--roi", default="0,0,1,1", help="x0,y0,x1,y1 as fractions of the frame")
    ap.add_argument("--scale", type=float, default=None, help="work scale vs native (default min(1, 1000px/ROI width))")
    ap.add_argument("--vessels", default=None, help="JSON list of {name,p0:[x,y],p1:[x,y]} in work-pixel coords (from a previous run's vessels.json)")
    ap.add_argument("--win", type=float, default=60.0, help="analysis window length (s)"); ap.add_argument("--max-sec", type=float, default=None)
    ap.add_argument("--field", default=None, help="central surgical-field box x0,y0,x1,y1 as frame fractions (vessels are only taken inside it)"); ap.add_argument("--review-only", action="store_true"); ap.add_argument("--t", type=float, default=None)
    ap.add_argument("--gifs-only", action="store_true"); ap.add_argument("--keep-work", action="store_true"); ap.add_argument("--name", default=None); ap.add_argument("--combine", default=None); ap.add_argument("--replot", default=None, help="out dir: redraw per-clip figures from results.json")
    a = ap.parse_args()
    if a.combine: return combine(a.combine)
    if a.replot:
        for f in glob.glob(os.path.join(a.replot, "clips", "*", "results.json")): figure_clip(os.path.dirname(f)); figure_supp(os.path.dirname(f))
        return
    roi = tuple(float(x) for x in a.roi.split(",")); field = tuple(float(x) for x in a.field.split(",")) if a.field else (roi[0]+0.12*(roi[2]-roi[0]), roi[1]+0.12*(roi[3]-roi[1]), roi[2]-0.12*(roi[2]-roi[0]), roi[3]-0.12*(roi[3]-roi[1]))
    name = a.name or re.sub(r"[^A-Za-z0-9]+", "_", os.path.splitext(os.path.basename(a.video))[0]).strip("_")
    if a.review_only: return review(a.video, a.out, roi, a.scale, field, a.vessels, name, a.t)
    run_clip(a.video, a.out, roi, a.scale, a.vessels, a.win, a.max_sec, a.keep_work, a.name, field, a.gifs_only)

if __name__ == "__main__":
    main()
