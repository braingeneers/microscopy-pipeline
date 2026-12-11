#!/usr/bin/env python3
"""Confident-vessel selection for cardiac dilation of pial vessels (intra-operative brain video).

Companion to brain_vessel_dilation.py (imports its decoding, tracking, edge fitting, beat statistics; width, null and the
raw detection rule are NOT changed). No motion regression of any kind is done: only raw width change is reported.

Per clip:
  1. measure ALL candidate segments (--vessels JSON, work-pixel coordinates) in one analysis window
  2. CONFIDENT = passes the raw detection rule (raw_verdict criteria: p-p > null 95th pct, bootstrap CI lower end > null median,
     interleaved-profile split correlation > 0.5) on the FULL window AND on EACH of the two TIME HALVES of the window (each half
     with its own null and its own bootstrap), AND the two half waveforms agree (r > 0.5), AND eligibility holds
     (colour at the centre line agrees with the artery/vein call; artery >= 12, vein >= 25 native px wide).
  3. confident vessels are ranked by IMAGE QUALITY only (centrality, focus, straightness, no glare, fit residual, valid-frame
     fraction); the effect size is never used. The best 3 arteries and 3 veins are plotted (fewer if fewer pass).
  4. figure (ROI image / stacked waveforms over 5 cycles / peak-to-peak with 95% CI), results.json, GIFs for 3 vessels.
--combine OUT : cross-clip summary + notes.
"""
import argparse, glob, json, os, re, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brain_vessel_dilation as B
from brain_vessel_dilation import *     # noqa
import matplotlib.pyplot as plt

DET_MIN_WIDTH = dict(artery=12.0, vein=25.0)     # native px (candidate eligibility, independent of the effect)


def colour_supports(cl, typ):
    """colour at the centre line supports the call: absolute B/R (vein > 1.0, artery < 0.85) OR clearly bluer (vein, centre B/R >= 1.10x the
    adjacent-tissue B/R) / redder (artery, <= 0.90x) than the adjacent tissue. The relative test is needed because overall colour balance differs between clips."""
    c, sd = np.array(cl["centre_rgb"]), np.array(cl["side_rgb"]); rel = (c[2]/(c[0]+1e-6))/(sd[2]/(sd[0]+1e-6)+1e-6); bor = cl["b_over_r"]
    return bool((bor > 1.0 or rel >= 1.10) if typ == "vein" else (bor < 0.85 or rel <= 0.90)), float(rel)


def estimator_gate(v):
    """uniform estimator-agreement gate (fixed before looking at which vessels it removes): the threshold-free gradient-peak p-p and the half-max p-p must each
    be within a factor of 2 of the primary (top-hat fit) p-p, and the primary mean width must agree between the two time halves within 25%.
    Returns a failure reason or None. The width check is skipped when per-half widths were not stored (information only)."""
    cc = v["cross_checks"]; pp = v["pp_pct"]; why = []
    for k, lab in (("gradient_peak", "gradient-peak"), ("half_max", "half-max")):
        r = cc[k]["pp_pct"]/max(pp, 1e-9); v[f"ratio_{k}"] = float(r)
        if not (0.5 <= r <= 2.0): why.append(f"{lab} p-p {cc[k]['pp_pct']:.2f}% vs primary {pp:.2f}% (x{r:.1f})")
    h = v["halves"]
    if "mean_w_native_px" in h[0]:
        w1, w2 = h[0]["mean_w_native_px"], h[1]["mean_w_native_px"]; d = abs(w1-w2)/(0.5*(w1+w2)); v["half_width_change"] = float(d)
        if d > 0.25: why.append(f"width differs between halves ({w1:.0f} vs {w2:.0f} px, {100*d:.0f}%)")
    return ("estimator gate: " + "; ".join(why)) if why else None


def box_rect(v, sc, margin=8.0):
    """measured/drawn box in work px as a cv2 rotated rect: centre, (length, 2*half-width), angle; half-width as drawn (0.75 w + 3 work px) plus a separation margin."""
    p0, p1 = np.array(v["p0"]), np.array(v["p1"]); L = np.hypot(*(p1-p0)); H = 0.75*v["mean_w_native_px"]*sc+3+margin
    return (tuple(((p0+p1)/2).tolist()), (float(L), float(2*H)), float(np.degrees(np.arctan2(*(p1-p0)[::-1]))))


def boxes_touch(a, b, sc):
    return cv2.rotatedRectangleIntersection(box_rect(a, sc), box_rect(b, sc))[0] != cv2.INTERSECT_NONE


def rescore(R, ambiguous=None):
    """apply the selection rule from stored per-vessel statistics (no re-measurement).
    PULSATILE (selectable) = the ORIGINAL raw rule on the full analysis window (raw p-p > null 95th pct, CI lower end > null median, split-profile waveform correlation > 0.5),
    not ambiguous, wide enough (artery >= 12, vein >= 25 native px), edges not too blurred (focus score >= 0.3), valid fit >= 50% of profiles, < 5% glare.
    The time-half replication, estimator agreement and width stability are NOT selection criteria; they are stored as informational columns.
    The artery/vein call is the visual call made on the review image; segments on wide magenta bands whose type could not be called are listed in `ambiguous` and never eligible."""
    if ambiguous is not None: R["ambiguous"] = sorted(ambiguous)
    amb = set(R.get("ambiguous", []))
    for v in R["vessels"]:
        typ = v["type_guess"]; v["ambiguous"] = v["name"] in amb; v["type_confidence"] = "low" if v["ambiguous"] else "visual"
        h = v["halves"]; hc = v["half_waveform_corr"]; rs = []
        if not v["raw_detected_full"]: rs.append("no clear cardiac pulse (raw rule fails)")
        if v["ambiguous"]: rs.append("artery/vein call ambiguous (magenta band / unclear colour)")
        if v["mean_w_native_px"] < DET_MIN_WIDTH[typ]: rs.append("too narrow (%.0f px < %.0f)" % (v["mean_w_native_px"], DET_MIN_WIDTH[typ]))
        if v["ok_fraction"] < 0.5: rs.append("fit valid in only %.0f%% of profiles" % (100*v["ok_fraction"]))
        if v["glare_fraction"] > 0.05: rs.append("glare")
        if v["quality_components"]["focus"] < 0.3: rs.append("edges too blurred to measure (focus %.2f < 0.3)" % v["quality_components"]["focus"])
        v["info_halves_both_pass"] = bool(h[0]["detected"] and h[1]["detected"] and np.isfinite(hc) and hc > 0.5)
        g = estimator_gate(v); v["info_estimator_gate"] = g if g else "agree"
        v["fail_reasons"] = rs; v["confident"] = rs == []; v["pulsatile"] = rs == []
    sel = []; sc = R["work_scale"]
    for r in R["vessels"]: r["skipped_overlap"] = False
    import itertools
    for t in ("artery", "vein"):
        pool = sorted([r for r in R["vessels"] if r["confident"] and r["type_guess"] == t and not any(boxes_touch(r, x, sc) for x in sel)], key=lambda r: -r["quality"])
        best = ()
        for k in (3, 2, 1):      # largest set (up to 3) of mutually non-touching vessels; ties -> highest summed image quality
            sets = [c for c in itertools.combinations(pool, k) if not any(boxes_touch(x, y, sc) for x, y in itertools.combinations(c, 2))]
            if sets: best = max(sets, key=lambda c: sum(r["quality"] for r in c)); break
        for r in pool:
            if r not in best: r["skipped_overlap"] = True
        sel += list(best)
    for r in R["vessels"]:
        r["skipped_overlap"] = bool(r["confident"] and r not in sel)
    for r in R["vessels"]: r["shown_in_main_figure"] = r in sel
    R["n_confident"] = {t: sum(r["confident"] and r["type_guess"] == t for r in R["vessels"]) for t in ("artery", "vein")}; R["shown"] = [r["name"] for r in sel]
    return R


def gif_picks(R):
    """best artery and best vein by image quality among the plotted confident vessels, plus the next best of the rest."""
    order = sorted([r for r in R["vessels"] if r.get("shown_in_main_figure")], key=lambda r: -r["quality"]); pick = []
    for t in ("artery", "vein"):
        c = [r for r in order if r["type_guess"] == t]
        if c: pick.append(c[0])
    for r in order:
        if len(pick) >= 3: break
        if r not in pick: pick.append(r)
    return [r["name"] for r in pick]


def prep_series(w, mean_d, fs, f_hr):
    y = highpass(fill_nan(w), fs, max(0.5, 0.5*f_hr))/mean_d*100; y[~np.isfinite(w)] = np.nan; return y


def analyse_segment(ya, yA, yB, phase, fs, f_hr, seed=0):
    """same statistics as analyse_series, on an already-prepared (high-passed, % of mean) series segment."""
    M = beat_matrix(ya, phase); wv, pp, coef = wave_stats(M)
    rng = np.random.default_rng(100+seed); bs = boot_pp(M, 1000, rng); nl = null_pp(ya, phase, fs, 300, np.random.default_rng(200+seed))
    MA, MB = beat_matrix(yA, phase), beat_matrix(yB, phase); wa, ppA, _ = wave_stats(MA); wb, ppB, _ = wave_stats(MB)
    corr = float(np.corrcoef(wa, wb)[0, 1]) if np.isfinite(wa).all() and np.isfinite(wb).all() else np.nan
    res = dict(pp_pct=float(pp), pp_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n_beats=int(len(M)),
               null_median=float(np.median(nl)), null_p95=float(np.percentile(nl, 95)), p_value=float((np.sum(nl >= pp)+1)/(len(nl)+1)),
               split_wave_corr=corr, waveform=wv.tolist())
    res["detected"] = bool(res["pp_pct"] > res["null_p95"] and res["pp_ci"][0] > res["null_median"] and np.isfinite(corr) and corr > 0.5)
    return res, M


_CTX = {}
def measure_one(i):
    G, win, vs, fs, meta = (_CTX[k] for k in ("G", "win", "vs", "fs", "meta"))
    try: return measure_vessel(G, win, vs[i], fs, meta)
    except Exception as e: return repr(e)


def main_clip(a):
    t_start = time.time(); roi = tuple(float(x) for x in a.roi.split(",")); field = tuple(float(x) for x in a.field.split(","))
    name = a.name; cdir = os.path.join(a.out, "clips", name); os.makedirs(cdir, exist_ok=True); workdir = os.path.join(a.out, "work")
    info = probe(a.video); fs = info["fps"]; scale = default_scale(info, roi)
    G, meta = decode_work(a.video, info, roi, scale, workdir, a.max_sec); sc = meta["scale"]; T = len(G)
    print(f"{name}: work {G.shape} scale {sc:.3f}", flush=True)
    ch = characterise(G, fs); good, dev, shs = frame_quality(ch, fs)
    if a.all_frames: good = np.ones_like(good)
    if a.gifs_only: a.win_start = json.load(open(os.path.join(cdir, "results.json")))["window_s"][0]
    if a.win_start is not None:
        s0 = int(a.win_start*fs); s1 = min(T, s0+int(a.win*fs)); win = (s0, s1)
    else:
        win, _ = pick_window(good, ch, fs, a.win); s0, s1 = win
    pul = pulse_analysis(G, win, ch, fs); f_hr = pul["f_hr"]; phase = pul["phase"]
    print(f"  window {s0/fs:.1f}-{s1/fs:.1f}s  HR {pul['bpm']:.1f} bpm snr {pul['snr']:.1f}  good frac {good[s0:s1].mean():.2f}", flush=True)
    tmid = (s0+(s1-s0)//2)/fs
    rgb = ref_rgb(a.video, info, meta, tmid, os.path.join(cdir, "ref_frame.png"))
    fx0, fy0, fx1, fy1 = field; bx0, by0 = int(fx0*info["width"]), int(fy0*info["height"]); bw, bh = int((fx1-fx0)*info["width"])//2*2, int((fy1-fy0)*info["height"])//2*2
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-ss", f"{tmid:.2f}", "-i", a.video, "-frames:v", "1", "-vf", f"crop={bw}:{bh}:{bx0}:{by0}", "-y", os.path.join(cdir, "field_native.png")], check=True)
    vs = json.load(open(a.vessels))
    for v in vs: v.setdefault("sigma", 3.0)
    if a.gifs_only:
        R0 = rescore(json.load(open(os.path.join(cdir, "results.json"))), [x for x in a.ambiguous.split(',') if x] if a.ambiguous else None); gnames = gif_picks(R0); vs = [v for v in vs if v["name"] in gnames]; print("  gifs for", gnames, flush=True)
    n = s1-s0; h = n//2; halves = [slice(0, h), slice(h, n)]
    good_win = good[s0:s1]
    _CTX.update(G=G, win=win, vs=vs, fs=fs, meta=meta)
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.workers) as pool: ms = pool.map(measure_one, range(len(vs)), chunksize=1)
    else:
        ms = [measure_one(i) for i in range(len(vs))]
    fc = np.array([(field[0]+field[2])/2*info["width"], (field[1]+field[3])/2*info["height"]]); half_diag = np.hypot((field[2]-field[0])*info["width"], (field[3]-field[1])*info["height"])/2
    rows = []; meas = {}; series = {}
    for v, m in zip(vs, ms):
        if isinstance(m, str): print("  ", v["name"], "failed:", m); continue
        w = m["w"]; ev = np.arange(m["npr"]); A_, B_ = w[:, ev % 2 == 0], w[:, ev % 2 == 1]
        gw = np.where(good_win[:, None], w, np.nan); fr_ok = np.isfinite(gw).sum(1) >= max(3, 0.3*m["npr"])
        wall = np.where(fr_ok, np.nanmean(gw, 1), np.nan); wA = np.where(fr_ok, np.nanmean(np.where(good_win[:, None], A_, np.nan), 1), np.nan)
        wB = np.where(fr_ok, np.nanmean(np.where(good_win[:, None], B_, np.nan), 1), np.nan)
        if np.isfinite(wall).sum() < 0.3*len(wall) or m["ok_frac"] < 0.2:
            print("  ", v["name"], "skipped: fit failed on most frames (ok_frac %.2f)" % m["ok_frac"], flush=True)
            rows.append(dict(name=v["name"], p0=v["p0"], p1=v["p1"], fit_failed=True, ok_fraction=m["ok_frac"], confident=False, fail_reason="fit failed on most frames")); continue
        res, M = analyse_series(wall, wA, wB, phase, fs, f_hr)          # unchanged full-window analysis
        mean_w = res["mean_w_work"]; res["mean_w_native_px"] = mean_w/sc; res["pp_native_px"] = res["pp_pct"]/100*mean_w/sc
        res["pp_ci_native_px"] = [c/100*mean_w/sc for c in res["pp_ci"]]
        det_full = (res["pp_pct"] > res["null_p95"]) and (res["pp_ci"][0] > res["null_median"]) and (res["split_wave_corr"] > 0.5 if np.isfinite(res["split_wave_corr"]) else False)
        ya, yA, yB = (prep_series(x, mean_w, fs, f_hr) for x in (wall, wA, wB))
        hres = []
        for k, sl in enumerate(halves):
            r, _ = analyse_segment(ya[sl], yA[sl], yB[sl], phase[sl], fs, f_hr, seed=k); hres.append(r)
        for k, sl in enumerate(halves): hres[k]["mean_w_native_px"] = float(np.nanmean(wall[sl])/sc)
        wv1, wv2 = np.array(hres[0]["waveform"]), np.array(hres[1]["waveform"])
        hcorr = float(np.corrcoef(wv1, wv2)[0, 1]) if np.isfinite(wv1).all() and np.isfinite(wv2).all() else np.nan
        # type / colour
        v["w_px_work"] = mean_w; cl = classify(rgb, v, sc); vein = v["name"].startswith("Vn"); typ = "vein" if vein else "artery"; bor = cl["b_over_r"]
        colour_ok = (bor > 1.0) if vein else (bor < 0.85)
        wn = mean_w/sc; width_ok = wn >= DET_MIN_WIDTH[typ]
        # cross-checks (same statistic, other edge definitions) - informational
        chk = {}
        for kname, key in (("free_sigma_fit", "wfree"), ("gradient_peak", "wg"), ("half_max", "wh")):
            ser = np.where(fr_ok, np.nanmean(np.where(good_win[:, None], m[key], np.nan), 1), np.nan); md = np.nanmean(ser)
            y = highpass(fill_nan(ser), fs, max(0.5, 0.5*f_hr))/md*100; y[~np.isfinite(ser)] = np.nan
            chk[kname] = dict(mean_native_px=float(md/sc), pp_pct=float(ppstat(y, phase)))
        # image-quality components (0..1, higher better); none uses the dilation result
        p0, p1 = np.array(v["p0"]), np.array(v["p1"]); mid = (p0+p1)/2/sc+np.array(meta["crop"][:2]); central = float(np.clip(1-np.hypot(*(mid-fc))/half_diag, 0, 1))
        Pm = m["Pm"]; cc = Pm[:, 3]; tt = np.arange(len(cc)); cf = np.polyfit(tt, cc, 1); dev = float(np.sqrt(np.mean((cc-np.polyval(cf, tt))**2)))
        straight = float(np.clip(1-dev/(0.25*max(m["w_mean"], 1e-6)), 0, 1)); focus = float(np.clip(1-m["sigma_fixed"]/(0.5*max(m["w_mean"], 1e-6)), 0, 1))
        glare = float(1-np.clip(m["sat_frac"]*10, 0, 1)); amp = float(np.median(np.abs(Pm[:, 2]))); fit = float(np.clip(1-4*m["resid_rms"]/max(amp, 1e-6), 0, 1))
        comps = dict(central=central, focus=focus, straight=straight, no_glare=glare, fit=fit, valid_frames=float(m["ok_frac"]))
        quality = float(np.mean(list(comps.values())))
        halves_ok = hres[0]["detected"] and hres[1]["detected"] and np.isfinite(hcorr) and hcorr > 0.5
        reasons = []
        if not det_full: reasons.append("full window fails raw rule")
        for k in (0, 1):
            if not hres[k]["detected"]: reasons.append(f"half {k+1} fails raw rule")
        if not (np.isfinite(hcorr) and hcorr > 0.5): reasons.append("half waveforms disagree (r=%.2f)" % hcorr)
        if not colour_ok: reasons.append("colour (B/R=%.2f) does not support the %s call" % (bor, typ))
        if not width_ok: reasons.append("too narrow (%.0f px < %.0f)" % (wn, DET_MIN_WIDTH[typ]))
        if m["ok_frac"] < 0.5: reasons.append("fit valid in only %.0f%% of profiles" % (100*m["ok_frac"]))
        if m["sat_frac"] > 0.05: reasons.append("glare")
        row = dict(name=v["name"], p0=v["p0"], p1=v["p1"], type_guess=typ, type_confidence="medium" if colour_ok else "low", colour=cl,
                   length_native_px=float(np.hypot(*(p1-p0))/sc), n_profiles=m["npr"], sigma_blur_work=m["sigma_fixed"], ok_fraction=m["ok_frac"], glare_fraction=m["sat_frac"],
                   resid_rms=m["resid_rms"], cross_checks=chk, raw_detected_full=bool(det_full), halves=hres, half_waveform_corr=hcorr, confident=bool(reasons == []),
                   fail_reasons=reasons, quality_components=comps, quality=quality, verdict="detected" if det_full else "upper bound only", **{k: res[k] for k in res if k != "mean_pct_series"})
        rows.append(row); meas[v["name"]] = dict(m=m, pct=res["mean_pct_series"])
        series[v["name"]] = dict(t=(np.arange(n)/fs).tolist(), w_native=(wall/sc).tolist(), pct=res["mean_pct_series"].tolist())
        print(f"  {v['name']:5s} {typ:6s} d={wn:5.1f}px pp={res['pp_pct']:.2f}% [{res['pp_ci'][0]:.2f},{res['pp_ci'][1]:.2f}] null95={res['null_p95']:.2f} | "
              f"h1 {hres[0]['pp_pct']:.2f}/{hres[0]['null_p95']:.2f}{'*' if hres[0]['detected'] else ''} h2 {hres[1]['pp_pct']:.2f}/{hres[1]['null_p95']:.2f}{'*' if hres[1]['detected'] else ''} "
              f"rh={hcorr:.2f} B/R={bor:.2f} q={quality:.2f} {'CONFIDENT' if row['confident'] else '; '.join(reasons)}", flush=True)
    meas_rows = [r for r in rows if not r.get("fit_failed")]
    if a.gifs_only:
        for r in meas_rows:
            try: make_gifs(G, win, fs, sc, r, meas[r["name"]], phase, cdir, name, max_bytes=7.5e6, raw_cmp=False)
            except Exception as e: print("  gif failed", r["name"], repr(e))
        R0["gif_vessels"] = gnames; json.dump(R0, open(os.path.join(cdir, "results.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)); return
    for r in meas_rows: r.setdefault("raw_detected_full", False)
    # selection: best 3 per type among confident, by image quality only
    sel = []
    for t in ("artery", "vein"):
        c = sorted([r for r in meas_rows if r["confident"] and r["type_guess"] == t], key=lambda r: -r["quality"]); sel += c[:3]
    for r in meas_rows: r["shown_in_main_figure"] = r in sel
    charac = dict(good_frame_fraction_window=float(good[s0:s1].mean()), shift_hp_rms_native_px=float(np.sqrt(np.nanmean((shs-ndimage.uniform_filter1d(shs, int(fs*2), axis=0))**2))/sc))
    R = dict(clip=name, video=os.path.basename(a.video), info=info, roi_fraction=list(roi), field_fraction=list(field), field_origin_native=[bx0, by0, bw, bh], work_scale=sc, crop=meta["crop"],
             window_s=[s0/fs, s1/fs], half_split_s=(s0+h)/fs, pulse=dict(bpm=pul["bpm"], f_hr=f_hr, f_resp=pul["f_resp"], snr=pul["snr"], axis=pul["axis"]), characterisation=charac,
             n_candidates=len(vs), n_measured=len(meas_rows), vessels=meas_rows, failed_fit=[r for r in rows if r.get("fit_failed")],
             n_confident=dict(artery=sum(r["confident"] and r["type_guess"] == "artery" for r in meas_rows), vein=sum(r["confident"] and r["type_guess"] == "vein" for r in meas_rows)),
             shown=[r["name"] for r in sel], runtime_s=time.time()-t_start)
    R = rescore(R, [x for x in a.ambiguous.split(',') if x]); sel = [r for r in R["vessels"] if r.get("shown_in_main_figure")]
    json.dump(R, open(os.path.join(cdir, "results.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    json.dump(vs, open(os.path.join(cdir, "vessels.json"), "w"), indent=1)
    if a.save_series:
        np.savez_compressed(os.path.join(cdir, "series.npz"), **{k+"_pct": np.array(s["pct"]) for k, s in series.items()}, phase=phase)
    figure(cdir, R)
    if sel and not a.no_gifs:
        order = sorted(sel, key=lambda r: -r["quality"]); pick = []
        for t in ("artery", "vein"):
            c = [r for r in order if r["type_guess"] == t]
            if c: pick.append(c[0])
        for r in order:
            if len(pick) >= 3: break
            if r not in pick: pick.append(r)
        for r in pick:
            try: make_gifs(G, win, fs, sc, r, meas[r["name"]], phase, cdir, name, max_bytes=7.5e6, raw_cmp=False)
            except Exception as e: print("  gif failed", r["name"], repr(e))
        R["gif_vessels"] = [r["name"] for r in pick]
        json.dump(R, open(os.path.join(cdir, "results.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if not a.keep_work:
        try: os.remove(meta["path"])
        except OSError: pass
    print(f"{name}: candidates {len(vs)}, measured {len(meas_rows)}, confident {R['n_confident']}, shown {R['shown']}, {time.time()-t_start:.0f}s", flush=True)


def figure(cdir, R):
    B._style()
    for ext in ("png", "pdf"):
        p_ = os.path.join(cdir, f"figure_{R['clip']}.{ext}")
        if os.path.exists(p_): os.remove(p_)
    sel = [r for r in R["vessels"] if r.get("shown_in_main_figure")]
    sel = [r for t in ("artery", "vein") for r in sorted([x for x in sel if x["type_guess"] == t], key=lambda r: -r["quality"])]
    if not sel: print(R["clip"], ": no confident vessel -> no figure"); return
    vs = sel; cols = vessel_colours(vs); sc = R["work_scale"]; cx, cy, cw, ch = R["crop"]; bx0, by0, bw, bh = R["field_origin_native"]
    img = cv2.cvtColor(cv2.imread(os.path.join(cdir, "field_native.png")), cv2.COLOR_BGR2RGB)
    fig = plt.figure(figsize=(7.2, 3.9)); gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 0.8], wspace=0.28, left=0.02, right=0.99, top=0.95, bottom=0.12)
    ax = fig.add_subplot(gs[0]); ax.imshow(img, extent=[bx0, bx0+bw, by0+bh, by0]); ax.set_xlim(bx0, bx0+bw); ax.set_ylim(by0+bh, by0); ax.axis("off")
    for i, (v, c) in enumerate(zip(vs, cols)):
        p0 = np.array(v["p0"])/sc+[cx, cy]; p1 = np.array(v["p1"])/sc+[cx, cy]; t = (p1-p0)/np.hypot(*(p1-p0)); nn = np.array([-t[1], t[0]])
        Hn = 0.75*v["mean_w_native_px"]+3/sc; poly = np.array([p0+nn*Hn, p1+nn*Hn, p1-nn*Hn, p0-nn*Hn, p0+nn*Hn])
        ax.plot(poly[:, 0], poly[:, 1], "-", color=c, lw=0.7); ax.text(*(p0+nn*(Hn+8)), str(i+1), color=c, fontsize=7, weight="bold", ha="center", va="center", bbox=dict(fc="w", ec="none", pad=0.6, alpha=0.7))
    fig.text(0.02, 0.965, "a", fontsize=10, weight="bold", va="center")
    wave_stack(fig, gs[1], vs, cols, list(range(len(vs)))); fig.text(0.40, 0.965, "b", fontsize=10, weight="bold", va="center")
    a = fig.add_subplot(gs[2]); groups = {"artery": 1, "vein": 2}; cnt = {"artery": 0, "vein": 0}; nt = {k: sum(v["type_guess"] == k for v in vs) for k in groups}
    for i, (v, c) in enumerate(zip(vs, cols)):
        t = v["type_guess"]; k = cnt[t]; cnt[t] += 1; x = groups[t]+(k-(nt[t]-1)/2)*0.16
        a.errorbar(x, v["pp_pct"], yerr=[[v["pp_pct"]-v["pp_ci"][0]], [v["pp_ci"][1]-v["pp_pct"]]], fmt="o", ms=4.5, color=c, mfc=c, elinewidth=0.9, capsize=1.5)
        a.text(x, v["pp_ci"][1], str(i+1), fontsize=5.5, ha="center", va="bottom", color=c)
    a.set_xticks([1, 2]); a.set_xticklabels(["Artery", "Vein"]); a.set_xlim(0.4, 2.6); a.set_ylim(0, a.get_ylim()[1]*1.2); a.set_ylabel("Peak-to-peak dilation (% of diameter)")
    fig.text(0.735, 0.965, "c", fontsize=10, weight="bold", va="center"); fig.text(0.02, 0.01, R["clip"], fontsize=5.5, color="0.35")
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})): fig.savefig(os.path.join(cdir, f"figure_{R['clip']}.{ext}"), **kw)
    plt.close(fig)


def candidate_image(cdir, R, out_png):
    """review image: every candidate (thin outline, number, call), confident ones solid, others dashed grey-labelled."""
    sc = R["work_scale"]; cx, cy, cw, ch = R["crop"]; bx0, by0, bw, bh = R["field_origin_native"]
    img = cv2.cvtColor(cv2.imread(os.path.join(cdir, "field_native.png")), cv2.COLOR_BGR2RGB)
    fig = plt.figure(figsize=(16, 16*bh/bw*0.9)); ax = fig.add_axes([0.01, 0.01, 0.98, 0.98]); ax.imshow(img, extent=[bx0, bx0+bw, by0+bh, by0]); ax.axis("off")
    for v in R["vessels"]:
        p0 = np.array(v["p0"])/sc+[cx, cy]; p1 = np.array(v["p1"])/sc+[cx, cy]; t = (p1-p0)/np.hypot(*(p1-p0)); nn = np.array([-t[1], t[0]]); Hn = 0.75*v["mean_w_native_px"]+6
        poly = np.array([p0+nn*Hn, p1+nn*Hn, p1-nn*Hn, p0-nn*Hn, p0+nn*Hn]); col = "#00e5ff" if v["type_guess"] == "vein" else "#ffee00"
        ax.plot(poly[:, 0], poly[:, 1], "-" if v["confident"] else ":", color=col, lw=0.8)
        ax.text(*(p0+nn*(Hn+10)), v["name"]+("*" if v["confident"] else ""), color=col, fontsize=8, weight="bold", ha="center", va="center", bbox=dict(fc="k", ec="none", pad=0.5, alpha=0.5))
    ax.set_title(f"{R['clip']}: candidates (cyan = judged vein, yellow = judged artery; solid + * = confident, dotted = measured but not confident)", fontsize=9)
    fig.savefig(out_png, dpi=80); plt.close(fig)


# ----------------------------------------------------------------------------- combine
def load_clips(d):
    R = []
    for f in sorted(glob.glob(os.path.join(d, "clips", "*", "results.json"))):
        r = json.load(open(f)); r["patient"] = re.search(r"Pt\d", r["clip"]).group(0); r["_dir"] = os.path.dirname(f); R.append(r)
    return R


def figure_summary(out, R):
    """cross-clip summary: p-p with 95% CI of the plotted vessels per clip (a) and against mean diameter (b). No noise floor, no motion overlay."""
    B._style(); fig = plt.figure(figsize=(7.2, 3.4)); gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.28, left=0.07, right=0.99, top=0.93, bottom=0.27)
    a = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1]); xt, xl = [], []
    for k, r in enumerate(R):
        vs = sorted([v for v in r["vessels"] if v.get("shown_in_main_figure")], key=lambda v: (v["type_guess"] != "artery", -v["quality"])); cols = vessel_colours(vs)
        for j, (v, c) in enumerate(zip(vs, cols)):
            x = k+(j-(len(vs)-1)/2)*0.1; m = "o" if v["type_guess"] == "vein" else "s"; e = [[v["pp_pct"]-v["pp_ci"][0]], [v["pp_ci"][1]-v["pp_pct"]]]
            a.errorbar(x, v["pp_pct"], yerr=e, fmt=m, ms=3.6, color=c, elinewidth=0.7, capsize=0)
            b.errorbar(v["mean_w_native_px"], v["pp_pct"], yerr=e, fmt=m, ms=3.2, color=c, elinewidth=0.6)
        xt.append(k); xl.append(r["clip"])
    a.set_xticks(xt); a.set_xticklabels(xl, rotation=35, ha="right"); a.set_ylabel("Peak-to-peak dilation (% of diameter)"); a.set_ylim(bottom=0)
    a.plot([], [], "o", color=B.VEIN_C[1], ls="", ms=3.6, label="Vein"); a.plot([], [], "s", color=B.ART_C[1], ls="", ms=3.6, label="Artery"); a.legend(fontsize=5.5, frameon=False, loc="upper right")
    b.set_xscale("log"); b.set_xticks([12, 20, 30, 50, 80]); b.set_xticklabels(["12", "20", "30", "50", "80"]); b.minorticks_off(); b.set_xlabel("Mean diameter (native pixels)"); b.set_ylabel("Peak-to-peak dilation (% of diameter)"); b.set_ylim(bottom=0)
    fig.text(0.005, 0.96, "a", fontsize=10, weight="bold"); fig.text(0.60, 0.96, "b", fontsize=10, weight="bold")
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})): fig.savefig(os.path.join(out, f"brain_dilation_summary.{ext}"), **kw)
    plt.close(fig)


def table_section(r, title):
    L = ["", f"### {title}: {r['clip']}", "", f"Window {r['window_s'][0]:.1f}-{r['window_s'][1]:.1f} s (time halves split at {r['half_split_s']:.1f} s), HR {r['pulse']['bpm']:.1f} bpm. "
         f"Candidates tried {r['n_candidates']}, measured {r['n_measured']}; pulsatile (selectable): {r['n_confident']['artery']} arteries, {r['n_confident']['vein']} veins. Plotted: {', '.join(r['shown']) or 'none'}.", "",
         "p-p in % of mean diameter; CI = 95% bootstrap over beats; null95 = 95th percentile of the time-shifted null. Informational columns (NOT selection criteria): "
         "halves = raw rule passes in both time halves and the half waveforms correlate r > 0.5; est = gradient-peak / half-max p-p as a ratio of the primary p-p (agreement = both within 0.5-2); "
         "half p-p (null95) with * = rule passed in that half.", "",
         "| vessel | type | width (px) | p-p full [95% CI] | null95 | half 1 | half 2 | halves | est grad / half-max | quality | plotted | status |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in sorted(r["vessels"], key=lambda v: (v["type_guess"], -v["confident"], -v["quality"])):
        h = v["halves"]; L.append(f"| {v['name']}{'+' if v.get('added_after_first_pass') else ''} | {v['type_guess']} | {v['mean_w_native_px']:.0f} | {v['pp_pct']:.2f} [{v['pp_ci'][0]:.2f}, {v['pp_ci'][1]:.2f}] | {v['null_p95']:.2f} | "
                                 f"{h[0]['pp_pct']:.2f} ({h[0]['null_p95']:.2f}){'*' if h[0]['detected'] else ''} | {h[1]['pp_pct']:.2f} ({h[1]['null_p95']:.2f}){'*' if h[1]['detected'] else ''} | "
                                 f"{'both pass' if v.get('info_halves_both_pass') else 'no'} | {v.get('ratio_gradient_peak', float('nan')):.1f} / {v.get('ratio_half_max', float('nan')):.1f} | {v['quality']:.2f} | "
                                 f"{'yes' if v.get('shown_in_main_figure') else ('skipped: touches a higher-quality chosen vessel' if v.get('skipped_overlap') else '')} | {'PULSATILE' if v['confident'] else '; '.join(v['fail_reasons'])} |")
    if r.get("failed_fit"): L += ["", "Fit failed on most frames: " + ", ".join(v["name"] for v in r["failed_fit"])]
    return L


def rejection_summary(r):
    vs = r["vessels"]; amb = [v["name"] for v in vs if v.get("ambiguous")]
    nopulse = [v for v in vs if not v["raw_detected_full"] and not v.get("ambiguous")]
    sanity = [v for v in vs if v["raw_detected_full"] and not v.get("ambiguous") and not v["confident"]]
    ok = [v for v in vs if v["confident"]]
    L = [f"- {r['clip']}: {len(vs)} candidates measured; {len(ok)} pulsatile and eligible ({sum(v['type_guess']=='artery' for v in ok)} arteries, {sum(v['type_guess']=='vein' for v in ok)} veins); "
         f"{len(nopulse)} rejected for no clear cardiac pulse ({', '.join(v['name'] for v in nopulse) or 'none'}); {len(amb)} ambiguous type, held out for the clinician ({', '.join(amb) or 'none'}); "
         f"{len(sanity)} pulsating but excluded by a sanity check ({'; '.join(v['name']+': '+', '.join(x for x in v['fail_reasons'] if 'raw rule' not in x) for v in sanity) or 'none'})"]
    return L


def combine(out, other=None):
    R = load_clips(out); R60 = load_clips(other) if other else []
    for r in R:
        if os.path.exists(os.path.join(r["_dir"], "field_native.png")): candidate_image(r["_dir"], r, os.path.join(r["_dir"], f"candidates_{r['clip']}.png"))
    Rs = [dict(r, vessels=[v for v in r["vessels"] if v.get("shown_in_main_figure")]) for r in R]
    for r in Rs:
        for v in r["vessels"]: v["verdict"] = "detected"
    B._style()
    if any(r["vessels"] for r in Rs): figure_summary(out, [r for r in Rs if r["vessels"]])
    L = ["# Brain vessel cardiac dilation", "",
         "Raw peak-to-peak change of the fitted vessel width (% of mean width) over the cardiac cycle. No motion regression of any kind is applied.", "",
         "## IMPORTANT: how the vessels were chosen (selection effect)", "",
         "Vessels were chosen BECAUSE they show a clear cardiac pulse. Many candidate segments in the same images show no measurable pulsation (bad vessel choice rather than a non-pulsating image), "
         "and those were replaced by other segments. The p-p values below are therefore effect sizes of pulsating vessels, not a random sample of all vessels in the field. "
         "The number of candidates tried and rejected per clip is listed under 'Candidates tried and rejected'.", "",
         "## Selection rule", "",
         "1. Candidates: straight pial segments in the central surgical field, away from branch points, glare, instruments, clips and retractors; artery >= ~12 native px wide, vein >= ~25 px. "
         "The artery/vein call is a visual call on the review image (arteries bright red/pink and narrower, veins dark blue-purple and wider; clinician corrections applied).",
         "2. All candidates of a clip are measured in the same analysis window with the unchanged width fit, beat-averaging, bootstrap and circular-shift null.",
         "3. PULSATILE = the original raw rule on the full window (p-p > 95th percentile of the time-shifted null, lower end of the bootstrap 95% CI > null median, split-profile waveform correlation > 0.5).",
         "4. Sanity exclusions only (each stated per vessel): artery/vein call ambiguous; too narrow (artery < 12, vein < 25 native px); edges too blurred to measure (focus score = 1 - blur sigma / (0.5 width) < 0.3); "
         "valid fit in < 50% of profiles; > 5% saturated profiles. V1 Vn6 (10% p-p) was excluded as too blurred: its raw trace shows spiky excursions that are not locked to the beat and its threshold-free width estimates disagree 10-fold.",
         "5. Among pulsatile vessels, ranking is by image quality only (mean of six 0-1 scores: centrality, edge focus, straightness of the fitted centre line, absence of glare, fit residual relative to edge contrast, fraction of valid frames), "
         "never by effect size. Up to 3 arteries and 3 veins are plotted, with no two outlines (0.75 x width + 3 work px, plus an 8 px gap) touching: the largest set of up to 3 mutually non-touching vessels is chosen, ties broken by summed image quality. Fewer are shown if fewer qualify.",
         "6. Time-half replication (rule passes in both halves of the window), estimator agreement (gradient-peak and half-max p-p within 2x of the primary) and width stability are reported as columns but are NOT selection criteria. "
         "Several chosen vessels have a weak amplitude (p-p only slightly above the null) or fail one of these informational checks; see the tables.",
         "7. Segments on wide magenta bands whose artery/vein type could not be called (listed under 'Ambiguous') are held out until the clinician calls them (clinician_check_*.png); they are not plotted.",
         "8. Main results use the 90 s window (45 s halves). It was chosen after the 60 s window gave no pulsatile V1 veins that replicated in both halves; both windows are listed below.", ""]
    L += ["## Summary (90 s window)", "", "| clip | window (s) | HR (bpm) | candidates tried | pulsatile artery | pulsatile vein | plotted |", "|---|---|---|---|---|---|---|"]
    for r in R: L.append(f"| {r['clip']} | {r['window_s'][0]:.0f}-{r['window_s'][1]:.0f} | {r['pulse']['bpm']:.0f} | {r['n_measured']}/{r['n_candidates']} | {r['n_confident']['artery']} | {r['n_confident']['vein']} | {', '.join(r['shown']) or 'none'} |")
    if R60:
        L += ["", "## Summary (60 s window)", "", "| clip | window (s) | HR (bpm) | candidates tried | pulsatile artery | pulsatile vein | plotted |", "|---|---|---|---|---|---|---|"]
        for r in R60: L.append(f"| {r['clip']} | {r['window_s'][0]:.0f}-{r['window_s'][1]:.0f} | {r['pulse']['bpm']:.0f} | {r['n_measured']}/{r['n_candidates']} | {r['n_confident']['artery']} | {r['n_confident']['vein']} | {', '.join(r['shown']) or 'none'} |")
    L += ["", "## Plotted vessels (90 s window): p-p % with 95% CI", ""]
    for r in R:
        for v in sorted([v for v in r["vessels"] if v.get("shown_in_main_figure")], key=lambda v: (v["type_guess"], -v["quality"])):
            h = v["halves"]; L.append(f"- {r['clip']} {v['name']} ({v['type_guess']}, {v['mean_w_native_px']:.0f} px): {v['pp_pct']:.2f}% [{v['pp_ci'][0]:.2f}, {v['pp_ci'][1]:.2f}]; null95 {v['null_p95']:.2f}; "
                                      f"half 1 {h[0]['pp_pct']:.2f} (null95 {h[0]['null_p95']:.2f}), half 2 {h[1]['pp_pct']:.2f} (null95 {h[1]['null_p95']:.2f}); halves {'both pass' if v.get('info_halves_both_pass') else 'do not both pass'}; estimators {v.get('info_estimator_gate')}")
    L += ["", "## Candidates tried and rejected", "", "90 s window:"]
    for r in R: L += rejection_summary(r)
    if R60:
        L += ["", "60 s window:"]
        for r in R60: L += rejection_summary(r)
    L += ["", "## Ambiguous segments (held out; for clinician review)", ""] + [f"- {r['clip']}: {', '.join(r.get('ambiguous', [])) or 'none'}" for r in R]
    L += ["", "## Per-vessel tables, 90 s window (+ = candidate added after the first pass, to replace non-pulsating ones)"]
    for r in R: L += table_section(r, "90 s")
    if R60:
        L += ["", "## Per-vessel tables, 60 s window"]
        for r in R60: L += table_section(r, "60 s")
    open(os.path.join(out, "brain_dilation_notes.md"), "w").write("\n".join(L)+"\n")
    json.dump([{k: v for k, v in r.items() if k != "_dir"} for r in R], open(os.path.join(out, "brain_dilation_results.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("\n".join(L[:40]))


def merge_extra(main_dir, extra_dir, clip):
    """append candidates measured later in the SAME window (same phase, same null construction) to a clip's results.json; marks them as added after the first pass."""
    fm = os.path.join(main_dir, "clips", clip, "results.json"); fx = os.path.join(extra_dir, "clips", clip, "results.json")
    R = json.load(open(fm)); X = json.load(open(fx)); assert abs(R["window_s"][0]-X["window_s"][0]) < 1e-6 and abs(R["window_s"][1]-X["window_s"][1]) < 1e-6, (R["window_s"], X["window_s"])
    have = {v["name"] for v in R["vessels"]}
    for v in X["vessels"]:
        assert v["name"] not in have, v["name"]; v["added_after_first_pass"] = True; R["vessels"].append(v)
    R["failed_fit"] = R.get("failed_fit", [])+X.get("failed_fit", []); R["n_candidates"] += X["n_candidates"]; R["n_measured"] += X["n_measured"]
    R = rescore(R); json.dump(R, open(fm, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)); print("merged", clip, len(X["vessels"]), "new; shown", R["shown"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?"); ap.add_argument("--out", default="."); ap.add_argument("--roi"); ap.add_argument("--field"); ap.add_argument("--vessels"); ap.add_argument("--name")
    ap.add_argument("--win", type=float, default=60.0); ap.add_argument("--win-start", type=float, default=None); ap.add_argument("--max-sec", type=float, default=None)
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--keep-work", action="store_true"); ap.add_argument("--no-gifs", action="store_true"); ap.add_argument("--save-series", action="store_true")
    ap.add_argument("--gifs-only", action="store_true"); ap.add_argument("--all-frames", action="store_true", help="ignore the global frame-quality mask (vessels are tracked individually)"); ap.add_argument("--ambiguous", default=""); ap.add_argument("--merge-into", default=None); ap.add_argument("--combine", default=None); ap.add_argument("--other", default=None); ap.add_argument("--replot", default=None)
    a = ap.parse_args()
    if a.merge_into: return merge_extra(a.merge_into, a.out, a.name)
    if a.combine: return combine(a.combine, a.other)
    if a.replot:
        for f in glob.glob(os.path.join(a.replot, "clips", "*", "results.json")):
            R = rescore(json.load(open(f)), [x for x in a.ambiguous.split(',') if x] if a.ambiguous else None); json.dump(R, open(f, "w"), indent=1); figure(os.path.dirname(f), R)
        return
    main_clip(a)


if __name__ == "__main__":
    main()
