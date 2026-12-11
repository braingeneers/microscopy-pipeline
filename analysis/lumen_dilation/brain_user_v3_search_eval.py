#!/usr/bin/python3 -I
"""Evaluate the neighbouring candidate segments of the Pt1_V3 user marks (measured in one run by brain_confident.py).
usage: brain_user_v3_search_eval.py <search_dir> <user_V3_dir> -> writes <search_dir>/search_table.csv/.json
Per candidate: raw rule, halves, focus, colour, width, plus two checks done on the field image: visible width (FWHM of the green-channel dip across the segment, median over the segment)
and artery-coloured pixel fraction inside the +-1.5 w box (vein candidates) / vein-coloured fraction in the box (artery candidates)."""
import json, sys, csv, numpy as np, cv2
D, U = sys.argv[1:3]
R = json.load(open(f"{D}/clips/Pt1_V3/results.json")); C = {("Vn" if c["type"] == "vein" else "Ar")+c["name"]: c for c in json.load(open(f"{D}/cand.json"))}
img = cv2.cvtColor(cv2.imread(f"{D}/clips/Pt1_V3/field_native.png"), cv2.COLOR_BGR2RGB).astype(float)
H, W = img.shape[:2]
def sample(p0, p1, hw, step=1.0):
    u = (p1-p0)/np.linalg.norm(p1-p0); n = np.array([-u[1], u[0]]); L = np.linalg.norm(p1-p0)
    ts = np.arange(0, L, 4.0); ss = np.arange(-hw, hw+1, step)
    X = p0[0]+np.outer(ts, u[0])+np.outer(np.ones_like(ts), ss*n[0])*1; Y = p0[1]+np.outer(ts, u[1])+np.outer(np.ones_like(ts), ss*n[1])
    X = np.clip(X, 0, W-1); Y = np.clip(Y, 0, H-1)
    return cv2.remap(img, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR), ss
def visible_width(p0, p1):
    s, ss = sample(p0, p1, 90); g = s[..., 1]; ws = []
    for row in g:
        row = cv2.GaussianBlur(row.reshape(1, -1), (0, 0), 2).ravel(); i = np.argmin(row[60:-60])+60
        base = np.percentile(np.r_[row[:25], row[-25:]], 50); d = base-row[i]
        if d < 8: continue
        h = row[i]+d/2; a = i
        while a > 0 and row[a] < h: a -= 1
        b = i
        while b < len(row)-1 and row[b] < h: b += 1
        ws.append(b-a)
    return float(np.median(ws)) if ws else np.nan
def box_colour(p0, p1, w, typ):
    s, _ = sample(p0, p1, 1.5*w); r, g, b = s[..., 0], s[..., 1], s[..., 2]
    art = (r > 150) & (r-g > 90) & (b/np.maximum(r, 1) < 0.78)           # bright red / pink-red pixels
    vein = (b/np.maximum(r, 1) > 1.0) & (r < 140)                          # dark bluish pixels
    return float(art.mean()), float(vein.mean())
rows = []
for v in R["vessels"]:
    c = C[v["name"]]; p0 = np.array(c["p0"]); p1 = np.array(c["p1"]); w = v["mean_w_native_px"]; typ = v["type_guess"]
    vw = visible_width(p0, p1); af, vf = box_colour(p0, p1, w, typ); h = v["halves"]
    rows.append(dict(name=v["name"], parent=c["parent"], centre=[round(x) for x in c["centre"]], type=typ, width_px=round(w, 1), visible_width_px=round(vw, 1), pp_pct=round(v["pp_pct"], 2), ci=[round(x, 2) for x in v["pp_ci"]],
                     null95=round(v["null_p95"], 2), raw=bool(v["raw_detected_full"]), h1=bool(h[0]["detected"]), h2=bool(h[1]["detected"]), half_r=round(v["half_waveform_corr"], 2), halves=bool(v["info_halves_both_pass"]),
                     focus=round(v["quality_components"]["focus"], 2), bor=round(v["colour"]["b_over_r"], 2), artery_px_frac=round(af, 3), vein_px_frac=round(vf, 3), fail=v["fail_reasons"], ok_fraction=round(v["ok_fraction"], 2), glare=round(v["glare_fraction"], 3)))
json.dump(rows, open(f"{D}/search_table.json", "w"), indent=1)
for r in rows: print(f"{r['name']:9s} {r['centre']} w={r['width_px']:5.1f} vis={r['visible_width_px']:5.1f} pp={r['pp_pct']:5.2f} {r['ci']} n95={r['null95']:.2f} raw={r['raw']} h={r['h1']},{r['h2']} r={r['half_r']} foc={r['focus']} B/R={r['bor']} artpx={r['artery_px_frac']} veinpx={r['vein_px_frac']} | {'; '.join(r['fail'])}")
