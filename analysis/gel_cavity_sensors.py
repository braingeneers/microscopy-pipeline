#!/usr/bin/env python3
"""final_sensor_data.png: measured MPRLS pressure taps -- beat-averaged waveforms (SEM, SD), gradient, power spectra and
coherence of the raw traces (vibration check).  SENSOR-ESTIMATED data; nothing here is modelled.

    python analysis/gel_cavity_sensors.py --out OUTDIR
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gel_cavity_core as C
SENS = C.SENS; F0 = C.F0_PULSE
RAW = os.environ.get("SENSOR_RAW", os.path.join(os.path.dirname(C.SENSOR_CSV), "..", "..", "data", "br.csv"))
COL = {"input": "#a6a6a6", "midpoint": "#238b45", "output": "#a63603"}        # input greyed: NOT USED as an anchor (vibration/bubble contaminated, far upstream)

def raw_traces(fs=50.0, last=240.0):
    import csv
    d = np.genfromtxt(RAW, delimiter=",", names=True, usecols=(1, 2, 3, 4)); t = d["elapsed_s"]; m = t > t.max() - last; t = t[m]; tu = np.arange(t[0], t[-1], 1 / fs); X = {}
    for k, c in (("input", "pressure_mmhg_1"), ("output", "pressure_mmhg_2"), ("midpoint", "pressure_mmhg_3")):
        y = d[c][m]; ok = np.isfinite(y); X[k] = np.interp(tu, t[ok], y[ok])
    return tu, X, fs

def xspec(X, a, b, fs, nper=2048):
    """coherence and phase (phase of b minus phase of a, deg; + means b LEADS a) at f0, with a Welch-segment jackknife SD."""
    f, Pab = signal.csd(X[a], X[b], fs, nperseg=nper, noverlap=nper // 2); _, Paa = signal.welch(X[a], fs, nperseg=nper, noverlap=nper // 2); _, Pbb = signal.welch(X[b], fs, nperseg=nper, noverlap=nper // 2)
    sel = np.abs(f - F0) <= 1.5 * (f[1] - f[0]); coh = float((np.abs(Pab[sel].sum()) ** 2 / (Paa[sel].sum() * Pbb[sel].sum())).real)
    ph = float(np.degrees(np.angle(Pab[sel].sum())))
    # jackknife over time blocks
    nb = 8; L = len(X[a]) // nb; phs = []
    for i in range(nb):
        keep = np.ones(len(X[a]), bool); keep[i * L:(i + 1) * L] = False
        fj, Pj = signal.csd(X[a][keep], X[b][keep], fs, nperseg=nper, noverlap=nper // 2); s2 = np.abs(fj - F0) <= 1.5 * (fj[1] - fj[0]); phs.append(np.degrees(np.angle(Pj[s2].sum())))
    phs = np.unwrap(np.radians(phs)); sd = float(np.degrees(np.sqrt((nb - 1) / nb * ((phs - phs.mean()) ** 2).sum())))
    return coh, ph, sd

def WR(t, w=190):
    import textwrap
    return "\n".join(textwrap.fill(p, w) for p in t.split("\n"))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="."); a = ap.parse_args()
    t = SENS["time_ms"]; tu, X, fs = raw_traces()
    fig = plt.figure(figsize=(19, 10.5), facecolor="white"); gs = fig.add_gridspec(2, 3, left=0.05, right=0.985, top=0.86, bottom=0.075, wspace=0.24, hspace=0.34)
    ax = fig.add_subplot(gs[0, 0])
    for k in ("input", "midpoint", "output"):
        m, sem, sd = SENS[k + "_mean"], SENS[k + "_sem"], SENS[k + "_sd"]
        ax.fill_between(t, m - sd, m + sd, color=COL[k], alpha=0.12, lw=0); ax.fill_between(t, m - sem, m + sem, color=COL[k], alpha=0.45, lw=0); ax.plot(t, m, color=COL[k], lw=2 if k != "input" else 1.6, ls="-" if k != "input" else "--", label="%s: p-p %.2f, mean %.2f mmHg%s" % (k, np.ptp(m), m.mean(), "   [NOT USED as anchor]" if k == "input" else ""))
    ax.set_xlabel("time in cycle (ms), aligned to each tap's... pressure minimum of the input"); ax.set_xlabel("time in cycle (ms; cycles aligned to the input pressure minimum)"); ax.set_ylabel("pressure (mmHg, gauge as recorded)"); ax.legend(fontsize=8.5, loc="upper right"); ax.grid(alpha=0.3)
    ax.set_title("A  Beat averages: line mean, dark ±SEM, light ±SD", loc="left", fontsize=10.5)
    ax = fig.add_subplot(gs[0, 1]); g = SENS["gradient_mean"]
    ax.fill_between(t, g - SENS["gradient_sd"], g + SENS["gradient_sd"], color="0.6", alpha=0.18, lw=0); ax.fill_between(t, g - SENS["gradient_sem"], g + SENS["gradient_sem"], color="0.3", alpha=0.45, lw=0); ax.plot(t, g, color="0.55", lw=2, ls="--")
    ax.axhline(g.mean(), color="k", ls="--", lw=0.8); ax.set_xlabel("time in cycle (ms)"); ax.set_ylabel("input − output (mmHg)"); ax.grid(alpha=0.3)
    ax.set_title("B  Input − output (input NOT USED as anchor): mean %.2f, p-p %.2f mmHg (SD ±%.1f)" % (g.mean(), np.ptp(g), SENS["gradient_sd"].mean()), loc="left", fontsize=10.5)
    ax = fig.add_subplot(gs[0, 2]); sd0 = {}
    for k in ("input", "midpoint", "output"):
        f, P = signal.welch(X[k], fs, nperseg=2048, noverlap=1024); ax.semilogy(f, P, color=COL[k], lw=1.3, label=k + (" (not used as anchor)" if k == "input" else ""))
        hm = np.zeros_like(f, bool)
        for n in range(1, 9): hm |= np.abs(f - n * F0) < 0.06
        tot = np.trapezoid(P[f > 0.2], f[f > 0.2]); sd0[k] = (P[hm].sum() * (f[1] - f[0]) / tot, np.trapezoid(P[f > 8], f[f > 8]) / tot)
    for n in range(1, 9): ax.axvline(n * F0, color="0.5", lw=0.7, ls=":")
    ax.set_xlim(0, 25); ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("power spectral density (mmHg²/Hz)"); ax.legend(fontsize=8.5); ax.grid(alpha=0.3, which="both")
    ax.set_title("C  Raw-trace spectra (dotted: f0 harmonics)", loc="left", fontsize=10.5)
    ax = fig.add_subplot(gs[1, 0]); pairs = (("input", "midpoint"), ("input", "output"), ("midpoint", "output")); pc = ("#6a51a3", "#e6550d", "#31a354")
    for (p, q), c in zip(pairs, pc):
        f, Cxy = signal.coherence(X[p], X[q], fs, nperseg=2048, noverlap=1024); ax.plot(f, Cxy, color=c if "input" not in (p, q) else "#b5b5b5", ls="-" if "input" not in (p, q) else "--", lw=1.3, label="%s – %s" % (p, q) + (" (input: not used)" if "input" in (p, q) else ""))
    for n in range(1, 9): ax.axvline(n * F0, color="0.5", lw=0.7, ls=":")
    ax.set_xlim(0, 25); ax.set_ylim(0, 1.02); ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("magnitude-squared coherence"); ax.legend(fontsize=8.5, loc="upper right"); ax.grid(alpha=0.3)
    ax.set_title("D  Pairwise coherence (dotted: pulse harmonics)", loc="left", fontsize=10.5)
    ax = fig.add_subplot(gs[1, 1]); ax.axis("off"); res = {}
    L = ["Variance above 0.2 Hz  (pulse lines | above 8 Hz)"] + ["  %-9s %3.0f %% | %3.0f %%   raw rms %.1f mmHg" % (k, 100 * sd0[k][0], 100 * sd0[k][1], X[k].std()) for k in ("input", "midpoint", "output")]
    L += ["", "Cross-spectrum at f0 (+ = second tap LEADS first)", "  pair               coherence   phase (deg)   lead (ms)"]
    for p, q in pairs:
        c, ph, s = xspec(X, p, q, fs); res[(p, q)] = (c, ph, s); L.append("  %-8s→%-8s   %.2f      %+5.0f ± %2.0f     %+4.0f ± %2.0f" % (p[:8], q[:8], c, ph, s, ph / 360 / F0 * 1e3, s / 360 / F0 * 1e3))
    L += ["", "Only midpoint–output are coherent; output LEADS", "midpoint by ~%.0f ms: no downstream delay resolved." % (res[("midpoint", "output")][1] / 360 / F0 * 1e3),
          "Input: low coherence; roller-locked vibration", "survives beat-averaging; it is therefore NOT USED", "as an anchor (grey); shown for reference only.", "Midpoint + output are the anchors; no wave speed from lags."]
    ax.text(0.0, 1.0, "\n".join(L), va="top", family="DejaVu Sans Mono", fontsize=9, linespacing=1.4); ax.set_title("E  Vibration / coherence summary", loc="left", fontsize=10.5)
    ax = fig.add_subplot(gs[1, 2]); n = np.arange(1, 9); cc = {}
    for k in ("input", "midpoint", "output"):
        ca = np.fft.rfft(SENS[k + "_mean"]) / len(t) * 2; ax.bar(n + {"input": -0.27, "midpoint": 0, "output": 0.27}[k], np.abs(ca[1:9]), width=0.26, color=COL[k], label=k + (" (not used)" if k == "input" else ""))
    ax.set_yscale("log"); ax.set_xlabel("harmonic of f0"); ax.set_ylabel("beat-averaged amplitude (mmHg)"); ax.legend(fontsize=8.5); ax.grid(alpha=0.3, which="both"); ax.set_title("F  Harmonic content of the beat averages", loc="left", fontsize=10.5)
    fig.text(0.01, 0.985, "Pressure-sensor data (SENSOR-ESTIMATED): midpoint and output are the anchors; the input trace (grey) is NOT USED as an anchor", fontsize=16, weight="bold", va="top")
    fig.text(0.01, 0.945, WR("MPRLS taps, ~55 Hz, last 240 s, ~440 cycles; dropouts interpolated, Hampel spike removal.  Pulse rate %.1f /min (%.3f Hz, %.0f ms).  Input p-p %.1f, midpoint %.2f, output %.2f mmHg; means %.2f / %.2f / %.2f.\n"
             "Beat-to-beat SD of the input (%.1f mmHg) is as large as its mean: the SEM band is narrow only because ~440 cycles are averaged.  Vibration/bubbles suspected on the input tap (far upstream of the chamber), so it is shown greyed and excluded from every anchor and fit; midpoint and output agree with each other." %
             (F0 * 60, F0, 1e3 / F0, C.TAP_IN, C.TAP_MID, C.TAP_OUT, *[C.TAP_MEAN[k] for k in ("input", "midpoint", "output")], SENS["input_sd"].mean())), fontsize=9.4, va="top", color="0.25", linespacing=1.4)
    fig.savefig(os.path.join(a.out, "final_sensor_data.png"), dpi=100); print("wrote final_sensor_data.png"); print("\n".join(L))
if __name__ == "__main__": main()
