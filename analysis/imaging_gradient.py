import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
# self-contained: per-rep imaging ΔP amplitudes are hard-coded below (from trans_gel_pressure)
S = os.environ.get("FIG_OUT", "fig_out"); os.makedirs(S, exist_ok=True)

# per-rep ΔP amplitude (o1..o4, frame order) and SNR, from the imaging pipeline
REP = {
 "rep2": dict(amp=[0.2586,0.3831,0.1156,0.0629], snr=[4.73,9.6,3.11,2.66], port="o1"),  # flex=left
 "rep1": dict(amp=[0.0672,0.0513,0.0621,0.1653], snr=[2.97,2.81,2.59,3.45], port="o4"),  # flex=right
 "rep3": dict(amp=[0.0422,0.0679,0.0606,0.0744], snr=[2.43,2.59,2.48,2.53], port="o4"),  # flex=right
}
COL = {"rep1":"#1f6feb","rep2":"#d1242f","rep3":"#2da44e"}
pos = np.array([0,1,2,3])      # rank 0=port ... 3=U-bend

fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))

# ---- orient each rep port->U-bend, normalize to port-end, pool ----
norm = {}
for r, d in REP.items():
    a = np.array(d["amp"]); sn = np.array(d["snr"])
    if d["port"] == "o4":            # organoids run U-bend->port in frame order; reverse
        a = a[::-1]; sn = sn[::-1]
    n = a / a[0]                     # normalize to the PORT organoid
    norm[r] = (n, sn)
    ax[0].plot(pos, n, "-o", color=COL[r], lw=1.6, ms=6, alpha=0.8,
               label=f"{r} (SNR {sn.min():.1f}-{sn.max():.1f})")

stack = np.array([norm[r][0] for r in REP])
wts = np.array([norm[r][1] for r in REP])           # SNR-weighted pooling
pooled = (stack*wts).sum(0)/wts.sum(0)
ax[0].plot(pos, pooled, "-o", color="k", lw=3, ms=9, label="SNR-weighted mean", zorder=5)

# sensor-implied 93/7 curve at the organoid positions (for comparison)
s_org = np.array([0.15,0.38,0.62,0.85])             # fractional path, port->U-bend
sensor = 9.26*np.exp(-np.log(9.26/1.90)*s_org); sensor = sensor/sensor[0]
ax[0].plot(pos, sensor, "--", color="0.45", lw=2.2, label="sensor 93/7 (noisy, 3 pts)")

ax[0].set_xticks(pos); ax[0].set_xticklabels(["port\n(o-near)","2","3","U-bend\n(o-far)"])
ax[0].set_ylabel("trans-gel ΔP, normalized to port organoid")
ax[0].set_title("Gradient from IMAGING (gold standard) vs the noisy sensor 93/7", fontsize=10.5)
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.2); ax[0].axhline(0, color="0.7", lw=0.5)

# ---- what the two say about the key ratio ----
img_ratio = pooled[-1]/pooled[0]           # U-bend / port, imaging
img_rep2 = norm["rep2"][0][-1]/norm["rep2"][0][0]
sen_ratio = 1.90/9.26                       # arterial U-bend / port, sensor
sen_out = 1.33/9.26                         # venous out / in
labels = ["imaging\npooled","imaging\nrep2 (clean)","sensor\n(U-bend/port)","sensor\n(out/in)"]
vals = [img_ratio, img_rep2, sen_ratio, sen_out]
cols = ["k","#d1242f","0.45","0.65"]
ax[1].bar(range(4), vals, color=cols, alpha=0.85)
for i,v in enumerate(vals): ax[1].text(i, v+0.01, f"{v*100:.0f}%", ha="center", fontsize=10)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labels, fontsize=8.5)
ax[1].set_ylabel("U-bend organoid ΔP as % of port")
ax[1].set_title("How front-loaded, really?  imaging says ~2x gentler than the sensors", fontsize=10.5)
ax[1].grid(alpha=0.2, axis="y")

fig.suptitle("The gradient should come from imaging (12 organoids, hundreds of beats), not 3 noisy sensor taps",
             y=1.0, fontsize=11.5)
fig.tight_layout(); fig.savefig(f"{S}/imaging_gradient.png", dpi=150, bbox_inches="tight")
print("pooled (port->U-bend), normalized to port:", np.round(pooled,3))
print("rep2 clean (port->U-bend):", np.round(norm['rep2'][0],3))
print(f"U-bend/port  imaging pooled={img_ratio*100:.0f}%  rep2={img_rep2*100:.0f}%  sensor={sen_ratio*100:.0f}%")
