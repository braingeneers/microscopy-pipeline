#!/usr/bin/env python3
"""First-order trans-gel pressure model for the two-channel U-bend bioreactor.

Perfusate runs down one leg, U-turns, and back up the other. Hagen-Poiseuille
gives a pressure that falls linearly along each leg, so the pressure DIFFERENCE
between the two legs — the trans-gel ΔP across the organoid row — is maximal at
the port end and zero at the U-bend. The gel pressure field solves 2D Darcy
(Laplace) with the channels as Dirichlet boundaries. 5% GelMA (E≈3 kPa) converts
ΔP into strain, the bridge to the imaged displacement.

Mechanism note: the trans-gel ΔP is set by the resistance of the GEL CHANNELS
(the legs) carrying a pump-fixed flow Q — NOT by the inlet barb. The pump is a
flow source, so the inlet constriction only raises the pump-side pressure; the
between-leg difference comes from the distributed leg resistance (∝ 1/d_channel^4).
In this device the gel-channel bore equals the inlet-barb bore (~1.5 mm), so d is
numerically the barb value, but it is the channel, not the barb, that drives ΔP.

Key facts (device STL + pump):
  * chamber ≈ 37 mm wide × 30 mm long; channels ≈ 20 mm apart; U-bend at far end.
  * gel-channel bore ≈ 1.8 mm (measured through the GelMA); ΔP ∝ 1/d_channel^4.
  * 3-roller peristaltic: pulse rate = 3 × rpm = f0 (~108 bpm ⇒ ~36 rpm).

First-order (Poiseuille + steady Darcy), not CFD/FEM. `strain` inverts a measured
trans-gel displacement+span into ΔP and an implied constriction bore.

SENSOR-ANCHORED UPDATE (3 in-line pressure taps + leakage check):
  Three pressure taps measured the real pulse (peak-to-peak): arterial/port 9.26 mmHg,
  near the U-bend 1.90, venous/port 1.33; trans-gel ΔP at the port = 1.22 mmHg mean,
  8.87 mmHg p2p. Two things the first-order model above gets wrong and this update fixes:
   (1) MAGNITUDE: open-channel Poiseuille at the 1.8 mm lumen is ~10x low; the effective
       hydraulic bore from the measured mean gradient is ~0.93 mm (gel Darcy + inlet barb
       + fittings). The DC gradient is anchored to 1.22 mmHg.
   (2) MECHANISM of the front-loaded, strongly-damped PULSE (93% of the amplitude drop is
       in the arterial leg): it is NOT resistive leakage through the GelMA. Bulk Darcy
       through-flow into 5% GelMA (k~5e-16 m^2) is ~1e-4 of the main flow -- negligible.
       The pulse amplitude bleeds into the COMPLIANCE of the soft gel + tubing (a
       Windkessel): the gel stores the pulse elastically (and that elastic deformation is
       exactly the imaged displacement). So the DC profile is linear (Poiseuille) while the
       AC/pulse profile front-loads along the arterial leg. Drive is the 3-roller pulse at
       ~1.68 Hz (3 x 0.56 Hz rotor), NOT 0.56 Hz.
  GRADIENT SHAPE comes from IMAGING, not the sensors: the imaging measures trans-gel ΔP at
  4 organoids x 3 reps (per-cycle averaged over hundreds of beats), so it is the gold
  standard for the spatial profile. It shows the gradient is real but ~2x GENTLER than the
  noisy 3-tap "93/7" and differently shaped (the peak is the 2nd organoid from the port, a
  hump the 2 arterial taps cannot resolve); the U-bend organoid keeps ~24-40% of the port,
  not ~7-14%. `compartments` draws the per-organoid trans-gel ΔP with the IMAGING shape and
  the sensor port ΔP only as the absolute SCALE anchor (sensors demoted to one noisy
  number). `calibrate` converts imaged per-organoid displacement to absolute mmHg via that
  same anchor.

    python analysis/gel_pressure_sim.py figures --out sim
    python analysis/gel_pressure_sim.py compartments --out sim
    python analysis/gel_pressure_sim.py calibrate --amps 0.259,0.383,0.116,0.063
    python analysis/gel_pressure_sim.py strain --disp-um 80 --span-mm 5.8 --E 3000
"""
from __future__ import annotations
import argparse, os
import numpy as np

MU = 1.0e-3          # perfusate viscosity [Pa·s]
L_PATH = 2*30e-3     # down+up leg length [m]
CHAN_SEP = 20e-3     # channel separation [m]
W_CH, H_CH = 37e-3, 30e-3   # chamber size [m]

# --- measured in-line pressure taps (pulse peak-to-peak, mmHg) + derived ---
MMHG = 133.322
TAP_IN, TAP_MID, TAP_OUT = 9.26, 1.90, 1.33   # arterial/port, near U-bend, venous/port
GRAD_MEAN_MMHG, GRAD_P2P_MMHG = 1.22, 8.87    # trans-gel ΔP at the port end (ABSOLUTE anchor)
F0_PULSE = 1.68                               # 3-roller pulse freq [Hz] (3 x 0.56 rotor)

# GRADIENT SHAPE comes from IMAGING (gold standard: 4 organoids x 3 reps, per-cycle
# averaged over hundreds of beats), NOT from the 3 noisy sensor taps. Per-organoid
# trans-gel ΔP amplitude, oriented port->U-bend, normalized to the port organoid:
IMG_REP2  = (1.000, 1.481, 0.447, 0.243)      # clean rep (SNR up to 9.6) -- primary shape
IMG_POOL  = (1.000, 1.173, 0.544, 0.401)      # SNR-weighted over 3 reps -- band edge
# The imaging shows the peak is the 2nd organoid from the port (a hump), and the U-bend
# organoid keeps ~24-40% of the port value -- gentler than the sensors' monotonic "93/7".

def loop_drop(d, Q):
    """Full port-to-port pressure drop = trans-gel ΔP at the port end [Pa]."""
    return 128*MU*L_PATH*Q/(np.pi*d**4)

def bore_for_dP(dP, Q):
    """Invert loop_drop: constriction bore [m] that yields trans-gel ΔP [Pa]."""
    return (128*MU*L_PATH*Q/(np.pi*dP))**0.25

def darcy_field(dP_max, nx=150, ny=130):
    import scipy.sparse as sp, scipy.sparse.linalg as spla
    x = np.linspace(-W_CH/2, W_CH/2, nx); y = np.linspace(-H_CH/2, H_CH/2, ny)
    gel = (x[None,:]/(W_CH/2))**2 + (y[:,None]/(H_CH/2))**2 <= 1.0
    cxL = int(np.argmin(np.abs(x+CHAN_SEP/2))); cxR = int(np.argmin(np.abs(x-CHAN_SEP/2)))
    yn = (y+H_CH/2)/H_CH
    P1 = dP_max*(0.5+0.5*yn); P2 = dP_max*0.5*(1-yn)   # ΔP = P1-P2 = dP_max*yn
    idx = -np.ones((ny,nx), int); k=0
    for j in range(ny):
        for i in range(nx):
            if gel[j,i] and i not in (cxL,cxR): idx[j,i]=k; k+=1
    A=sp.lil_matrix((k,k)); b=np.zeros(k)
    for j in range(ny):
        for i in range(nx):
            if idx[j,i]<0: continue
            m=idx[j,i]; diag=0
            for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
                ii,jj=i+di,j+dj
                if 0<=ii<nx and 0<=jj<ny and gel[jj,ii]:
                    diag+=1
                    if ii==cxL: b[m]-=P1[j]
                    elif ii==cxR: b[m]-=P2[j]
                    elif idx[jj,ii]>=0: A[m,idx[jj,ii]]=1
            A[m,m]=-max(diag,1)
    P=spla.spsolve(A.tocsr(), b); field=np.full((ny,nx), np.nan)
    for j in range(ny):
        for i in range(nx):
            if idx[j,i]>=0: field[j,i]=P[idx[j,i]]
            elif gel[j,i] and i==cxL: field[j,i]=P1[j]
            elif gel[j,i] and i==cxR: field[j,i]=P2[j]
    return x*1e3, y*1e3, field

def model_pulse(n=100, systole=0.18, width=0.10):
    """Representative pump systolic pulse over one cycle, zero-mean."""
    ph = np.linspace(0,1,n,endpoint=False)
    w = np.exp(-((ph-systole)/width)**2)
    return w - w.mean()

def figures(out, bore=1.8e-3, Q_mean=3.0/60/1e6, Q_peak=0.08/1e6, E=3e3, f0_bpm=108.0):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    os.makedirs(out, exist_ok=True)
    xx,yy,field = darcy_field(loop_drop(bore,Q_mean))
    bores=np.linspace(0.8e-3,2.5e-3,100); pick=[1.0e-3,1.25e-3,1.5e-3,2.0e-3]; pos=np.linspace(0,1,50)
    w=model_pulse(); NC=3; wt=np.tile(w,NC); tt=np.linspace(0,NC,len(wt)); dPmax=loop_drop(bore,Q_mean)
    fig=plt.figure(figsize=(13.5,8.6)); gs=GridSpec(2,2,figure=fig,hspace=0.33,wspace=0.26)
    ax=fig.add_subplot(gs[0,0]); im=ax.imshow(field,extent=[xx.min(),xx.max(),yy.min(),yy.max()],
        origin="lower",cmap="RdBu_r",aspect="equal"); ax.set_title("a  Gel pressure field (Pa)",loc="left")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)  port↑ / U-bend↓"); fig.colorbar(im,ax=ax,fraction=0.046)
    axb=fig.add_subplot(gs[0,1]); axb.plot(bores*1e3,loop_drop(bores,Q_mean),lw=2.5,color="#6f42c1")
    for d in pick: axb.plot(d*1e3,loop_drop(d,Q_mean),"o",color="#6f42c1")
    axb.set_xlabel("constriction bore (mm)"); axb.set_ylabel("ΔP at port (Pa)")
    axb.set_title("b  Magnitude vs bore (∝1/d⁴)",loc="left"); axb.grid(alpha=.2)
    axc=fig.add_subplot(gs[1,0]); im2=axc.imshow(dPmax*np.outer(pos,wt),aspect="auto",origin="lower",
        cmap="RdBu_r",extent=[0,NC,0,1],vmin=-dPmax,vmax=dPmax)
    axc.set_xlabel("perfusion cycles"); axc.set_ylabel("position (U-bend→port)")
    axc.set_title("c  Gradient vs time",loc="left"); fig.colorbar(im2,ax=axc,fraction=0.046,label="ΔP (Pa)")
    axd=fig.add_subplot(gs[1,1])
    for p,l,c in zip([0.85,0.65,0.4,0.15],["o1","o2","o3","o4"],["#d1242f","#e8590c","#1f6feb","#2da44e"]):
        axd.plot(tt,dPmax*p*wt,lw=1.8,color=c,label=l)
    axd.set_xlabel("perfusion cycles"); axd.set_ylabel("ΔP (Pa)"); axd.set_title("d  ΔP(t) by position",loc="left")
    axd.legend(fontsize=8); axd.grid(alpha=.2)
    fig.suptitle(f"Trans-gel pressure — two-channel U-bend, 5% GelMA (bore {bore*1e3:.2f} mm, ΔP_max≈{dPmax:.0f} Pa)",y=.98)
    fig.savefig(f"{out}/gel_pressure_sim.png",dpi=150,bbox_inches="tight")
    print(f"wrote {out}/gel_pressure_sim.png")
    print("bore[mm]  ΔP_mean[Pa]  ΔP_peak[Pa]  strain%")
    for d in pick:
        dpm=loop_drop(d,Q_mean); print(f"  {d*1e3:4.2f}   {dpm:8.1f}   {loop_drop(d,Q_peak):8.1f}   {100*dpm/E:5.2f}")

def ubend(out, bore=1.8e-3, L_ub=5e-3, Q_mean=3.0/60/1e6):
    """Sweep a U-bend restriction bore to flatten the trans-gel ΔP gradient.

    The open U-bend gives ΔP(s) ∝ s (0 at the U-bend, max at the port), a ~140%
    spread across the organoid row. A restriction at the U-bend adds a uniform
    pedestal (series resistance carrying the same pump flow), lifting every
    organoid's ΔP by the same amount so the fractional spread shrinks. The gel
    channel bore is `bore`; the restriction length is `L_ub`.
    """
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    Rleg = lambda d, L: 128*MU*L*Q_mean/(np.pi*d**4)
    slope = 2*Rleg(bore, 30e-3)            # open-U-bend port ΔP (no pedestal)
    s_org = np.array([0.15, 0.38, 0.62, 0.85])   # 4 organoids, U-bend->port
    ped_of = lambda d: Rleg(d, L_ub)       # pedestal from a U-bend restriction
    dP = lambda s, ped: ped + slope*s
    bores = np.linspace(0.40e-3, bore, 300); peds = ped_of(bores)
    dPo = dP(s_org[None,:], peds[:,None])
    nonunif = 100*(dPo.max(1)-dPo.min(1))/dPo.mean(1); peak = dPo.max(1)
    bore_at = lambda t: (lambda i:(bores[i],peds[i],peak[i]))(int(np.argmin(np.abs(nonunif-t))))
    b20,p20,pk20 = bore_at(20); b10,p10,pk10 = bore_at(10)
    fig,ax = plt.subplots(1,3,figsize=(15,4.6)); ss=np.linspace(0,1,50)
    for d,lab in [(None,"none (open U-bend)"),(b20,f"{b20*1e3:.2f} mm (±20%)"),(b10,f"{b10*1e3:.2f} mm (±10%)")]:
        pe = 0 if d is None else ped_of(d); ax[0].plot(ss,dP(ss,pe),lw=2,label=lab)
    ax[0].plot(s_org,[0]*4,"k|",ms=12)
    ax[0].set_xlabel("position (0=U-bend, 1=port)"); ax[0].set_ylabel("trans-gel ΔP (Pa)")
    ax[0].set_title("a  Flattening as the U-bend bore shrinks"); ax[0].legend(fontsize=8,title="U-bend bore"); ax[0].grid(alpha=.2)
    ax[1].plot(bores*1e3,nonunif,lw=2.5,color="#6f42c1")
    for t,b,c in [(20,b20,"#e8590c"),(10,b10,"#d1242f")]:
        ax[1].axhline(t,color=c,ls=":",lw=1); ax[1].axvline(b*1e3,color=c,ls=":",lw=1)
        ax[1].annotate(f"{t}% @ {b*1e3:.2f} mm",(b*1e3,t),textcoords="offset points",xytext=(6,6),color=c,fontsize=8)
    ax[1].set_xlabel("U-bend restriction bore (mm)"); ax[1].set_ylabel("ΔP non-uniformity (%)")
    ax[1].set_title("b  Uniformity vs U-bend bore"); ax[1].set_ylim(0,150); ax[1].grid(alpha=.2)
    ax[2].plot(bores*1e3,peak,lw=2.5,color="#1f6feb",label="peak ΔP (port organoid)")
    ax[2].plot(bores*1e3,peds,lw=2,color="0.5",ls="--",label="pedestal = extra pump load")
    for b,c in [(b20,"#e8590c"),(b10,"#d1242f")]: ax[2].axvline(b*1e3,color=c,ls=":",lw=1)
    ax[2].set_xlabel("U-bend restriction bore (mm)"); ax[2].set_ylabel("pressure (Pa)")
    ax[2].set_title("c  Cost: ΔP & pump load rise as you flatten"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.2)
    fig.suptitle(f"Evening the trans-gel ΔP with a U-bend restriction (gel bore {bore*1e3:.1f} mm, restriction {L_ub*1e3:.0f} mm, open gradient 0→{slope:.0f} Pa)",y=1.0,fontsize=12)
    fig.tight_layout(); fig.savefig(f"{out}/ubend_sweep.png",dpi=150,bbox_inches="tight")
    print(f"wrote {out}/ubend_sweep.png")
    print(f"open U-bend (bore {bore*1e3:.1f} mm): port ΔP {slope:.1f} Pa, non-uniformity {nonunif[-1]:.0f}%")
    print(f"±20% uniformity: U-bend bore {b20*1e3:.2f} mm, pedestal {p20:.0f} Pa, peak ΔP {pk20:.0f} Pa ({pk20/133.322:.2f} mmHg)")
    print(f"±10% uniformity: U-bend bore {b10*1e3:.2f} mm, pedestal {p10:.0f} Pa, peak ΔP {pk10:.0f} Pa ({pk10/133.322:.2f} mmHg)")

def strain(disp_um, span_mm, E, Q_mean=3.0/60/1e6):
    """Measured differential displacement + gel span -> strain -> ΔP -> implied bore."""
    eps = (disp_um*1e-6)/(span_mm*1e-3)
    dP = eps*E
    d = bore_for_dP(dP, Q_mean)
    print(f"measured differential displacement {disp_um:.1f} µm over span {span_mm:.2f} mm")
    print(f"  -> strain {eps*100:.2f}%   -> ΔP {dP:.1f} Pa (E={E:.0f} Pa)   -> implied constriction bore {d*1e3:.2f} mm")
    return dict(strain=eps, dP_Pa=dP, bore_mm=d*1e3)

def compartments(out, port_anchor=GRAD_P2P_MMHG):
    """Per-organoid trans-gel ΔP, with the gradient SHAPE from imaging (gold standard) and
    the absolute SCALE from the sensor port ΔP. Corrected analog of a lumen-only CFD's
    compartment-pressure figure. Primary curve = clean rep2; band = rep2..SNR-pooled.
    Mechanism is gel+tubing compliance (Windkessel), not gel leakage; drive ~1.68 Hz."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    os.makedirs(out, exist_ok=True)
    WN = ["o1\n(port)","o2","o3","o4\n(U-bend)"]; WC = ["#d1242f","#e8590c","#1f6feb","#2da44e"]
    xw = np.arange(4)
    # imaging shape -> absolute mmHg via the port organoid = sensor port ΔP
    amp_rep2 = np.array(IMG_REP2)*port_anchor
    amp_pool = np.array(IMG_POOL)*port_anchor
    amp_lo = np.minimum(amp_rep2, amp_pool); amp_hi = np.maximum(amp_rep2, amp_pool)
    mean_w = amp_rep2*(GRAD_MEAN_MMHG/GRAD_P2P_MMHG)     # mean ΔP tracks amplitude shape
    # sensor's (wrong) monotonic exp through the 2 arterial taps, at organoid positions
    s_org = np.array([0.15,0.38,0.62,0.85])
    sensor = TAP_IN*np.exp(-np.log(TAP_IN/TAP_MID)*s_org)
    ph = np.linspace(0,1,240,endpoint=False); t = ph/F0_PULSE
    pulse = np.exp(-((ph-0.30)/0.12)**2) - 0.25*np.exp(-((ph-0.55)/0.18)**2)
    pulse = pulse-pulse.mean(); pulse = pulse/(pulse.max()-pulse.min())
    W = lambda amp, mean=0.0: mean+amp*pulse

    fig = plt.figure(figsize=(14,4.8)); gs = GridSpec(1,3,figure=fig,wspace=0.30)
    # (a) per-organoid trans-gel ΔP waveforms, imaging shape + sensor scale, pooled band
    axa = fig.add_subplot(gs[0,0])
    axa.plot(t, W(GRAD_P2P_MMHG, GRAD_MEAN_MMHG), "k--", lw=2.2, label="port anchor (sensor)")
    for j in range(4):
        axa.plot(t, W(amp_rep2[j], mean_w[j]), color=WC[j], lw=1.9, label=WN[j].replace("\n"," "))
        axa.fill_between(t, W(amp_lo[j], mean_w[j]), W(amp_hi[j], mean_w[j]), color=WC[j], alpha=0.15)
    axa.axhline(0, color="0.6", lw=0.6)
    axa.set_title("a  Per-organoid trans-gel ΔP(t)\n(imaging shape, sensor scale)", loc="left", fontsize=9.5)
    axa.set_xlabel("time (s)"); axa.set_ylabel("ΔP (mmHg)"); axa.legend(fontsize=7, ncol=2); axa.grid(alpha=0.2)
    # (b) per-organoid ΔP p2p: imaging vs the sensor's monotonic assumption
    axb = fig.add_subplot(gs[0,1])
    axb.bar(xw, amp_rep2, color=WC, alpha=0.85, label="imaging (rep2)")
    for j in range(4):
        axb.errorbar(xw[j], amp_rep2[j], yerr=[[max(0,amp_rep2[j]-amp_lo[j])],[max(0,amp_hi[j]-amp_rep2[j])]],
                     fmt="none", ecolor="k", capsize=3, lw=1)
    axb.plot(xw, sensor, "o--", color="0.4", lw=2, ms=7, label="sensor 93/7 (monotonic)")
    axb.set_xticks(xw); axb.set_xticklabels(WN, fontsize=8); axb.set_ylabel("ΔP pulse p2p (mmHg)")
    axb.set_title("b  Gradient: imaging (hump) vs sensor (monotonic)", loc="left", fontsize=9.5)
    axb.legend(fontsize=8); axb.grid(alpha=0.2, axis="y")
    # (c) front-loading summary: U-bend organoid as % of port
    axc = fig.add_subplot(gs[0,2])
    vals = [IMG_REP2[3]/IMG_REP2[0], IMG_POOL[3]/IMG_POOL[0], TAP_MID/TAP_IN, TAP_OUT/TAP_IN]
    labs = ["imaging\nrep2","imaging\npooled","sensor\nU-bend/in","sensor\nout/in"]
    axc.bar(range(4), vals, color=["#d1242f","k","0.45","0.65"], alpha=0.85)
    for i,v in enumerate(vals): axc.text(i, v+0.01, f"{v*100:.0f}%", ha="center", fontsize=9)
    axc.set_xticks(range(4)); axc.set_xticklabels(labs, fontsize=8)
    axc.set_ylabel("U-bend organoid ΔP / port"); axc.set_ylim(0,0.5)
    axc.set_title("c  How front-loaded, really\n(imaging ~2x gentler)", loc="left", fontsize=9.5); axc.grid(alpha=0.2, axis="y")
    fig.suptitle("Trans-gel compartment ΔP — gradient from IMAGING (gold standard), scale from the sensor port tap; "
                 "compliance Windkessel, pulse %.2f Hz" % F0_PULSE, y=1.02, fontsize=10.5)
    fig.savefig(f"{out}/compartments.png", dpi=150, bbox_inches="tight")
    print(f"wrote {out}/compartments.png")
    print("per-organoid ΔP p2p (mmHg), imaging rep2 shape x sensor scale:", np.round(amp_rep2,2))
    print("  pooled-band edge:", np.round(amp_pool,2))
    print("U-bend/port: imaging rep2 %.0f%%  pooled %.0f%%  (sensor said %.0f%%)" %
          (100*IMG_REP2[3]/IMG_REP2[0], 100*IMG_POOL[3]/IMG_POOL[0], 100*TAP_MID/TAP_IN))

def calibrate(amps, anchor_p2p=GRAD_P2P_MMHG):
    """B: convert imaged per-organoid displacement amplitudes (arbitrary units, near-port
    organoid first) to absolute trans-gel ΔP in mmHg, using the measured port ΔP as the
    anchor -- no reliance on the uncertain GelMA modulus."""
    a = np.asarray(amps, float); scale = anchor_p2p/a.max()
    mmhg = a*scale
    print(f"anchor: imaged max amplitude = port ΔP = {anchor_p2p:.2f} mmHg p2p")
    print("organoid :  imaged(arb)   ->   absolute ΔP")
    for i,(ai,mi) in enumerate(zip(a,mmhg),1):
        print(f"  o{i}: {ai:8.3f}  ->  {mi:6.2f} mmHg p2p  ({mi*MMHG:6.0f} Pa)")
    return dict(scale=scale, mmHg=mmhg.tolist())

def main(argv=None):
    ap=argparse.ArgumentParser(description="Trans-gel pressure simulation.")
    sub=ap.add_subparsers(dest="cmd", required=True)
    f=sub.add_parser("figures"); f.add_argument("--out",default="sim"); f.add_argument("--bore",type=float,default=1.8e-3)
    f.add_argument("--E",type=float,default=3e3)
    s=sub.add_parser("strain"); s.add_argument("--disp-um",type=float,required=True)
    s.add_argument("--span-mm",type=float,required=True); s.add_argument("--E",type=float,default=3e3)
    u=sub.add_parser("ubend"); u.add_argument("--out",default="sim")
    u.add_argument("--bore",type=float,default=1.8e-3); u.add_argument("--L-ub",type=float,default=5e-3)
    cp=sub.add_parser("compartments"); cp.add_argument("--out",default="sim")
    cal=sub.add_parser("calibrate"); cal.add_argument("--amps",required=True,
        help="imaged per-organoid displacement amplitudes (arb), near-port first, comma-separated")
    cal.add_argument("--anchor",type=float,default=GRAD_P2P_MMHG,help="port ΔP p2p in mmHg")
    a=ap.parse_args(argv)
    if a.cmd=="figures": figures(a.out,bore=a.bore,E=a.E)
    elif a.cmd=="ubend": ubend(a.out,bore=a.bore,L_ub=a.L_ub)
    elif a.cmd=="compartments": compartments(a.out)
    elif a.cmd=="calibrate": calibrate([float(x) for x in a.amps.split(",")], anchor_p2p=a.anchor)
    else: strain(a.disp_um,a.span_mm,a.E)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
