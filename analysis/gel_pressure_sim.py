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
  * gel-channel bore ≈ inlet-barb bore ~1.5 mm; ΔP ∝ 1/d_channel^4.
  * 3-roller peristaltic: pulse rate = 3 × rpm = f0 (~108 bpm ⇒ ~36 rpm).

First-order (Poiseuille + steady Darcy), not CFD/FEM. `strain` inverts a measured
trans-gel displacement+span into ΔP and an implied constriction bore.

    python analysis/gel_pressure_sim.py figures --out sim
    python analysis/gel_pressure_sim.py strain --disp-um 80 --span-mm 5.8 --E 3000
"""
from __future__ import annotations
import argparse, os
import numpy as np

MU = 1.0e-3          # perfusate viscosity [Pa·s]
L_PATH = 2*30e-3     # down+up leg length [m]
CHAN_SEP = 20e-3     # channel separation [m]
W_CH, H_CH = 37e-3, 30e-3   # chamber size [m]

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

def figures(out, bore=1.5e-3, Q_mean=3.0/60/1e6, Q_peak=0.08/1e6, E=3e3, f0_bpm=108.0):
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

def strain(disp_um, span_mm, E, Q_mean=3.0/60/1e6):
    """Measured differential displacement + gel span -> strain -> ΔP -> implied bore."""
    eps = (disp_um*1e-6)/(span_mm*1e-3)
    dP = eps*E
    d = bore_for_dP(dP, Q_mean)
    print(f"measured differential displacement {disp_um:.1f} µm over span {span_mm:.2f} mm")
    print(f"  -> strain {eps*100:.2f}%   -> ΔP {dP:.1f} Pa (E={E:.0f} Pa)   -> implied constriction bore {d*1e3:.2f} mm")
    return dict(strain=eps, dP_Pa=dP, bore_mm=d*1e3)

def main(argv=None):
    ap=argparse.ArgumentParser(description="Trans-gel pressure simulation.")
    sub=ap.add_subparsers(dest="cmd", required=True)
    f=sub.add_parser("figures"); f.add_argument("--out",default="sim"); f.add_argument("--bore",type=float,default=1.5e-3)
    f.add_argument("--E",type=float,default=3e3)
    s=sub.add_parser("strain"); s.add_argument("--disp-um",type=float,required=True)
    s.add_argument("--span-mm",type=float,required=True); s.add_argument("--E",type=float,default=3e3)
    a=ap.parse_args(argv)
    if a.cmd=="figures": figures(a.out,bore=a.bore,E=a.E)
    else: strain(a.disp_um,a.span_mm,a.E)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
