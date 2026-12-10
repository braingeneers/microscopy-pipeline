#!/usr/bin/env python3
"""Pt1_V3 in the original combined layout: (a) field with numbered ROI boxes, (b) stacked beat-averaged waveforms (own y-axes, 5 cycles, 95% CI),
(c) peak-to-peak with 95% CI grouped Artery/Vein. 3 thin/wide arteries + fat arteries (from the separate fat_V3 run, raw rule passed) + 2 veins.  usage: brain_pt1_best_view.py <clips_dir> <out_png> [<fat_V3_dir>]"""
import json, sys, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
D,OUT=sys.argv[1:3]; R=json.load(open(f"{D}/Pt1_V3/results.json"))
if len(sys.argv)>3: R["vessels"]=R["vessels"]+json.load(open(f"{sys.argv[3]}/clips/Pt1_V3/results.json"))["vessels"]  # fat-artery run: same crop/origin/scale/window
img=cv2.cvtColor(cv2.imread(f"{D}/Pt1_V3/field_native.png"),cv2.COLOR_BGR2RGB)
VS=[("Ar2","#cb181d"),("Ar5","#7f2704"),("Ar9","#d94801"),("Fa2","#e7298a"),("Fa3","#a50f6a"),("Vn2","#08306b"),("Vn6","#4292c6")]
NA=5  # first NA entries are arteries
VS=[x for x in VS if any(v["name"]==x[0] and v["raw_detected_full"] for v in R["vessels"])]; NA=sum(x[0][:2] in ("Ar","Fa") for x in VS)  # only segments passing the raw rule are plotted
cx,cy=R["crop"][:2]; bx,by=R["field_origin_native"][:2]; sc=R["work_scale"]
plt.rcParams.update({"font.family":"sans-serif","font.size":9,"axes.linewidth":0.8})
fig=plt.figure(figsize=(11.5,1.4*len(VS))); gs=fig.add_gridspec(len(VS),3,width_ratios=[1.5,1.15,0.9],wspace=0.32,hspace=0.45)
a=fig.add_subplot(gs[:,0]); a.imshow(img); a.axis("off"); s=fig.add_subplot(gs[:,2]); x5=np.arange(0,5,1/64)
for i,(nm,col) in enumerate(VS):
    v=[x for x in R["vessels"] if x["name"]==nm][0]
    p0=np.array(v["p0"])/sc+[cx,cy]-[bx,by]; p1=np.array(v["p1"])/sc+[cx,cy]-[bx,by]; w=v["mean_w_native_px"]
    u=(p1-p0)/np.linalg.norm(p1-p0); n=np.array([-u[1],u[0]]); box=np.array([p0-n*1.5*w,p1-n*1.5*w,p1+n*1.5*w,p0+n*1.5*w])
    a.add_patch(Polygon(box,closed=True,fill=False,ec=col,lw=1.3)); c=box.mean(0)
    a.text(c[0]-12,c[1]-12,str(i+1),color=col,fontsize=11,fontweight="bold",bbox=dict(fc="w",alpha=0.7,ec="none",pad=1))
    b=fig.add_subplot(gs[i,1]); nb=len(v["waveform"]); ph=(np.arange(nb)+0.5)/nb; xp=np.r_[ph-1,ph,ph+1]; o=np.argsort(xp)
    f=lambda y: np.interp(x5%1,xp[o],np.tile(np.array(y),3)[o])
    b.fill_between(x5,f(v["wave_lo"]),f(v["wave_hi"]),color=col,alpha=0.3,lw=0); b.plot(x5,f(v["waveform"]),color=col,lw=1.4); b.axhline(0,color="0.7",lw=0.5)
    b.set_xlim(0,5); b.set_ylabel("%d  (%%)"%(i+1),color=col,fontsize=8); b.spines[["top","right"]].set_visible(False)
    if i<len(VS)-1: b.set_xticks([])
    else: b.set_xlabel("Cardiac cycles")
    xx=(0+(i-(NA-1)/2)*0.14) if i<NA else (1+(i-NA-0.5)*0.14); lo,hi=v["pp_ci"]; pp=v["pp_pct"]
    s.errorbar([xx],[pp],yerr=[[pp-lo],[hi-pp]],fmt="o",color=col,capsize=3,ms=6,lw=1.3); s.text(xx,hi+0.08,str(i+1),color=col,ha="center",fontsize=8)
s.set_xlim(-0.6,1.6); s.set_ylim(0,None); s.set_xticks([0,1]); s.set_xticklabels(["Artery","Vein"]); s.set_ylabel("Peak-to-peak dilation (% of diameter)"); s.spines[["top","right"]].set_visible(False)
for ax,l in ((a,"a"),(fig.axes[2],"b"),(s,"c")): ax.text(0.0,1.04,l,transform=ax.transAxes,fontsize=13,fontweight="bold")
fig.text(0.01,0.01,"Pt1_V3",fontsize=8,color="0.35")
fig.savefig(OUT,dpi=250,bbox_inches="tight")
