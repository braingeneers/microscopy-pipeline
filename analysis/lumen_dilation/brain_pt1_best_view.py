#!/usr/bin/env python3
"""Pt1_V3 (best view: all four shared vessels measured, widest field): 2 arteries + 2 veins. usage: brain_pt1_best_view.py <clips_dir> <out_png>"""
import json, sys, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
D,OUT=sys.argv[1:3]; R=json.load(open(f"{D}/Pt1_V3/results.json")); img=cv2.cvtColor(cv2.imread(f"{D}/Pt1_V3/field_native.png"),cv2.COLOR_BGR2RGB)
VS=[("Ar1","Artery 1","#c0392b"),("Ar5","Artery 2","#c0392b"),("Vn5","Vein 1","#2c6fbb"),("Vn6","Vein 2","#2c6fbb")]
cx,cy=R["crop"][:2]; bx,by=R["field_origin_native"][:2]; sc=R["work_scale"]
plt.rcParams.update({"font.family":"sans-serif","font.size":9,"axes.linewidth":0.8})
fig=plt.figure(figsize=(11.5,13.5)); gs=fig.add_gridspec(4,3,width_ratios=[1.25,1.35,0.55],wspace=0.32,hspace=0.35); x5=np.arange(0,5,1/64)
for r,(nm,lab,col) in enumerate(VS):
    v=[x for x in R["vessels"] if x["name"]==nm][0]
    p0=np.array(v["p0"])/sc+[cx,cy]-[bx,by]; p1=np.array(v["p1"])/sc+[cx,cy]-[bx,by]; w=v["mean_w_native_px"]
    u=(p1-p0)/np.linalg.norm(p1-p0); n=np.array([-u[1],u[0]]); box=np.array([p0-n*1.5*w,p1-n*1.5*w,p1+n*1.5*w,p0+n*1.5*w]); c=box.mean(0)
    a=fig.add_subplot(gs[r,0]); a.imshow(img); a.set_xlim(c[0]-190,c[0]+190); a.set_ylim(c[1]+140,c[1]-140); a.axis("off")
    a.add_patch(Polygon(box,closed=True,fill=False,ec="#ffd400",lw=1.4)); a.set_title("%s (%d beats)"%(lab,v["n_beats"]),fontsize=8,loc="left",color="0.35")
    b=fig.add_subplot(gs[r,1]); nb=len(v["waveform"]); ph=(np.arange(nb)+0.5)/nb; xp=np.r_[ph-1,ph,ph+1]; o=np.argsort(xp)
    f=lambda y: np.interp(x5%1,xp[o],np.tile(np.array(y),3)[o])
    b.fill_between(x5,f(v["wave_lo"]),f(v["wave_hi"]),color=col,alpha=0.3,lw=0); b.plot(x5,f(v["waveform"]),color=col,lw=1.4); b.axhline(0,color="0.7",lw=0.5)
    b.set_xlim(0,5); b.set_xlabel("Cardiac cycles"); b.set_ylabel("Diameter change (% of mean)"); b.spines[["top","right"]].set_visible(False)
    s=fig.add_subplot(gs[r,2]); pp=v["pp_pct"]; lo,hi=v["pp_ci"]; s.errorbar([1],[pp],yerr=[[pp-lo],[hi-pp]],fmt="o",color=col,capsize=4,ms=6,lw=1.3)
    s.set_xlim(0.4,1.6); s.set_ylim(0,hi*1.25); s.set_xticks([1]); s.set_xticklabels([lab.split()[0]]); s.set_ylabel("Peak-to-peak (% of diameter)"); s.spines[["top","right"]].set_visible(False)
fig.suptitle("Pt1_V3, %.0f beats/min"%R["pulse"]["bpm"],fontsize=9,x=0.01,ha="left",color="0.35")
fig.savefig(OUT,dpi=200,bbox_inches="tight")
