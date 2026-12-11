#!/usr/bin/env python3
"""Two-vessel figure per clip (ROI image, 5-cycle beat-averaged waveform with 95% CI, peak-to-peak with 95% CI). No noise floor/motion overlay.
usage: brain_best_two.py <clips_dir> <out_dir>"""
import json, sys, os, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
cd, od = sys.argv[1:3]; os.makedirs(od, exist_ok=True)
PICK={"Pt1_V1":[("Ar3","Artery"),("Ar6","Artery"),("Vn5","Vein"),("Vn4","Vein")],"Pt1_V2":[("Ar9","Artery"),("Ar4","Artery"),("Vn1","Vein"),("Vn6","Vein")],"Pt1_V3":[("Ar5","Artery"),("Ar9","Artery"),("Vn7","Vein"),("Vn2","Vein")]}
COL={"Artery":"#c0392b","Vein":"#2c6fbb"}
plt.rcParams.update({"font.family":"sans-serif","font.size":9,"axes.linewidth":0.8})
for clip,vs in PICK.items():
    d=os.path.join(cd,clip); R=json.load(open(d+"/results.json")); img=cv2.cvtColor(cv2.imread(d+"/field_native.png"),cv2.COLOR_BGR2RGB)
    cx,cy,cw,ch=R["crop"]; bx0,by0,bw,bh=R["field_origin_native"]; sc=R["work_scale"]
    fig=plt.figure(figsize=(11.5,13.5)); gs=fig.add_gridspec(4,3,width_ratios=[1.25,1.35,0.55],wspace=0.32,hspace=0.35)
    for r,(nm,typ) in enumerate(vs):
        v=[x for x in R["vessels"] if x["name"]==nm][0]; col=COL[typ]
        p0=np.array(v["p0"])/sc+[cx,cy]; p1=np.array(v["p1"])/sc+[cx,cy]; w=v["mean_w_native_px"]
        u=(p1-p0)/np.linalg.norm(p1-p0); n=np.array([-u[1],u[0]]); hw=1.5*w; c=(p0+p1)/2
        box=np.array([p0-n*hw,p1-n*hw,p1+n*hw,p0+n*hw])
        a=fig.add_subplot(gs[r,0]); a.imshow(img,extent=[bx0,bx0+bw,by0+bh,by0]); a.set_xlim(c[0]-190,c[0]+190); a.set_ylim(c[1]+140,c[1]-140); a.axis("off")
        a.add_patch(Polygon(box,closed=True,fill=False,ec="#ffd400",lw=1.4))
        b=fig.add_subplot(gs[r,1]); nb=len(v["waveform"]); ph=(np.arange(nb)+0.5)/nb; xp=np.r_[ph-1,ph,ph+1]; o=np.argsort(xp); x5=np.arange(0,5,1/64)
        f=lambda y: np.interp(x5%1,xp[o],np.tile(np.array(y),3)[o])
        b.fill_between(x5,f(v["wave_lo"]),f(v["wave_hi"]),color=col,alpha=0.3,lw=0); b.plot(x5,f(v["waveform"]),color=col,lw=1.4); b.axhline(0,color="0.7",lw=0.5)
        b.set_xlim(0,5); b.set_xlabel("Cardiac cycles"); b.set_ylabel("Diameter change (% of mean)"); b.spines[["top","right"]].set_visible(False)
        s=fig.add_subplot(gs[r,2]); pp=v["pp_pct"]; lo,hi=v["pp_ci"]
        s.errorbar([1],[pp],yerr=[[pp-lo],[hi-pp]],fmt="o",color=col,capsize=4,ms=6,lw=1.3)
        s.set_xlim(0.4,1.6); s.set_ylim(0,hi*1.25); s.set_xticks([1]); s.set_xticklabels([typ]); s.set_ylabel("Peak-to-peak (% of diameter)"); s.spines[["top","right"]].set_visible(False)
        a.set_title("%s %s (%d beats)"%(typ,nm,v["n_beats"]),fontsize=8,loc="left",color="0.35")
    fig.suptitle("%s, %.0f beats/min"%(clip,R["pulse"]["bpm"]),fontsize=9,x=0.01,ha="left",color="0.35")
    fig.savefig(os.path.join(od,"best4_%s.png"%clip),dpi=200,bbox_inches="tight"); plt.close(fig)
