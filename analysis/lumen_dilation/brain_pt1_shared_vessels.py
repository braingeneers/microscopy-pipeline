#!/usr/bin/env python3
"""Pt1 is one brain seen from three camera angles: register V1/V2 onto V3 (SIFT + RANSAC homography on the field images), then plot each
vessel once with its measurement from every view in which it pulsates. usage: brain_pt1_shared_vessels.py <clips_dir> <out_png>"""
import json, sys, os, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
D, OUT = sys.argv[1:3]
VESSELS=[("Artery A",{"V1":"Ar3","V2":"Ar3","V3":"Ar1"},"V3","Ar1"),("Artery B",{"V1":"Ar10","V3":"Ar5"},"V3","Ar5"),
         ("Vein C",{"V1":"Vn3","V3":"Vn5"},"V3","Vn5"),("Vein D",{"V1":"Vn4","V3":"Vn6"},"V3","Vn6")]
COL={"V1":"#1b9e77","V2":"#d95f02","V3":"#7570b3"}
R={c:json.load(open(f"{D}/Pt1_{c}/results.json")) for c in COL}
img=cv2.cvtColor(cv2.imread(f"{D}/Pt1_V3/field_native.png"),cv2.COLOR_BGR2RGB)
def box(Rc,v):
    cx,cy=Rc["crop"][:2]; bx,by=Rc["field_origin_native"][:2]; sc=Rc["work_scale"]
    p0=np.array(v["p0"])/sc+[cx,cy]-[bx,by]; p1=np.array(v["p1"])/sc+[cx,cy]-[bx,by]; w=v["mean_w_native_px"]
    u=(p1-p0)/np.linalg.norm(p1-p0); n=np.array([-u[1],u[0]]); return np.array([p0-n*1.5*w,p1-n*1.5*w,p1+n*1.5*w,p0+n*1.5*w])
plt.rcParams.update({"font.family":"sans-serif","font.size":9,"axes.linewidth":0.8})
fig=plt.figure(figsize=(11.5,13.5)); gs=fig.add_gridspec(4,3,width_ratios=[1.25,1.35,0.7],wspace=0.32,hspace=0.35)
for r,(lab,m,rc,rn) in enumerate(VESSELS):
    vr=[x for x in R[rc]["vessels"] if x["name"]==rn][0]; bx=box(R[rc],vr); c=bx.mean(0)
    a=fig.add_subplot(gs[r,0]); a.imshow(img); a.set_xlim(c[0]-190,c[0]+190); a.set_ylim(c[1]+140,c[1]-140); a.axis("off")
    a.add_patch(Polygon(bx,closed=True,fill=False,ec="#ffd400",lw=1.4)); a.set_title(lab,fontsize=8,loc="left",color="0.35")
    b=fig.add_subplot(gs[r,1]); s=fig.add_subplot(gs[r,2]); x5=np.arange(0,5,1/64)
    for k,(clip,nm) in enumerate(m.items()):
        v=[x for x in R[clip]["vessels"] if x["name"]==nm][0]; col=COL[clip]
        nb=len(v["waveform"]); ph=(np.arange(nb)+0.5)/nb; xp=np.r_[ph-1,ph,ph+1]; o=np.argsort(xp)
        f=lambda y: np.interp(x5%1,xp[o],np.tile(np.array(y),3)[o])
        b.fill_between(x5,f(v["wave_lo"]),f(v["wave_hi"]),color=col,alpha=0.25,lw=0); b.plot(x5,f(v["waveform"]),color=col,lw=1.3,label=clip)
        lo,hi=v["pp_ci"]; s.errorbar([k],[v["pp_pct"]],yerr=[[v["pp_pct"]-lo],[hi-v["pp_pct"]]],fmt="o",color=col,capsize=4,ms=6,lw=1.3)
    b.axhline(0,color="0.7",lw=0.5); b.set_xlim(0,5); b.set_xlabel("Cardiac cycles"); b.set_ylabel("Diameter change (% of mean)"); b.spines[["top","right"]].set_visible(False)
    b.legend(frameon=False,fontsize=7,ncol=3,loc="upper right")
    s.set_xlim(-0.6,len(m)-0.4); s.set_ylim(0,None); s.set_xticks(range(len(m))); s.set_xticklabels(list(m)); s.set_ylabel("Peak-to-peak (% of diameter)"); s.spines[["top","right"]].set_visible(False)
fig.suptitle("Pt1 (one brain, three camera angles; V1 and V2 registered to V3)",fontsize=9,x=0.01,ha="left",color="0.35")
fig.savefig(OUT,dpi=200,bbox_inches="tight")
