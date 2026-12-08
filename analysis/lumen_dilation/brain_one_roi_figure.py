#!/usr/bin/env python3
"""Single-ROI preliminary figure from a brain_vessel_dilation.py results.json: ROI image, beat-averaged diameter waveform over 5 cardiac
cycles (mean and 95 % CI), peak-to-peak dilation with 95 % CI and the null noise floor.   usage: brain_one_roi_figure.py <clip_dir> <vessel_name> <out_prefix>"""
import json, sys, os, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
cdir, vname, outp = sys.argv[1:4]
R=json.load(open(os.path.join(cdir,"results.json"))); v=[x for x in R["vessels"] if x["name"]==vname][0]
cx,cy,cw,ch=R["crop"]; bx0,by0,bw,bh=R["field_origin_native"]; sc=R["work_scale"]
img=cv2.cvtColor(cv2.imread(os.path.join(cdir,"field_native.png")),cv2.COLOR_BGR2RGB)
p0=np.array(v["p0"])/sc+[cx,cy]; p1=np.array(v["p1"])/sc+[cx,cy]; d=v["mean_w_native_px"]
u=(p1-p0)/np.linalg.norm(p1-p0); n=np.array([-u[1],u[0]]); hw=1.5*d
box=np.array([p0-n*hw,p1-n*hw,p1+n*hw,p0+n*hw]); c=(p0+p1)/2
plt.rcParams.update({"font.family":"sans-serif","font.size":9,"axes.linewidth":0.8})
fig=plt.figure(figsize=(11.5,3.8)); gs=fig.add_gridspec(1,3,width_ratios=[1.25,1.35,0.55],wspace=0.32)
ax=fig.add_subplot(gs[0]); hx,hy=190,140
ax.imshow(img,extent=[bx0,bx0+bw,by0+bh,by0]); ax.set_xlim(c[0]-hx,c[0]+hx); ax.set_ylim(c[1]+hy,c[1]-hy); ax.axis("off")
ax.add_patch(Polygon(box,closed=True,fill=False,ec="#ffd400",lw=1.4))
b=fig.add_subplot(gs[1]); nb=len(v["waveform"]); ph=(np.arange(nb)+0.5)/nb; xp=np.r_[ph-1,ph,ph+1]; o=np.argsort(xp); x5=np.arange(0,5,1/64)
f=lambda y: np.interp(x5%1,xp[o],np.tile(np.array(y),3)[o])
col="#c0392b"; b.fill_between(x5,f(v["wave_lo"]),f(v["wave_hi"]),color=col,alpha=0.3,lw=0); b.plot(x5,f(v["waveform"]),color=col,lw=1.4); b.axhline(0,color="0.7",lw=0.5)
b.set_xlim(0,5); b.set_xlabel("Cardiac cycles"); b.set_ylabel("Diameter change (% of mean)"); b.spines[["top","right"]].set_visible(False)
s=fig.add_subplot(gs[2]); pp=v["pp_pct"]; lo,hi=v["pp_ci"]
s.errorbar([1],[pp],yerr=[[pp-lo],[hi-pp]],fmt="o",color=col,capsize=4,ms=6,lw=1.3); s.plot([0.6,1.4],[v["null_p95"]]*2,"--",color="0.35",lw=1.1)
s.set_xlim(0.4,1.6); s.set_ylim(0,max(hi,v["null_p95"])*1.25); s.set_xticks([1]); s.set_xticklabels(["Artery"]); s.set_ylabel("Peak-to-peak (% of diameter)"); s.spines[["top","right"]].set_visible(False)
s.plot([],[],"--",color="0.35",label="Noise floor\n(null 95th pct)"); s.legend(frameon=False,fontsize=7,loc="upper left")
for a_,l in zip((ax,b,s),"abc"): a_.text(-0.02 if a_ is not ax else 0.0,1.04,l,transform=a_.transAxes,fontsize=13,fontweight="bold")
fig.text(0.01,0.985,"%s, vessel %s (%d beats)"%(R["clip"],vname,v["n_beats"]),fontsize=8,va="top",color="0.35")
fig.savefig(outp+".png",dpi=300,bbox_inches="tight"); fig.savefig(outp+".pdf",bbox_inches="tight")
print("%s: pp %.2f%% [%.2f,%.2f], null95 %.2f%%, diameter %.1f native px, %d beats, pulse %.0f/min"%(vname,pp,lo,hi,v["null_p95"],d,v["n_beats"],R["pulse"]["bpm"]))
