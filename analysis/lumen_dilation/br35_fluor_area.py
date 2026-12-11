#!/usr/bin/env python3
"""Fluorescent-lumen size over time, measured on the fluorescence itself.
ROI = tight mask hugging the fluorescent column (time-mean fluorescence above half of its 98th percentile, grown by 6 px),
split into bands between the plastic ribs. Per frame: area of pixels above half-max inside the band ROI.
Two thresholds: FIXED (from the time-mean) and ADAPTIVE (half of that frame's own 98th percentile, immune to dye-brightness drift)."""
import cv2, glob, os, sys, json, numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, binary_dilation, label
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B,JS,OUT,TAG=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4]
R=json.load(open(JS)); files=[f for f in sorted(glob.glob(B+"/BR-35*")) if "2MILLIOND" not in f or "_5fps" not in f]
fig,axs=plt.subplots(2,len(files),figsize=(6.6*len(files),11))
axs=np.atleast_2d(axs).reshape(2,-1); allres={}
for n,f in enumerate(files):
    k=os.path.basename(f); c=cv2.VideoCapture(f); fr=[]
    while True:
        ok,im=c.read()
        if not ok: break
        fr.append(im.astype(np.float32))
    fr=np.array(fr); b,g,r=fr[...,0],fr[...,1],fr[...,2]
    D=(g-np.minimum(b,r)) if g.mean()>r.mean() else (r-np.minimum(b,g)); T,H,W=D.shape
    m=gaussian_filter(D.mean(0),2); mid=int(np.argmin(gaussian_filter1d(m.mean(0),5)[W//2-120:W//2+120])+W//2-120)
    S=np.array([gaussian_filter(d,1.5) for d in D])
    ribs=R[k]["rib_rows"]; pxmm=R[k]["pixel_mm"]
    rows_ok=np.ones(H,bool)
    for rb in ribs: rows_ok[max(0,int(rb)-14):int(rb)+15]=False
    rows_ok[:60]=False; rows_ok[H-60:]=False
    ax=axs[0,n]; ax.imshow(cv2.cvtColor(fr[0].astype(np.uint8),cv2.COLOR_BGR2RGB)); ax.axis("off")
    res=[]
    for side,(x0,x1),col in (("left",(max(0,mid-320),mid-20),"cyan"),("right",(mid+20,min(W,mid+320)),"yellow")):
        win=np.zeros((H,W),bool); win[:,x0:x1]=True
        thr0=0.5*np.percentile(m[win],98); core=(m>thr0)&win
        lab,nl=label(core); 
        if nl==0: continue
        sizes=np.bincount(lab.ravel()); sizes[0]=0; core=np.isin(lab,np.where(sizes>0.05*sizes.max())[0])      # keep the fluorescent column(s) only
        roi=binary_dilation(core,iterations=6)&rows_ok[:,None]
        lab2,n2=label(roi)
        ax.contour(roi.astype(float),levels=[0.5],colors=col,linewidths=0.9)
        # bands = contiguous row runs of the ROI separated by ribs
        rr=np.where(roi.any(1))[0]; brk=np.where(np.diff(rr)>1)[0]; st=0; bands=[]
        for bb in list(brk)+[len(rr)-1]:
            seg=rr[st:bb+1]; st=bb+1
            if len(seg)>=25: bands.append(seg)
        for bi,seg in enumerate(bands):
            mk=roi.copy(); mk[:seg[0]]=False; mk[seg[-1]+1:]=False
            thrf=0.5*np.percentile(m[mk],98)
            Af=np.array([(S[t][mk]>thrf).sum() for t in range(T)],float)
            Aa=np.array([(S[t][mk]>0.5*np.percentile(S[t][mk],98)).sum() for t in range(T)],float)
            # split-half: odd vs even rows inside the band
            odd=mk.copy(); odd[1::2]=False; ev=mk.copy(); ev[0::2]=False
            def rel(A): 
                x=A/A.mean()-1; return x-np.polyval(np.polyfit(np.arange(T),x,1),np.arange(T))
            Ao=np.array([(S[t][odd]>0.5*np.percentile(S[t][odd],98)).sum() for t in range(T)],float)
            Ae=np.array([(S[t][ev]>0.5*np.percentile(S[t][ev],98)).sum() for t in range(T)],float)
            ro,re=rel(Ao),rel(Ae); cc=np.corrcoef(ro,re)[0,1]; noise=np.std(ro-re)/2
            meanw=Af.mean()/len(seg)
            res.append(dict(lumen=side,rows=[int(seg[0]),int(seg[-1])],mean_width_px=float(meanw),mean_width_mm=float(meanw*pxmm),
                 area_pp_fixed_pct=float(100*np.ptp(rel(Af))),area_pp_adaptive_pct=float(100*np.ptp(rel(Aa))),sd_adaptive_pct=float(100*rel(Aa).std()),
                 half_split_corr=float(cc),noise_sd_pct=float(100*noise),dye_drift_pct=float(100*(np.polyfit(np.arange(T),S[:,mk].mean(1),1)[0]*(T-1)/S[:,mk].mean())),adaptive_series=(100*rel(Aa)).tolist()))
            y=(seg[0]+seg[-1])/2; xx=np.where(mk.any(0))[0]
            ax.text(xx.min()-4 if side=="left" else xx.max()+4,y,"%d"%(len(res)),color=col,fontsize=8,ha="right" if side=="left" else "left",va="center")
    ax.set_title("%s\nROI (outline) = fluorescent column +6 px; numbers = bands; pixel %.1f um"%(k[:40],pxmm*1e3),fontsize=8)
    ax2=axs[1,n]
    for i,rs in enumerate(res):
        ax2.plot(rs["adaptive_series"],color=("tab:cyan" if rs["lumen"]=="left" else "gold"),lw=1,alpha=0.9)
        ax2.text(T-0.5,rs["adaptive_series"][-1],str(i+1),fontsize=7,va="center")
    ax2.axhline(0,color="k",lw=.5); ax2.set_xlabel("frame"); ax2.set_ylabel("fluorescent area change, % (linear drift removed)"); ax2.grid(alpha=.3)
    good=[rs for rs in res if rs["half_split_corr"]>0.5]
    ax2.set_title("band-by-band fluorescent area vs frame\n(cyan=left lumen, yellow=right; band numbers on the right)",fontsize=8)
    allres[k]=res
    print("\n==",k,"| pixel %.1f um"%(pxmm*1e3))
    for i,rs in enumerate(res):
        print("  band %2d %-5s rows %3d-%3d mean width %.2f mm | area p-p: fixed-thr %.2f%%, adaptive %.2f%% (sd %.2f%%) | odd/even-row agreement r=%+.2f noise %.2f%% | dye drift %+.1f%%"%(i+1,rs["lumen"],rs["rows"][0],rs["rows"][1],rs["mean_width_mm"],rs["area_pp_fixed_pct"],rs["area_pp_adaptive_pct"],rs["sd_adaptive_pct"],rs["half_split_corr"],rs["noise_sd_pct"],rs["dye_drift_pct"]))
fig.tight_layout(); fig.savefig(OUT+"/br35_fluor_area_%s.png"%TAG,dpi=105)
json.dump(allres,open(OUT+"/br35_fluor_area_%s.json"%TAG,"w"))
