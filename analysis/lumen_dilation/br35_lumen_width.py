#!/usr/bin/env python3
"""Lumen width over time from top-down fluorescence videos of the perfused bioreactor.
Per frame and per image row: fluorescence = dye channel minus the grey (brightfield) level;
edges = sub-pixel half-maximum crossings of the smoothed row profile on each side of the lumen.
Pixel size from the rib lattice (ribs along x at 6.00 mm pitch in the STL)."""
import cv2, glob, numpy as np, os, sys, json
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B=sys.argv[1]; OUT=sys.argv[2]
def load(f):
    c=cv2.VideoCapture(f); fr=[]
    while True:
        ok,im=c.read()
        if not ok: break
        fr.append(im.astype(np.float32))
    return np.array(fr)            # T,H,W,BGR
def dye(fr):
    b,g,r=fr[...,0],fr[...,1],fr[...,2]
    return (g-np.minimum(b,r)) if g.mean()>r.mean() else (r-np.minimum(b,g))
def edges(p, thr_frac=0.5):
    """p: 1D smoothed profile. Returns sub-pixel left/right half-max crossings around the main peak."""
    pk=int(np.argmax(p)); hi=np.percentile(p,98); lo=np.percentile(p,5); th=lo+thr_frac*(hi-lo)
    if hi-lo<15: return np.nan,np.nan
    i=pk
    while i>0 and p[i]>th: i-=1
    j=pk
    while j<len(p)-1 and p[j]>th: j+=1
    if i==0 or j==len(p)-1: return np.nan,np.nan
    l=i+(th-p[i])/(p[i+1]-p[i]); r=j-1+(p[j-1]-th)/(p[j-1]-p[j])
    return l,r
res={}
files=sorted(glob.glob(B+"/BR-35*"))
fig,axs=plt.subplots(len(files),4,figsize=(19,4.6*len(files)))
for n,f in enumerate(files):
    name=os.path.basename(f)[:34]; fr=load(f); D=dye(fr); T,H,W=D.shape
    grey=fr.min(-1).mean(0)                                # brightfield-ish
    # ---- pixel size from ribs: dark horizontal lines in the mean dye image inside the lumens ----
    m=D.mean(0); lumcols=m.mean(0); xs=np.where(lumcols>0.35*lumcols.max())[0]
    rowp=gaussian_filter1d(m[:,xs].mean(1),1.5)
    dark=[i for i in range(40,H-40) if rowp[i]<rowp[i-1] and rowp[i]<=rowp[i+1] and rowp[i]<0.55*np.median(rowp[rowp>0.3*rowp.max()])]
    # cluster minima
    cl=[]; 
    for i in dark:
        if cl and i-cl[-1][-1]<12: cl[-1].append(i)
        else: cl.append([i])
    ribs=np.array([np.mean(c) for c in cl])
    # rib edge lines come in pairs (top/bottom edge of each 2 mm rib); pitch of same-type edges = 6 mm
    d=np.diff(ribs); 
    pitch=np.nan
    if len(ribs)>=3:
        cand=[ribs[k+2]-ribs[k] for k in range(len(ribs)-2)]
        cand=[c for c in cand if 200<c<400]
        if cand: pitch=float(np.median(cand))
    mm=6.0/pitch if pitch==pitch else np.nan
    # ---- two lumens: split columns at the image centre between the two dye bands ----
    colp=gaussian_filter1d(m.mean(0),5); mid=int(np.argmin(colp[W//2-120:W//2+120])+W//2-120)
    out={}
    for side,(x0,x1) in (("left",(max(0,mid-320),mid-20)),("right",(mid+20,min(W,mid+320)))):
        Wd=np.full((T,H),np.nan); Cn=np.full((T,H),np.nan)
        for t in range(T):
            S=gaussian_filter1d(gaussian_filter1d(D[t,:,x0:x1],2.0,axis=1),3.0,axis=0)
            for y in range(60,H-60,2):
                l,r=edges(S[y])
                Wd[t,y]=r-l; Cn[t,y]=(l+r)/2+x0
        ok=np.isfinite(Wd).mean(0)>0.95
        # keep rows away from ribs (±14 px) and with stable detection
        for rb in ribs: ok[max(0,int(rb)-14):int(rb)+15]=False
        rows=np.where(ok)[0]
        # bands between ribs
        bands=[]; 
        if len(rows):
            brk=np.where(np.diff(rows)>6)[0]; st=0
            for b in list(brk)+[len(rows)-1]:
                seg=rows[st:b+1]; st=b+1
                if len(seg)>=10: bands.append(seg)
        out[side]=dict(Wd=Wd,Cn=Cn,bands=bands)
    # ---- control: width of the static central grey bar (plastic ridge between troughs) ----
    G=fr.min(-1); ctrl=np.full(T,np.nan)
    y0,y1=H//2-60,H//2+40
    for t in range(T):
        p=gaussian_filter1d(G[t,y0:y1,mid-90:mid+90].mean(0),2.0); l,r=edges(p); ctrl[t]=r-l
    # ---- report ----
    R=dict(pixel_mm=mm,rib_rows=[round(float(x),1) for x in ribs],frames=T,control_bar_width_px_mean=float(np.nanmean(ctrl)),control_bar_width_px_pp=float(np.nanmax(ctrl)-np.nanmin(ctrl)),control_sd_px=float(np.nanstd(ctrl)),bands=[])
    ax=axs[n]; ax[0].imshow(cv2.cvtColor((fr[0]).astype(np.uint8),cv2.COLOR_BGR2RGB)); ax[0].set_title(name,fontsize=8); ax[0].axis("off")
    cols={"left":"tab:blue","right":"tab:orange"}
    for side in ("left","right"):
        o=out[side]
        for bi,seg in enumerate(o["bands"]):
            w=np.nanmean(o["Wd"][:,seg],axis=1); c=np.nanmean(o["Cn"][:,seg],axis=1)
            # row-wise noise: split band into odd/even rows -> independent estimates
            wa=np.nanmean(o["Wd"][:,seg[::2]],axis=1); wb=np.nanmean(o["Wd"][:,seg[1::2]],axis=1)
            noise=np.nanstd((wa-wb))/2
            # detrend (slow drift over 32 frames) with a line
            tt=np.arange(T); pf=np.polyfit(tt,w,1); wd=w-np.polyval(pf,tt)
            R["bands"].append(dict(lumen=side,y_px=[int(seg[0]),int(seg[-1])],width_px=float(w.mean()),width_mm=float(w.mean()*mm) if mm==mm else None,
                 pp_px=float(w.max()-w.min()),pp_detrended_px=float(wd.max()-wd.min()),sd_detrended_px=float(wd.std()),noise_sd_px=float(noise),
                 pp_pct=float(100*(wd.max()-wd.min())/w.mean()),sd_pct=float(100*wd.std()/w.mean()),drift_pct=float(100*pf[0]*(T-1)/w.mean()),
                 centre_pp_px=float(c.max()-c.min())))
            ax[1].plot(tt,100*(w/w.mean()-1),color=cols[side],alpha=min(1.0,0.35+0.1*bi),lw=1.2)
            ax[0].plot(np.nanmean(o["Cn"][:,seg],0)-np.nanmean(o["Wd"][:,seg],0)/2,seg,color="w",lw=0.6); ax[0].plot(np.nanmean(o["Cn"][:,seg],0)+np.nanmean(o["Wd"][:,seg],0)/2,seg,color="w",lw=0.6)
        # width profile along the lumen (time mean) and its p-p
        yy=np.arange(H); wm=np.nanmean(o["Wd"],0); wpp=np.nanmax(o["Wd"],0)-np.nanmin(o["Wd"],0)
        sel=np.zeros(H,bool)
        for seg in o["bands"]: sel[seg]=True
        k=mm if mm==mm else 1
        ax[2].plot((wm*k)[sel],yy[sel],".",ms=2,color=cols[side],label=side+" lumen")
        ax[3].plot((100*wpp/wm)[sel],yy[sel],".",ms=2,color=cols[side])
    ax[1].plot(np.arange(T),100*(ctrl/np.nanmean(ctrl)-1),"k--",lw=1,label="control: static plastic bar")
    ax[1].set_xlabel("frame"); ax[1].set_ylabel("width change (%)"); ax[1].legend(fontsize=7); ax[1].set_title("band-mean lumen width vs frame (blue left, orange right)",fontsize=8); ax[1].grid(alpha=.3)
    ax[2].invert_yaxis(); ax[2].set_xlabel("lumen width (%s)"%("mm" if mm==mm else "px")); ax[2].set_ylabel("row (px)"); ax[2].legend(fontsize=7); ax[2].set_title("time-mean width along the lumen; pixel %.1f um"%(mm*1e3 if mm==mm else float('nan')),fontsize=8); ax[2].grid(alpha=.3)
    ax[3].invert_yaxis(); ax[3].set_xlabel("single-row p-p width change over 32 frames (%)"); ax[3].set_xlim(0,25); ax[3].set_title("row-wise p-p (includes edge noise)",fontsize=8); ax[3].grid(alpha=.3)
    res[os.path.basename(f)]=R
fig.tight_layout(); fig.savefig(OUT+"/br35_lumen_width.png",dpi=110)
json.dump(res,open(OUT+"/br35_lumen_width.json","w"),indent=1)
for k,R in res.items():
    print("\n==",k,"| pixel %.4f mm | ribs %s | control bar: %.1f px, p-p %.2f px, sd %.3f px"%(R["pixel_mm"],R["rib_rows"],R["control_bar_width_px_mean"],R["control_bar_width_px_pp"],R["control_sd_px"]))
    for b in R["bands"]:
        print("  %-5s rows %4d-%4d  width %6.1f px = %s mm | p-p %.2f px (detr %.2f) = %.2f%% | sd %.2f%% | noise sd %.3f px | drift %+.2f%% | centre p-p %.2f px"%(b["lumen"],b["y_px"][0],b["y_px"][1],b["width_px"],("%.2f"%b["width_mm"]) if b["width_mm"] else "?",b["pp_px"],b["pp_detrended_px"],b["pp_pct"],b["sd_pct"],b["noise_sd_px"],b["drift_pct"],b["centre_pp_px"]))
