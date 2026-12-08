import cv2, json, glob, os, numpy as np, sys
from scipy.ndimage import gaussian_filter1d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
S="/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad/"
sets=[(S+"br35_box",S+"br35_work/br35_lumen_width.json","1 fps"),(S+"br35_5fps_only",S+"br35_5fps_work/br35_lumen_width.json","5 fps")]
tiles=[]
for B,J,lab in sets:
    R=json.load(open(J))
    for f in sorted(glob.glob(B+"/BR-35*")):
        k=os.path.basename(f)
        if k=="BR-35_run1_DEXTRAN-2MILLIOND_PERFUSION_T60_1X_1 MLPMIN023_5fps.avi": continue   # identical frames to the 1 fps clip
        c=cv2.VideoCapture(f); fr=[]
        while True:
            ok,im=c.read()
            if not ok: break
            fr.append(im.astype(np.float32))
        fr=np.array(fr); b,g,r=fr[...,0],fr[...,1],fr[...,2]
        D=(g-np.minimum(b,r)) if g.mean()>r.mean() else (r-np.minimum(b,g)); H,W=D.shape[1:]
        m=D.mean(0); mid=int(np.argmin(gaussian_filter1d(m.mean(0),5)[W//2-120:W//2+120])+W//2-120)
        tiles.append((k,lab,cv2.cvtColor(fr[0].astype(np.uint8),cv2.COLOR_BGR2RGB),R[k],mid,W,H))
fig,axs=plt.subplots(1,len(tiles),figsize=(5.6*len(tiles),6.4))
for ax,(k,lab,im,R,mid,W,H) in zip(axs,tiles):
    ax.imshow(im)
    for side,(x0,x1),col in (("left",(max(0,mid-320),mid-20),"tab:cyan"),("right",(mid+20,min(W,mid+320)),"yellow")):
        ax.add_patch(Rectangle((x0,60),x1-x0,H-120,fill=False,ec=col,ls="--",lw=1.2))
        for bnd in R["bands"]:
            if bnd["lumen"]!=side: continue
            y0,y1=bnd["y_px"]; ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=True,fc=col,alpha=0.18,ec=col,lw=0.8))
            ax.text(x0+4,(y0+y1)/2,"%.1f%%"%bnd["pp_pct"],color=col,fontsize=7,va="center")
    for rb in R["rib_rows"]:
        ax.axhspan(rb-14,rb+14,color="red",alpha=0.25,lw=0)
    ax.plot([mid,mid],[60,H-60],color="w",lw=0.6,ls=":")
    ax.set_title("%s (%s)\npixel %.1f um; shaded = measured bands (label: p-p width change %%); red = excluded rib rows; dashed = search window"%(k[:36],lab,R["pixel_mm"]*1e3),fontsize=7); ax.axis("off")
fig.tight_layout(); fig.savefig(S+"br35_work/br35_rois.png",dpi=110); print("ok",len(tiles))
