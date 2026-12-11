import cv2, os, json, sys, numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label, uniform_filter1d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image
S="/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad/"
f=S+"br35_5fps_only/BR-35_run1_DEXTRAN-70KD_T60_1X_1MLPMINX021_5fps.avi"; FPS=5.0; FC=0.1535
J=json.load(open(S+"br35_5fps_work/br35_lumen_width.json")); key=[k for k in J if "70KD" in k][0]; ribs=J[key]["rib_rows"]
c=cv2.VideoCapture(f); fr=[]
while True:
    ok,im=c.read()
    if not ok: break
    fr.append(im)
fr=np.array(fr); F=fr.astype(np.float32); b,g,r=F[...,0],F[...,1],F[...,2]
D=(g-np.minimum(b,r)) if g.mean()>r.mean() else (r-np.minimum(b,g)); T,H,W=D.shape; tt=np.arange(T)
m=gaussian_filter(D.mean(0),2); mid=int(np.argmin(gaussian_filter1d(m.mean(0),5)[W//2-120:W//2+120])+W//2-120)
Sm=np.array([gaussian_filter(d,1.5) for d in D])
x0,x1=max(0,mid-320),mid-20; win=np.zeros((H,W),bool); win[:,x0:x1]=True
core=(m>0.5*np.percentile(m[win],98))&win; lab,nl=label(core); sz=np.bincount(lab.ravel()); sz[0]=0; core=np.isin(lab,np.where(sz>0.05*sz.max())[0])
ROIS=[(180,220),(220,260),(260,300)]; cols=plt.cm.tab10(np.arange(3))
Y0,Y1=165,315
xs_all=np.where(core[Y0:Y1].any(0))[0]; CX0,CX1=xs_all.min()-30,xs_all.max()+30
# per-row edges every frame (half-max of the fixed per-row threshold)
L=np.full((T,H),np.nan); R=np.full((T,H),np.nan); Wd=np.full((T,H),np.nan)
for y in range(Y0,Y1):
    if not core[y].any(): continue
    xs=np.where(core[y])[0]; a,bq=xs.min()-6,xs.max()+6; thr=0.5*np.percentile(m[y,x0:x1],98)
    for t in range(T):
        p=Sm[t,y,a:bq]; ab=np.where(p>thr)[0]
        if len(ab)>3 and ab[0]>0 and ab[-1]<len(p)-1:
            i,j=ab[0],ab[-1]; l=i-1+(thr-p[i-1])/(p[i]-p[i-1]); rr=j+(p[j]-thr)/(p[j]-p[j+1]); L[t,y]=a+l; R[t,y]=a+rr
wave=[]
for (ya,yb) in ROIS:
    w=np.nanmean((R-L)[:,ya:yb],1); w=100*(w/w.mean()-1); w=w-np.polyval(np.polyfit(tt,w,1),tt); wave.append(w)
# kymograph of ROI 2: mean over rows of the fluorescence profile across the lumen, minus the time mean
ya,yb=ROIS[1]; K=Sm[:,ya:yb,CX0:CX1].mean(1); K=K-K.mean(0)
def smooth_edge(E,t): 
    e=E[t,Y0:Y1].copy(); idx=np.where(np.isfinite(e))[0]
    return uniform_filter1d(np.interp(np.arange(len(e)),idx,e[idx]),9,mode="nearest")
Z=3
frames=[]
for t in range(T):
    fig=plt.figure(figsize=(13.0,5.2),dpi=100); gs=fig.add_gridspec(1,3,width_ratios=[1.0,1.0,1.5],wspace=0.30)
    ax=fig.add_subplot(gs[0]); crop=cv2.cvtColor(fr[t][Y0:Y1,CX0:CX1],cv2.COLOR_BGR2RGB); ax.imshow(crop,extent=(CX0,CX1,Y1,Y0),interpolation="bicubic")
    ye=np.arange(Y0,Y1)
    ax.plot(smooth_edge(L,t),ye,color="w",lw=0.7); ax.plot(smooth_edge(R,t),ye,color="w",lw=0.7)
    for n,(ya_,yb_) in enumerate(ROIS): ax.add_patch(plt.Rectangle((CX0+3,ya_),CX1-CX0-6,yb_-ya_,fill=False,ec=cols[n],lw=1.2))
    ax.axis("off"); ax.text(0.0,1.02,"a",transform=ax.transAxes,fontsize=13,fontweight="bold")
    ax2=fig.add_subplot(gs[1])
    ya_,yb_=ROIS[1]
    el=np.nanmean(L[:,ya_:yb_],1); er=np.nanmean(R[:,ya_:yb_],1); el=el-np.polyval(np.polyfit(tt,el,1),tt); er=er-np.polyval(np.polyfit(tt,er,1),tt)
    ax2.plot(el,tt/FPS,"-o",color="tab:blue",lw=1.0,ms=3); ax2.plot(er,tt/FPS,"-s",color="tab:orange",lw=1.0,ms=3)
    ax2.plot(el[t],t/FPS,"o",color="tab:blue",ms=9,mfc="none",mew=1.6); ax2.plot(er[t],t/FPS,"s",color="tab:orange",ms=9,mfc="none",mew=1.6)
    ax2.axhline(t/FPS,color="k",lw=0.8); ax2.set_ylim((T-0.5)/FPS,-0.5/FPS); ax2.set_xlim(-1.0,1.0)
    ax2.set_xlabel("edge position, ROI 2 (px, drift removed)\nblue: left wall   orange: right wall"); ax2.set_ylabel("time (s)"); ax2.spines[["top","right"]].set_visible(False)
    ax2.text(-0.02,1.02,"b",transform=ax2.transAxes,fontsize=13,fontweight="bold")
    ax3=fig.add_subplot(gs[2])
    for n in range(3):
        ax3.plot(tt/FPS,wave[n]-6*n,"-o",color=cols[n],ms=3,lw=0.9); ax3.plot(t/FPS,wave[n][t]-6*n,"o",color=cols[n],ms=8,mfc="none",mew=1.6)
    ax3.axvline(t/FPS,color="k",lw=1.0); ax3.set_xlim(-0.1,(T-0.5)/FPS); ax3.set_yticks([]); ax3.set_xlabel("time (s)"); ax3.set_ylabel("lumen width change (%), ROIs offset")
    ax3.spines[["top","right"]].set_visible(False); ax3.text(-0.02,1.02,"c",transform=ax3.transAxes,fontsize=13,fontweight="bold")
    ax3.plot([6.45,6.45],[-14,-11],color="k",lw=2,clip_on=False); ax3.text(6.55,-12.5,"3 %",fontsize=8,va="center",clip_on=False)
    fig.text(0.01,0.97,"BR-35 run1 dextran 70 kDa, 5 fps, played at 0.5x",fontsize=9,va="top")
    fig.subplots_adjust(bottom=0.2,top=0.9); cv=FigureCanvasAgg(fig); cv.draw(); frames.append(Image.fromarray(np.asarray(cv.buffer_rgba())[...,:3])); plt.close(fig)
frames[0].save(S+"br35_scan/br35_70kDa_video_waveform.gif",save_all=True,append_images=frames[1:],duration=400,loop=0,optimize=True)
print("frames",T,"size MB %.1f"%(os.path.getsize(S+"br35_scan/br35_70kDa_video_waveform.gif")/1e6),"crop",CX0,CX1,Y0,Y1)
# raw (unprocessed) crop only, same timing, upscaled — for judging by eye without overlays
raw=[Image.fromarray(cv2.cvtColor(cv2.resize(fr[t][Y0:Y1,CX0:CX1],None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB)) for t in range(T)]
raw[0].save(S+"br35_scan/br35_70kDa_raw_crop.gif",save_all=True,append_images=raw[1:],duration=400,loop=0,optimize=True); print("raw MB %.1f"%(os.path.getsize(S+"br35_scan/br35_70kDa_raw_crop.gif")/1e6))
frames[8].save(S+"br35_scan/gif_check_frame.png")
