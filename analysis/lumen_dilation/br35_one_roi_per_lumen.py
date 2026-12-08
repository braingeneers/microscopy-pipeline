#!/usr/bin/env python3
"""BR-35 5 fps clips: one ROI (40 rows of the fluorescent column) per lumen, chosen as the window whose width waveform has the largest
variance fraction at the common frequency; figure (ROI image, 5-cycle waveforms, p-p scatter with 95 % CI and selection-aware noise floor) + companion GIF."""
import cv2, os, json, sys, numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label, uniform_filter1d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle
from PIL import Image
S="/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad/"
name,fpath,tag,TOK,FC=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],float(sys.argv[5]); FPS=5.0
rng=np.random.default_rng(3)
J=json.load(open(S+"br35_5fps_work/br35_lumen_width.json")); key=[k for k in J if TOK in k][0]; ribs=J[key]["rib_rows"]
c=cv2.VideoCapture(fpath); fr=[]
while True:
    ok,im=c.read()
    if not ok: break
    fr.append(im)
fr=np.array(fr); F=fr.astype(np.float32); b,g,r=F[...,0],F[...,1],F[...,2]
D=(g-np.minimum(b,r)) if g.mean()>r.mean() else (r-np.minimum(b,g)); T,H,W=D.shape; tt=np.arange(T)
m=gaussian_filter(D.mean(0),2); mid=int(np.argmin(gaussian_filter1d(m.mean(0),5)[W//2-120:W//2+120])+W//2-120)
Sm=np.array([gaussian_filter(d,1.5) for d in D])
ok_rows=np.ones(H,bool)
for rb in ribs: ok_rows[max(0,int(rb)-14):int(rb)+15]=False
ok_rows[:60]=False; ok_rows[H-60:]=False
Wd={}; It={}; Ed={}; XB={}
for side,(x0,x1) in (("L",(max(0,mid-320),mid-20)),("R",(mid+20,min(W,mid+320)))):
    win=np.zeros((H,W),bool); win[:,x0:x1]=True
    core=(m>0.5*np.percentile(m[win],98))&win; lab,nl=label(core); sz=np.bincount(lab.ravel()); sz[0]=0; core=np.isin(lab,np.where(sz>0.05*sz.max())[0])
    w=np.full((T,H),np.nan); i_=np.full((T,H),np.nan); le=np.full((T,H),np.nan); re=np.full((T,H),np.nan); xa=np.zeros(H); xb=np.zeros(H)
    for y in range(H):
        if not ok_rows[y] or not core[y].any(): continue
        xs=np.where(core[y])[0]; a,bq=xs.min()-6,xs.max()+6; xa[y],xb[y]=a,bq; thr=0.5*np.percentile(m[y,x0:x1],98)
        for t in range(T):
            p=Sm[t,y,a:bq]; ab=np.where(p>thr)[0]; i_[t,y]=p.mean()
            if len(ab)>3 and ab[0]>0 and ab[-1]<len(p)-1:
                i,j=ab[0],ab[-1]; l=i-1+(thr-p[i-1])/(p[i]-p[i-1]); rr=j+(p[j]-thr)/(p[j]-p[j+1]); w[t,y]=rr-l; le[t,y]=a+l; re[t,y]=a+rr
    Wd[side]=w; It[side]=i_; Ed[side]=(le,re); XB[side]=(xa,xb)
def detr(x): return x-np.polyval(np.polyfit(tt,x,1),tt)
Xd=np.c_[np.ones(T),tt,np.cos(2*np.pi*FC*tt),np.sin(2*np.pi*FC*tt)]
def fitx(x):
    beta,*_=np.linalg.lstsq(Xd,x,rcond=None); res=x-Xd@beta; r0=x-np.c_[np.ones(T),tt]@np.linalg.lstsq(np.c_[np.ones(T),tt],x,rcond=None)[0]
    return 2*np.hypot(beta[2],beta[3]),1-(res@res)/(r0@r0),Xd@beta,res,beta
def winseries(side,y0,sig):
    rows=np.arange(y0,y0+40); arr=(Wd if sig=="w" else It)[side][:,rows]
    if (not ok_rows[rows].all()) or np.isnan(arr).any(): return None
    x=np.nanmean(arr,1); return 100*(x/x.mean()-1)
cands={s:[y0 for y0 in range(60,H-100,20) if winseries(s,y0,"w") is not None and winseries(s,y0,"i") is not None] for s in "LR"}
best={}; floor={}; r2null={}; r2best={}
for s in "LR":
    sc=[(fitx(detr(winseries(s,y0,"w")))[1],y0) for y0 in cands[s]]; r2best[s],best[s]=max(sc)
    mx=[]
    for _ in range(300):
        mx.append(max(fitx(detr(rng.permutation(winseries(s,y0,"w"))))[1] for y0 in cands[s]))
    r2null[s]=float(np.percentile(mx,95))          # selection-aware: max over all candidate windows on this lumen
    xw=winseries(s,best[s],"w"); floor[s]=float(np.percentile([fitx(detr(rng.permutation(xw)))[0] for _ in range(1000)],95))   # window-specific amplitude floor
def boot(x,nb=2000):
    pp,r2,fl,res,beta=fitx(x); bs=[]
    for _ in range(nb):
        y=Xd@beta+rng.choice(res,T,replace=True); bb,*_=np.linalg.lstsq(Xd,y,rcond=None); bs.append(2*np.hypot(bb[2],bb[3]))
    return pp,np.percentile(bs,[2.5,97.5]),fl,r2
out={}; wave={}
for s in "LR":
    for sig in ("w","i"):
        x=detr(winseries(s,best[s],sig)); pp,ci,fl,r2=boot(x); out[(s,sig)]=(pp,ci,r2); wave[(s,sig)]=(x,fl)
col={"L":"tab:blue","R":"tab:orange"}
# ----- figure -----
fig=plt.figure(figsize=(14,5.2)); gs=fig.add_gridspec(1,3,width_ratios=[1.0,1.35,0.9])
ax=fig.add_subplot(gs[0]); ax.imshow(cv2.cvtColor(fr[0],cv2.COLOR_BGR2RGB)); ax.axis("off")
for s in "LR":
    xa,xb=XB[s]; rows=np.arange(best[s],best[s]+40); ax.add_patch(Rectangle((xa[rows].min(),best[s]),xb[rows].max()-xa[rows].min(),40,fill=False,ec=col[s],lw=1.8))
    ax.text(xa[rows].min()-8 if s=="L" else xb[rows].max()+8,best[s]+20,s,color=col[s],fontsize=11,fontweight="bold",ha="right" if s=="L" else "left",va="center")
sg=gs[1].subgridspec(2,1,hspace=0.14); axw=[fig.add_subplot(sg[0])]; axw.append(fig.add_subplot(sg[1],sharex=axw[0]))
for n,s_ in enumerate("LR"):
    a_=axw[n]; x,fl=wave[(s_,"w")]; a_.plot(tt/FPS,x,"o",color=col[s_],ms=3.5); a_.plot(np.linspace(0,T-1,400)/FPS,np.interp(np.linspace(0,T-1,400),tt,fl),"-",color=col[s_],lw=1)
    a_.set_ylabel(("left" if s_=="L" else "right")+" lumen\nwidth change (%)"); a_.spines[["top","right"]].set_visible(False); a_.set_xlim(-0.1,(T-0.5)/FPS)
plt.setp(axw[0].get_xticklabels(),visible=False); axw[1].set_xlabel("time (s)")
axs=fig.add_subplot(gs[2])
for n,s in enumerate("LR"):
    for sig,mk,dx in (("w","o",-0.14),("i","s",0.14)):
        pp,ci,r2=out[(s,sig)]; axs.errorbar(n+1+dx,pp,yerr=[[pp-ci[0]],[ci[1]-pp]],fmt=mk,color=col[s],mfc=(col[s] if sig=="w" else "none"),capsize=3,ms=5,lw=1.2)
    axs.plot([n+0.6,n+1.4],[floor[s]]*2,"--",color="0.4",lw=1)
axs.set_xticks([1,2]); axs.set_xticklabels(["left lumen","right lumen"]); axs.set_xlim(0.4,2.6); axs.set_ylim(bottom=0); axs.set_ylabel("peak-to-peak (%), 95 % CI"); axs.spines[["top","right"]].set_visible(False)
axs.plot([],[],"o",color="k",label="width"); axs.plot([],[],"s",mfc="none",color="k",label="intensity"); axs.plot([],[],"--",color="0.4",label="noise floor (95th pct, shuffled frames)"); axs.legend(frameon=False,fontsize=7,loc="upper right")
for a_,l in zip((ax,axw[0],axs),"abc"): a_.text(-0.02 if a_ is not ax else 0.0,1.03,l,transform=a_.transAxes,fontsize=13,fontweight="bold")
fig.suptitle(name,fontsize=9,x=0.01,ha="left",y=0.995); fig.tight_layout()
fig.savefig(S+"br35_scan/final_%s.png"%tag,dpi=300); fig.savefig(S+"br35_scan/final_%s.pdf"%tag)
print(name,"| frequency %.4f cyc/frame = %.3f Hz"%(FC,FC*FPS))
for s in "LR":
    print("  %s rows %d-%d: width p-p %.2f%% [%.2f,%.2f] (R2 %.2f), intensity p-p %.2f%% [%.2f,%.2f], noise floor %.2f%%  %s"%(s,best[s],best[s]+40,out[(s,"w")][0],*out[(s,"w")][1],out[(s,"w")][2],out[(s,"i")][0],*out[(s,"i")][1],floor[s],("SIGNIFICANT" if r2best[s]>r2null[s] else "not significant")+" (R2 %.2f vs selection-aware null95 %.2f)"%(r2best[s],r2null[s])))
# ----- companion GIF -----
ya=min(best.values())-30; yb=max(best.values())+70; xa_all=min(XB["L"][0][best["L"]:best["L"]+40].min(),1e9); xb_all=XB["R"][1][best["R"]:best["R"]+40].max()
CX0=int(xa_all-40); CX1=int(xb_all+40); ya=max(ya,0); yb=min(yb,H)
def sm_edge(E,y0,t):
    e=E[t,y0:y0+40]; idx=np.where(np.isfinite(e))[0]; return uniform_filter1d(np.interp(np.arange(40),idx,e[idx]),7,mode="nearest")
frames=[]
for t in range(T):
    fg=plt.figure(figsize=(13.4,5.6),dpi=100); gs=fg.add_gridspec(1,3,width_ratios=[1.5,1.0,1.4],wspace=0.28)
    a1=fg.add_subplot(gs[0]); a1.imshow(cv2.cvtColor(fr[t][ya:yb,CX0:CX1],cv2.COLOR_BGR2RGB),extent=(CX0,CX1,yb,ya),interpolation="bicubic")
    for s in "LR":
        y0=best[s]; rows=np.arange(y0,y0+40); xa,xb=XB[s]; a1.add_patch(Rectangle((xa[rows].min(),y0),xb[rows].max()-xa[rows].min(),40,fill=False,ec=col[s],lw=1.4))
        for E in Ed[s]: a1.plot(sm_edge(E,y0,t),np.arange(y0,y0+40),color="w",lw=0.8)
    a1.axis("off"); a1.text(0,1.02,"a",transform=a1.transAxes,fontsize=13,fontweight="bold")
    a2=fg.add_subplot(gs[1])
    for n,s in enumerate("LR"):
        le,re=Ed[s]; y0=best[s]; el=np.nanmean(le[:,y0:y0+40],1); er=np.nanmean(re[:,y0:y0+40],1); el=detr(el); er=detr(er)
        a2.plot(el+1.4*(1 if s=="R" else -1)*0+(2.2 if s=="R" else 0),tt/FPS,"-",color=col[s],lw=1.0); a2.plot(er+(2.2 if s=="R" else 0)+0.0,tt/FPS,"-",color=col[s],lw=1.0,alpha=0.5)
        a2.plot(el[t]+(2.2 if s=="R" else 0),t/FPS,"o",color=col[s],ms=7); a2.plot(er[t]+(2.2 if s=="R" else 0),t/FPS,"s",color=col[s],ms=7)
    a2.axhline(t/FPS,color="k",lw=0.7); a2.set_ylim((T-0.5)/FPS,-0.5/FPS); a2.set_xlim(-1.2,3.4); a2.set_xticks([0,2.2]); a2.set_xticklabels(["left ROI","right ROI"]); a2.set_ylabel("time (s)")
    a2.set_xlabel("wall positions (px, drift removed)\ndark: left wall, light: right wall"); a2.spines[["top","right"]].set_visible(False); a2.text(-0.02,1.02,"b",transform=a2.transAxes,fontsize=13,fontweight="bold")
    sg3=gs[2].subgridspec(2,1,hspace=0.14); a3=[fg.add_subplot(sg3[0])]; a3.append(fg.add_subplot(sg3[1],sharex=a3[0]))
    for n,s_ in enumerate("LR"):
        q=a3[n]; x,fl=wave[(s_,"w")]; q.plot(tt/FPS,x,"-o",color=col[s_],ms=3,lw=0.9); q.plot(t/FPS,x[t],"o",color=col[s_],ms=9,mfc="none",mew=1.6)
        q.axvline(t/FPS,color="k",lw=1.0); q.set_xlim(-0.1,(T-0.5)/FPS); q.set_ylabel(("left" if s_=="L" else "right")+" lumen\nwidth change (%)"); q.spines[["top","right"]].set_visible(False)
    plt.setp(a3[0].get_xticklabels(),visible=False); a3[1].set_xlabel("time (s)"); a3[0].text(-0.02,1.04,"c",transform=a3[0].transAxes,fontsize=13,fontweight="bold")
    fg.text(0.01,0.97,name+", played at 0.5x",fontsize=9,va="top"); fg.subplots_adjust(bottom=0.2,top=0.9,left=0.02,right=0.96)
    cv=FigureCanvasAgg(fg); cv.draw(); frames.append(Image.fromarray(np.asarray(cv.buffer_rgba())[...,:3])); plt.close(fg)
gp=S+"br35_scan/final_%s.gif"%tag; frames[0].save(gp,save_all=True,append_images=frames[1:],duration=400,loop=0,optimize=True); print("gif MB %.1f"%(os.path.getsize(gp)/1e6)); frames[8].save(S+"br35_scan/final_%s_check.png"%tag)
