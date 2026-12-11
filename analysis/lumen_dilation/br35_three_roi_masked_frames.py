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
name,fpath,tag,TOK=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4]; FREE=(sys.argv[5]=="free"); FC=0.1535 if FREE else float(sys.argv[5]); FPS=5.0
rng=np.random.default_rng(3)
J=json.load(open(S+"br35_5fps_work/br35_lumen_width.json")); key=[k for k in J if TOK in k][0]; ribs=J[key]["rib_rows"]
c=cv2.VideoCapture(fpath); fr=[]
while True:
    ok,im=c.read()
    if not ok: break
    fr.append(im)
fr=np.array(fr)
BAD=[int(v) for v in os.environ.get("BADFRAMES","").split(",") if v!=""]; KEEP=np.array([i for i in range(len(fr)) if i not in BAD]); fr=fr[KEEP]
F=fr.astype(np.float32); b,g,r=F[...,0],F[...,1],F[...,2]
D=(g-np.minimum(b,r)) if g.mean()>r.mean() else (r-np.minimum(b,g)); T,H,W=D.shape; tt=(KEEP-KEEP[0]).astype(float)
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
def design(fc): return np.c_[np.ones(T),tt,np.cos(2*np.pi*fc*tt),np.sin(2*np.pi*fc*tt)]
Xd=design(FC)
def fitx(x):
    beta,*_=np.linalg.lstsq(Xd,x,rcond=None); res=x-Xd@beta; r0=x-np.c_[np.ones(T),tt]@np.linalg.lstsq(np.c_[np.ones(T),tt],x,rcond=None)[0]
    return 2*np.hypot(beta[2],beta[3]),1-(res@res)/(r0@r0),Xd@beta,res,beta
def winseries(side,y0,sig):
    rows=np.arange(y0,y0+40); arr=(Wd if sig=="w" else It)[side][:,rows]
    if not ok_rows[rows].all(): return None
    valid=np.isfinite(arr)
    if (valid.mean(1)<0.5).any() or valid.mean()<0.7: return None      # need >=50 % of rows valid in every frame, >=70 % overall
    x=np.nanmean(arr,1); return 100*(x/x.mean()-1)
cands={s:[y0 for y0 in range(60,H-100,20) if winseries(s,y0,"w") is not None and winseries(s,y0,"i") is not None] for s in "LR"}
def clean(s_,y0):
    x=detr(winseries(s_,y0,"w")); d=np.diff(x)
    return np.var(x)/(np.var(d)/2+1e-12)<6.0     # a rhythmic or white-noise trace gives <~3; a sustained shift (dye front, bubble passing) gives >>6
cands={s_:[y0 for y0 in cands[s_] if clean(s_,y0)] for s_ in "LR"}
print("candidate windows after quality filter:",{s_:len(cands[s_]) for s_ in "LR"})
best={}; floor={}; r2null={}; r2best={}
GRID=np.arange(0.08,0.46,0.01) if FREE else np.array([FC])
SER={s_:{y0:detr(winseries(s_,y0,"w")) for y0 in cands[s_]} for s_ in "LR"}
def r2_of(x,fc):
    global Xd; Xd=design(fc); return fitx(x)[1]
SPACING=100
def top3(rs):
    out=[]
    for r2,y0 in sorted(rs,reverse=True):
        if all(abs(y0-y1)>=SPACING for _,y1 in out): out.append((r2,y0))
        if len(out)==3: break
    return out
def search(ser):
    top=(-1,None,None)
    for fc in GRID:
        pick={s_:top3([(r2_of(ser[s_][y0],fc),y0) for y0 in ser[s_]]) for s_ in "LR"}; sc=np.mean([np.mean([r for r,_ in pick[s_]]) for s_ in "LR"])
        if sc>top[0]: top=(sc,fc,pick)
    return top
sc,FC,pick=search(SER); Xd=design(FC)
nul=[search({s_:{y0:rng.permutation(v) for y0,v in SER[s_].items()} for s_ in "LR"})[0] for _ in range(200)]
joint_null=float(np.percentile(nul,95)); joint=sc; Xd=design(FC)
ROIS=[]   # (label, side, y0, r2)
for s_ in "LR":
    for k,(r2,y0) in enumerate(sorted(pick[s_],key=lambda z:z[1])): ROIS.append(("%s%d"%(s_,k+1),s_,y0,r2))
DROPPED=[r for r in ROIS if r[3]<=joint_null]; ROIS=[r for r in ROIS if r[3]>joint_null]
for i_,s_ in enumerate("LR"):
    ids=[r for r in ROIS if r[1]==s_]; ROIS=[r for r in ROIS if r[1]!=s_]+[("%s%d"%(s_,k+1),s_,r[2],r[3]) for k,r in enumerate(sorted(ids,key=lambda z:z[2]))]
ROIS=sorted(ROIS,key=lambda r:(r[1],r[2]))
print("dropped (own R2 <= null95 %.2f):"%joint_null,[(r[0],r[2],round(r[3],2)) for r in DROPPED])
def boot(x,nb=2000):
    pp,r2,fl,res,beta=fitx(x); bs=[]
    for _ in range(nb):
        y=Xd@beta+rng.choice(res,T,replace=True); bb,*_=np.linalg.lstsq(Xd,y,rcond=None); bs.append(2*np.hypot(bb[2],bb[3]))
    return pp,np.percentile(bs,[2.5,97.5]),fl,r2
out={}; wave={}; floor={}
for lab,s_,y0,r2 in ROIS:
    xw=winseries(s_,y0,"w"); floor[lab]=float(np.percentile([fitx(detr(rng.permutation(xw)))[0] for _ in range(1000)],95))
    for sig in ("w","i"):
        x=detr(winseries(s_,y0,sig)); pp,ci,fl,r2_=boot(x); out[(lab,sig)]=(pp,ci,r2_); wave[(lab,sig)]=(x,fl)
shade={"L":["#08306b","#2171b5","#6baed6"],"R":["#7f2704","#e6550d","#fdae6b"]}
colr={lab:shade[s_][int(lab[1])-1] for lab,s_,y0,r2 in ROIS}
# ----- figure -----
fig=plt.figure(figsize=(14.5,7.2)); gs=fig.add_gridspec(1,3,width_ratios=[1.0,1.35,0.95])
ax=fig.add_subplot(gs[0]); ax.imshow(cv2.cvtColor(fr[0],cv2.COLOR_BGR2RGB)); ax.axis("off")
for lab,s_,y0,r2 in ROIS:
    xa,xb=XB[s_]; rows=np.arange(y0,y0+40); ax.add_patch(Rectangle((xa[rows].min(),y0),xb[rows].max()-xa[rows].min(),40,fill=False,ec=colr[lab],lw=1.6))
    ax.text(xa[rows].min()-16 if s_=="L" else xb[rows].max()+16,y0+20,lab,color=colr[lab],fontsize=9,fontweight="bold",ha="right" if s_=="L" else "left",va="center")
sg=gs[1].subgridspec(len(ROIS),1,hspace=0.28); axw=[]
for n,(lab,s_,y0,r2) in enumerate(ROIS):
    a_=fig.add_subplot(sg[n],sharex=axw[0] if axw else None); axw.append(a_); x,fl=wave[(lab,"w")]
    a_.plot(tt/FPS,x,"o",color=colr[lab],ms=3); a_.plot(np.linspace(0,tt[-1],400)/FPS,np.interp(np.linspace(0,tt[-1],400),tt,fl),"-",color=colr[lab],lw=1)
    a_.set_ylabel(lab+"\nwidth (%)",rotation=0,labelpad=22,va="center",color=colr[lab],fontsize=8); a_.tick_params(labelsize=7); a_.yaxis.set_major_locator(plt.MaxNLocator(3)); a_.spines[["top","right"]].set_visible(False); a_.set_xlim(-0.1,(tt[-1]+0.5)/FPS)
    if n<len(ROIS)-1: a_.tick_params(labelbottom=False,bottom=False)
axw[-1].set_xlabel("time (s)"); 
axs=fig.add_subplot(gs[2]); xpos={lab:int(lab[1])+(0 if lab[0]=="L" else 4) for lab,_,_,_ in ROIS}
for lab,s_,y0,r2 in ROIS:
    for sig,mk,dx in (("w","o",-0.14),("i","s",0.14)):
        pp,ci,_=out[(lab,sig)]; axs.errorbar(xpos[lab]+dx,pp,yerr=[[pp-ci[0]],[ci[1]-pp]],fmt=mk,color=colr[lab],mfc=(colr[lab] if sig=="w" else "none"),capsize=3,ms=5,lw=1.2)
    axs.plot([xpos[lab]-0.4,xpos[lab]+0.4],[floor[lab]]*2,"--",color="0.4",lw=1)
axs.set_xticks([xpos[l] for l,_,_,_ in ROIS]); axs.set_xticklabels([l for l,_,_,_ in ROIS]); axs.set_ylim(bottom=0); axs.set_ylabel("peak-to-peak (%), 95 % CI"); axs.spines[["top","right"]].set_visible(False)
axs.plot([],[],"o",color="k",label="width"); axs.plot([],[],"s",mfc="none",color="k",label="intensity"); axs.plot([],[],"--",color="0.4",label="noise floor (95th pct, shuffled frames)"); axs.legend(frameon=False,fontsize=7,loc="upper right")
for a_,l in zip((ax,axw[0],axs),"abc"): a_.text(-0.02 if a_ is not ax else 0.0,1.05 if a_ is axw[0] else 1.03,l,transform=a_.transAxes,fontsize=13,fontweight="bold")
fig.suptitle(name,fontsize=9,x=0.01,ha="left",y=0.995); fig.tight_layout()
fig.savefig(S+"br35_scan/final5_%s.png"%tag,dpi=300); fig.savefig(S+"br35_scan/final5_%s.pdf"%tag)
print(name,"| frequency %.4f cyc/frame = %.3f Hz | joint R2 (mean of 3 best per lumen) %.2f vs null95 %.2f incl. frequency search -> %s"%(FC,FC*FPS,joint,joint_null,"SIGNIFICANT" if joint>joint_null else "not significant"))
for lab,s_,y0,r2 in ROIS:
    print("  %s rows %d-%d: width p-p %.2f%% [%.2f,%.2f], intensity p-p %.2f%% [%.2f,%.2f], floor %.2f%%, R2 %.2f"%(lab,y0,y0+40,out[(lab,"w")][0],*out[(lab,"w")][1],out[(lab,"i")][0],*out[(lab,"i")][1],floor[lab],r2))
# ----- companion GIF -----
ya=max(0,min(y0 for _,_,y0,_ in ROIS)-30); yb=min(H,max(y0 for _,_,y0,_ in ROIS)+70)
xa_all=min(XB["L"][0][y0:y0+40].min() for _,s_,y0,_ in ROIS if s_=="L"); xb_all=max(XB["R"][1][y0:y0+40].max() for _,s_,y0,_ in ROIS if s_=="R")
CX0=int(xa_all-40); CX1=int(xb_all+40)
def sm_edge(E,y0,t):
    e=E[t,y0:y0+40]; idx=np.where(np.isfinite(e))[0]; return uniform_filter1d(np.interp(np.arange(40),idx,e[idx]),7,mode="nearest")
frames=[]
for t in range(T):
    fg=plt.figure(figsize=(13.4,7.0),dpi=100); gs2=fg.add_gridspec(1,2,width_ratios=[1.5,1.2],wspace=0.18)
    a1=fg.add_subplot(gs2[0]); a1.imshow(cv2.cvtColor(fr[t][ya:yb,CX0:CX1],cv2.COLOR_BGR2RGB),extent=(CX0,CX1,yb,ya),interpolation="bicubic")
    for lab,s_,y0,r2 in ROIS:
        rows=np.arange(y0,y0+40); xa,xb=XB[s_]; a1.add_patch(Rectangle((xa[rows].min(),y0),xb[rows].max()-xa[rows].min(),40,fill=False,ec=colr[lab],lw=1.3))
        for E in Ed[s_]: a1.plot(sm_edge(E,y0,t),np.arange(y0,y0+40),color="w",lw=0.7)
    a1.axis("off"); a1.text(0,1.02,"a",transform=a1.transAxes,fontsize=13,fontweight="bold")
    sg3=gs2[1].subgridspec(len(ROIS),1,hspace=0.28); a3=[]
    for n,(lab,s_,y0,r2) in enumerate(ROIS):
        q=fg.add_subplot(sg3[n],sharex=a3[0] if a3 else None); a3.append(q); x,fl=wave[(lab,"w")]
        q.plot(tt/FPS,x,"-o",color=colr[lab],ms=2.5,lw=0.8); q.plot(tt[t]/FPS,x[t],"o",color=colr[lab],ms=8,mfc="none",mew=1.5); q.axvline(tt[t]/FPS,color="k",lw=0.9)
        q.set_xlim(-0.1,(tt[-1]+0.5)/FPS); q.set_ylabel(lab+"\nwidth (%)",rotation=0,labelpad=22,va="center",color=colr[lab],fontsize=8); q.tick_params(labelsize=7); q.yaxis.set_major_locator(plt.MaxNLocator(3)); q.spines[["top","right"]].set_visible(False)
        if n<len(ROIS)-1: q.tick_params(labelbottom=False,bottom=False)
    a3[-1].set_xlabel("time (s)"); a3[0].text(-0.02,1.25,"b",transform=a3[0].transAxes,fontsize=13,fontweight="bold")
    fg.text(0.01,0.985,name+", played at 0.5x",fontsize=9,va="top"); fg.subplots_adjust(bottom=0.1,top=0.92,left=0.02,right=0.96)
    cv=FigureCanvasAgg(fg); cv.draw(); frames.append(Image.fromarray(np.asarray(cv.buffer_rgba())[...,:3])); plt.close(fg)
gp=S+"br35_scan/final5_%s.gif"%tag; frames[0].save(gp,save_all=True,append_images=frames[1:],duration=400,loop=0,optimize=True); print("gif MB %.1f"%(os.path.getsize(gp)/1e6)); frames[8].save(S+"br35_scan/final5_%s_check.png"%tag)
