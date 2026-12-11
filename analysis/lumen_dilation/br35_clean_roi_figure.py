import cv2, os, json, sys, numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
S="/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad/"
name,f,tag,Jp,TOK=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5]
FPS=5.0; FORCED=float(sys.argv[6]) if len(sys.argv)>6 else None
rng=np.random.default_rng(1)
c=cv2.VideoCapture(f); fr=[]
while True:
    ok,im=c.read()
    if not ok: break
    fr.append(im.astype(np.float32))
fr=np.array(fr); b,g,r=fr[...,0],fr[...,1],fr[...,2]
D=(g-np.minimum(b,r)) if g.mean()>r.mean() else (r-np.minimum(b,g)); T,H,W=D.shape
m=gaussian_filter(D.mean(0),2); mid=int(np.argmin(gaussian_filter1d(m.mean(0),5)[W//2-120:W//2+120])+W//2-120)
Sm=np.array([gaussian_filter(d,1.5) for d in D])
J=json.load(open(Jp)); key=[k for k in J if TOK in k][0]; ribs=J[key]["rib_rows"]; px=J[key]["pixel_mm"]
ok_rows=np.ones(H,bool)
for rb in ribs: ok_rows[max(0,int(rb)-14):int(rb)+15]=False
ok_rows[:60]=False; ok_rows[H-60:]=False
ser={}; box={}
for side,(x0,x1) in (("L",(max(0,mid-320),mid-20)),("R",(mid+20,min(W,mid+320)))):
    win=np.zeros((H,W),bool); win[:,x0:x1]=True
    core=(m>0.5*np.percentile(m[win],98))&win; lab,nl=label(core); sz=np.bincount(lab.ravel()); sz[0]=0
    core=np.isin(lab,np.where(sz>0.05*sz.max())[0])
    Wd=np.full((T,H),np.nan); It=np.full((T,H),np.nan); xa=np.zeros(H); xb=np.zeros(H)
    for y in range(H):
        if not ok_rows[y] or not core[y].any(): continue
        xs=np.where(core[y])[0]; a,bq=xs.min()-6,xs.max()+6; xa[y],xb[y]=a,bq; thr=0.5*np.percentile(m[y,x0:x1],98)
        for t in range(T):
            p=Sm[t,y,a:bq]; ab=np.where(p>thr)[0]; It[t,y]=p.mean()
            if len(ab)>3 and ab[0]>0 and ab[-1]<len(p)-1:
                i,j=ab[0],ab[-1]; l=i-1+(thr-p[i-1])/(p[i]-p[i-1]); rr=j+(p[j]-thr)/(p[j]-p[j+1]); Wd[t,y]=rr-l
    for y0 in range(60,H-100,20):
        rows=np.arange(y0,y0+40)
        if not ok_rows[rows].all(): continue
        w=np.nanmean(Wd[:,rows],1); it=np.nanmean(It[:,rows],1)
        if np.isnan(w).any() or np.isnan(it).any(): continue
        ser[(side,y0)]=dict(w=w,i=it); box[(side,y0)]=(xa[rows].min(),xb[rows].max())
tt=np.arange(T)
def detr(x): return x-np.polyval(np.polyfit(tt,x,1),tt)
def topfrac(x):
    x=x-x.mean(); F=np.abs(np.fft.rfft(x))**2; F=F[1:-1]; return F.max()/F.sum(), int(np.argmax(F))+1
keys=list(ser)
def expl(x,fc):
    X=np.c_[np.ones(T),tt,np.cos(2*np.pi*fc*tt),np.sin(2*np.pi*fc*tt)]; beta,*_=np.linalg.lstsq(X,x,rcond=None); r=x-X@beta
    X0=X[:,:2]; b0,*_=np.linalg.lstsq(X0,x,rcond=None); r0=x-X0@b0; return 1-(r@r)/(r0@r0)
stat=(lambda x:topfrac(x)[0]) if FORCED is None else (lambda x:expl(x,FORCED))
null=[max(stat(detr(rng.permutation(ser[k]["w"])/ser[k]["w"].mean())) for k in keys) for _ in range(400)]
thr=np.percentile(null,95)
cand=sorted([(stat(detr(ser[k]["w"]/ser[k]["w"].mean())),k) for k in keys],reverse=True)
chosen=[]
for fr_,k in cand:
    if fr_<=thr: break
    if all(not(k[0]==c_[0] and abs(k[1]-c_[1])<40) for c_ in chosen): chosen.append(k)
chosen=sorted(chosen,key=lambda k:(k[0],k[1]))[:6]
def refine(x):
    g=np.arange(0.08,0.30,0.001); best=None
    for fc in g:
        X=np.c_[np.ones(T),tt,np.cos(2*np.pi*fc*tt),np.sin(2*np.pi*fc*tt)]; beta,*_=np.linalg.lstsq(X,x,rcond=None); sse=((x-X@beta)**2).sum()
        if best is None or sse<best[0]: best=(sse,fc)
    return best[1]
if FORCED is not None: kdom=FORCED; fest=[FORCED]
else:
    fest=[refine(detr(100*(ser[k]["w"]/ser[k]["w"].mean()-1))) for k in chosen]; kdom=float(np.median(fest))
print("frequency (cycles/frame): median %.4f, ROI range %.4f-%.4f  ->  %.3f Hz at %.0f fps (%.1f /min)"%(kdom,min(fest),max(fest),kdom*FPS,FPS,kdom*FPS*60))
def fit(x,kk,nb=2000):
    X=np.c_[np.ones(T),tt,np.cos(2*np.pi*kk*tt),np.sin(2*np.pi*kk*tt)]
    beta,*_=np.linalg.lstsq(X,x,rcond=None); res=x-X@beta; pp=2*np.hypot(beta[2],beta[3]); bs=[]
    for _ in range(nb):
        y=X@beta+rng.choice(res,T,replace=True); bb,*_=np.linalg.lstsq(X,y,rcond=None); bs.append(2*np.hypot(bb[2],bb[3]))
    return pp,np.percentile(bs,[2.5,97.5]),X@beta,(X[:,2:]@beta[2:])
fig=plt.figure(figsize=(14,5.2)); gs=fig.add_gridspec(1,3,width_ratios=[1.0,1.35,0.9])
ax=fig.add_subplot(gs[0]); ax.imshow(cv2.cvtColor(fr[0].astype(np.uint8),cv2.COLOR_BGR2RGB)); ax.axis("off")
cols=plt.cm.tab10(np.arange(len(chosen)))
axw=fig.add_subplot(gs[1]); axs=fig.add_subplot(gs[2])
tab=[]
for n,k in enumerate(chosen):
    xa_,xb_=box[k]; x0=0 if k[0]=="L" else 0
    side_x0=(max(0,mid-320) if k[0]=="L" else mid+20)
    ax.add_patch(Rectangle((side_x0+xa_ if xa_<side_x0 else xa_,k[1]),xb_-xa_,40,fill=False,ec=cols[n],lw=1.6)); ax.text(xa_-8,k[1]+20,str(n+1),color=cols[n],fontsize=10,ha="right",va="center",fontweight="bold")
    out={}
    for sig,mk,off in (("w","o",0),("i","s",1)):
        x=100*(ser[k][sig]/ser[k][sig].mean()-1); x=x-np.polyval(np.polyfit(tt,x,1),tt)
        pp,ci,fitl,_=fit(x,kdom); out[sig]=(pp,ci)
        if sig=="w":
            axw.plot(tt/FPS,x-7*n,mk,color=cols[n],ms=3.5); axw.plot(np.linspace(0,T-1,400)/FPS,np.interp(np.linspace(0,T-1,400),tt,fitl)-7*n,"-",color=cols[n],lw=1)
        axs.errorbar(n+1+(0.16 if sig=="i" else -0.16),pp,yerr=[[pp-ci[0]],[ci[1]-pp]],fmt=mk,color=cols[n],mfc=(cols[n] if sig=="w" else "none"),capsize=3,ms=5,lw=1.2)
    tab.append((n+1,k,out))
axw.set_xlabel("time (s)"); axw.set_ylabel("lumen width change (%), traces offset"); axw.set_xlim(-0.1,(T-0.5)/FPS)
axw.spines[["top","right"]].set_visible(False); axw.set_yticks([])
axw.plot([(T+0.3)/FPS]*2,[-7*(len(chosen)-1)-4.5,-7*(len(chosen)-1)-1.5],color="k",lw=2,clip_on=False); axw.text((T+0.9)/FPS,-7*(len(chosen)-1)-3,"3 %",fontsize=8,va="center",clip_on=False)
axs.set_xlabel("ROI"); axs.set_ylabel("peak-to-peak (%), 95 % CI"); axs.set_xticks(range(1,len(chosen)+1)); axs.set_xlim(0.4,len(chosen)+0.6); axs.set_ylim(bottom=0)
axs.spines[["top","right"]].set_visible(False)
axs.plot([],[],"o",color="k",label="width"); axs.plot([],[],"s",mfc="none",color="k",label="intensity"); axs.legend(frameon=False,fontsize=8,loc="upper right")
for a_,l in zip((ax,axw,axs),"abc"): a_.text(-0.02 if a_ is not ax else 0.0,1.03,l,transform=a_.transAxes,fontsize=13,fontweight="bold")
fig.suptitle(name,fontsize=9,x=0.01,ha="left",y=0.995); fig.tight_layout()
fig.savefig(S+"br35_scan/fig_%s.png"%tag,dpi=300); fig.savefig(S+"br35_scan/fig_%s.pdf"%tag)
print(name,"| ROIs",len(chosen),"| cycles per clip",kdom,"| null 95th %.2f"%thr)
for n,k,o in tab: print("  ROI %d %s rows %d-%d  width p-p %.2f%% [%.2f,%.2f]  intensity p-p %.2f%% [%.2f,%.2f]"%(n,k[0],k[1],k[1]+40,o["w"][0],o["w"][1][0],o["w"][1][1],o["i"][0],o["i"][1][0],o["i"][1][1]))
