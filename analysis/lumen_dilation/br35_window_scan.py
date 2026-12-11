import cv2, glob, os, json, numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, binary_dilation, label
S="/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad/"
clips=[("70kDa 1fps",S+"br35_box/BR-35_run1_DEXTRAN-70KD_T60_1X_1MLPMINX021_1fps.avi",1.0),
       ("70kDa 5fps",S+"br35_5fps_only/BR-35_run1_DEXTRAN-70KD_T60_1X_1MLPMINX021_5fps.avi",5.0),
       ("beads 1fps",S+"br35_box/BR-35_run4_Microbeads_t60min_1x-1.5mlpmin013_1fps.avi",1.0),
       ("beads 5fps",S+"br35_5fps_only/BR-35_run4_Microbeads_t60min_1x-1.5mlpmin013_5fps.avi",5.0)]
rng=np.random.default_rng(0); out={}
def topfrac(x):
    x=x-x.mean(); F=np.abs(np.fft.rfft(x))**2; F=F[1:-1] if len(x)%2==0 else F[1:]; return F.max()/F.sum(), int(np.argmax(F))+1
for name,f,fps in clips:
    c=cv2.VideoCapture(f); fr=[]
    while True:
        ok,im=c.read()
        if not ok: break
        fr.append(im.astype(np.float32))
    fr=np.array(fr); b,g,r=fr[...,0],fr[...,1],fr[...,2]
    D=(g-np.minimum(b,r)) if g.mean()>r.mean() else (r-np.minimum(b,g)); T,H,W=D.shape
    m=gaussian_filter(D.mean(0),2); mid=int(np.argmin(gaussian_filter1d(m.mean(0),5)[W//2-120:W//2+120])+W//2-120)
    Sm=np.array([gaussian_filter(d,1.5) for d in D])
    J=json.load(open(S+("br35_5fps_work/" if fps==5 else "br35_work/")+"br35_lumen_width.json"))
    key=[k for k in J if ("70KD" in k)==("70kDa" in name)][0]; ribs=J[key]["rib_rows"]
    ok_rows=np.ones(H,bool)
    for rb in ribs: ok_rows[max(0,int(rb)-14):int(rb)+15]=False
    ok_rows[:60]=False; ok_rows[H-60:]=False
    series={}   # (side,y0) -> dict(width, intensity)
    for side,(x0,x1) in (("L",(max(0,mid-320),mid-20)),("R",(mid+20,min(W,mid+320)))):
        win=np.zeros((H,W),bool); win[:,x0:x1]=True
        core=(m>0.5*np.percentile(m[win],98))&win; lab,nl=label(core); sz=np.bincount(lab.ravel()); sz[0]=0
        core=np.isin(lab,np.where(sz>0.05*sz.max())[0])
        # per-row width & intensity inside tight ROI
        Wd=np.full((T,H),np.nan); It=np.full((T,H),np.nan)
        for y in range(H):
            if not ok_rows[y] or not core[y].any(): continue
            xs=np.where(core[y])[0]; a,bq=xs.min()-6,xs.max()+6; thr=0.5*np.percentile(m[y,x0:x1],98)
            for t in range(T):
                p=Sm[t,y,a:bq]; ab=np.where(p>thr)[0]
                It[t,y]=p.mean()
                if len(ab)>3 and ab[0]>0 and ab[-1]<len(p)-1:
                    i,j=ab[0],ab[-1]; l=i-1+(thr-p[i-1])/(p[i]-p[i-1]); rr=j+(p[j]-thr)/(p[j]-p[j+1]); Wd[t,y]=rr-l
        for y0 in range(60,H-100,20):
            rows=np.arange(y0,y0+40)
            if not ok_rows[rows].all(): continue
            w=np.nanmean(Wd[:,rows],1); it=np.nanmean(It[:,rows],1)
            if np.isnan(w).any() or np.isnan(it).any(): continue
            series[(side,y0)]=dict(w=w,i=it)
    keys=list(series)
    def detr(x): t=np.arange(len(x)); return x-np.polyval(np.polyfit(t,x,1),t)
    res=[]
    for k in keys:
        for sig in ("w","i"):
            x=series[k][sig]; x=detr(x/x.mean()); fr_,kk=topfrac(x); res.append((fr_,kk,k,sig,x))
    # null: max over all windows/signals of top-peak fraction under time-shuffle
    nullmax=[]
    for _ in range(300):
        mm=0
        for k in keys[:]:
            for sig in ("w","i"):
                x=rng.permutation(series[k][sig]); x=detr(x/x.mean()); mm=max(mm,topfrac(x)[0])
        nullmax.append(mm)
    thr95=np.percentile(nullmax,95)
    res.sort(key=lambda z:-z[0])
    print("\n==",name,"| windows",len(keys),"| null max-peak-fraction 95th pct %.2f"%thr95)
    for fr_,kk,k,sig,x in res[:6]:
        print("   %s rows %4d-%4d %-9s peak-fraction %.2f at %.3f cyc/frame (%.2f Hz if %.0f fps)  p-p %.2f%%  %s"%(k[0],k[1],k[1]+40,"width" if sig=="w" else "intensity",fr_,kk/T,kk/T*fps,fps,100*np.ptp(x),"EXCEEDS NULL" if fr_>thr95 else ""))
    out[name]=dict(thr95=thr95,top=[(float(a),int(b_),k[0],int(k[1]),s,(100*x).tolist()) for a,b_,k,s,x in res[:6]],fps=fps)
json.dump(out,open("scan.json","w"))
