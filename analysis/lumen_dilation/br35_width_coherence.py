import cv2, glob, numpy as np, os, sys
from scipy.ndimage import gaussian_filter1d
B=sys.argv[1]
def load(f):
    c=cv2.VideoCapture(f); fr=[]
    while True:
        ok,im=c.read()
        if not ok: break
        fr.append(im.astype(np.float32))
    return np.array(fr)
def dye(fr):
    b,g,r=fr[...,0],fr[...,1],fr[...,2]
    return (g-np.minimum(b,r)) if g.mean()>r.mean() else (r-np.minimum(b,g))
def edge_pair(S):
    # S: (rows, cols) smoothed; fixed threshold per row from TIME-AVERAGE handled outside
    pass
for f in sorted(glob.glob(B+"/BR-35*")):
    fr=load(f); D=dye(fr); T,H,W=D.shape; m=D.mean(0)
    colp=gaussian_filter1d(m.mean(0),5); mid=int(np.argmin(colp[W//2-120:W//2+120])+W//2-120)
    print("\n==",os.path.basename(f)[:40])
    for side,(x0,x1) in (("left",(max(0,mid-320),mid-20)),("right",(mid+20,min(W,mid+320)))):
        Sm=gaussian_filter1d(gaussian_filter1d(m[:,x0:x1],2,axis=1),3,axis=0)
        rows=[y for y in range(70,H-150,2) if Sm[y].max()>0.5*np.percentile(Sm.max(1),90)]
        Wt=np.full((T,len(rows)),np.nan); Wg=np.full((T,len(rows)),np.nan); I=np.zeros(T)
        for t in range(T):
            S=gaussian_filter1d(gaussian_filter1d(D[t,:,x0:x1],2,axis=1),3,axis=0); I[t]=S.mean()
            for k,y in enumerate(rows):
                p=S[y]; pm=Sm[y]; th=0.5*np.percentile(pm,98)           # FIXED threshold from the time-mean profile
                above=np.where(p>th)[0]
                if len(above)<5: continue
                i,j=above[0],above[-1]
                if i==0 or j==len(p)-1: continue
                l=i-1+(th-p[i-1])/(p[i]-p[i-1]); r=j+(p[j]-th)/(p[j]-p[j+1]); Wt[t,k]=r-l
                g=np.gradient(p); gl=np.argmax(g[:int((l+r)/2)]) ; gr=int((l+r)/2)+np.argmin(g[int((l+r)/2):])   # steepest-edge positions
                # parabolic sub-pixel
                def sp(a,i): 
                    if 0<i<len(a)-1:
                        d=a[i-1]-2*a[i]+a[i+1]; return i+(0.5*(a[i-1]-a[i+1])/d if d!=0 else 0)
                    return i
                Wg[t,k]=sp(-g,gr)-sp(g,gl)
        for nm,Wd in (("half-max fixed thr",Wt),("steepest-gradient",Wg)):
            ok=(np.isfinite(Wd).all(0))&((np.nanmax(Wd,0)-np.nanmin(Wd,0))<0.15*np.nanmean(Wd,0))   # drop rows with detection jumps (bubbles, dye fronts)
            X=Wd[:,ok]; 
            if X.shape[1]<20: print(" ",side,nm,"too few clean rows",X.shape[1]); continue
            rel=X/X.mean(0)-1                       # fractional width change per row
            # split clean rows into 4 contiguous groups along the lumen
            grp=np.array_split(np.arange(X.shape[1]),4); G=np.array([rel[:,g].mean(1) for g in grp])
            G=G-np.array([np.polyval(np.polyfit(np.arange(T),gg,1),np.arange(T)) for gg in G])
            cm=G.mean(0); cc=np.corrcoef(G); off=cc[np.triu_indices(4,1)].mean()
            # spectral peak of common mode (frame units)
            F=np.abs(np.fft.rfft(cm-cm.mean()))**2; k=np.argmax(F[1:])+1
            print("  %-5s %-18s clean rows %3d/%3d | mean width %.1f px | common-mode p-p %.2f%% sd %.2f%% | per-group sd %.2f%% | mean inter-group corr %+.2f | corr with dye intensity %+.2f | spectral peak at %.2f cyc/frame holding %.0f%% of var"%(side,nm,ok.sum(),len(rows),X.mean(),100*(cm.max()-cm.min()),100*cm.std(),100*G.std(1).mean(),off,np.corrcoef(cm,I)[0,1],k/T,100*F[k]/F[1:].sum()))
