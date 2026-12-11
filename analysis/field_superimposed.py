import struct, os, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.cm as cm
import scipy.sparse as sp, scipy.sparse.linalg as spla
S="/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad"
STL="/root/.claude/uploads/5a2c4c1a-7895-52df-afe5-098ca27a261b/0ca7f0ef-V_2.1_Two_Channel_U_Bend_2.stl"

def load(p):
    with open(p,'rb') as f:
        f.read(80); c=struct.unpack('<I',f.read(4))[0]; b=f.read(c*50)
    d=np.frombuffer(b,np.uint8).reshape(c,50); return d[:,12:48].copy().view('<f4').reshape(c,3,3)
T=load(STL); V=T.reshape(-1,3); cen=(V.min(0)+V.max(0))/2; T=T-cen
T[:,:,1]*=-1.0                                   # U-bend up
rad=np.linalg.norm(T.reshape(-1,3),axis=1).max(); m=rad*1.04

def backdrop(W=900,H=900):
    # pure front (x-y) orthographic grayscale, z-buffer, so the field overlays in mm coords
    P=T.copy()
    n=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); ln=np.linalg.norm(n,axis=1)+1e-9; n/=ln[:,None]
    light=np.array([-0.3,-0.4,0.86]); light/=np.linalg.norm(light)
    shade=np.clip(n@light,0,1)*0.7+0.25; front=n[:,2]>-0.05
    px=(P[...,0]/m*0.5+0.5)*(W-1); py=(1-(P[...,1]/m*0.5+0.5))*(H-1); dep=P[...,2]
    img=np.ones((H,W))*np.nan; zb=np.full((H,W),1e9)
    for i in np.where(front)[0]:
        xs=px[i]; ys=py[i]
        x0,x1=int(max(0,xs.min())),int(min(W-1,np.ceil(xs.max())))
        y0,y1=int(max(0,ys.min())),int(min(H-1,np.ceil(ys.max())))
        if x1<=x0 or y1<=y0: continue
        xx,yy=np.meshgrid(np.arange(x0,x1+1),np.arange(y0,y1+1))
        ax,ay=xs[0],ys[0]; bx,by=xs[1],ys[1]; cx,cy=xs[2],ys[2]
        den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
        if abs(den)<1e-6: continue
        a=((by-cy)*(xx-cx)+(cx-bx)*(yy-cy))/den; b=((cy-ay)*(xx-cx)+(ax-cx)*(yy-cy))/den; c=1-a-b
        ins=(a>=0)&(b>=0)&(c>=0)
        zz=a*dep[i,0]+b*dep[i,1]+c*dep[i,2]
        sub=zb[y0:y1+1,x0:x1+1]; up=ins&(zz<sub); sub[up]=zz[up]
        isub=img[y0:y1+1,x0:x1+1]; isub[up]=shade[i]
    return img
BG=backdrop(); ext=[-m,m,-m,m]

# ---- field grid in the SAME mm frame ----
Nx=Ny=260
xg=np.linspace(-m,m,Nx); yg=np.linspace(-m,m,Ny); X,Y=np.meshgrid(xg,yg); dx=xg[1]-xg[0]
# geometry MEASURED from the STL in the backdrop's own (centered, flipped) mm frame:
AX,VX=-4.4,3.5                                      # measured channel x
YGLO,YGHI=-21.0,16.0                                # gel-section (chamber) y-range (circle extent)
Rvar=np.where((Y>YGLO)&(Y<YGHI),0.9,1.2)           # 1.8mm MOLDED gel lumen; 2.4mm plastic connector
ytop,ybot=32.0,-33.0                                # U-bend top / ports bottom (measured)
UXC=(AX+VX)/2.0; URAD=(VX-AX)/2.0
chA=(np.abs(X-AX)<Rvar)&(Y>ybot)&(Y<ytop)
chV=(np.abs(X-VX)<Rvar)&(Y>ybot)&(Y<ytop)
ub=(np.abs(np.hypot(X-UXC,Y-ytop)-URAD)<1.2)&(Y>=ytop-0.5)
chan=chA|chV|ub
cham=((X-0.0)/18.7)**2+((Y-(-2.61))/18.7)**2<1.0    # chamber CIRCLE: centre (0,-2.61), radius 18.7 (meas.)
gel=cham&~chan                                      # gel fills the FULL chamber cross-section
# (gravity is along the ~20mm DEPTH, into the page; the ~70% fill + wells-down is in depth)
Part=np.interp(Y,[ybot,ytop],[9.26,1.90]); Pven=np.interp(Y,[ybot,ytop],[1.33,1.90])
def bc(j,i):
    if chA[j,i]: return Part[j,i]
    if chV[j,i]: return Pven[j,i]
    if ub[j,i]:  return 1.90
    return None
idx=-np.ones((Ny,Nx),int); k=0
for j in range(Ny):
    for i in range(Nx):
        if gel[j,i]: idx[j,i]=k; k+=1
A=sp.lil_matrix((k,k)); b=np.zeros(k)
for j in range(Ny):
    for i in range(Nx):
        if idx[j,i]<0: continue
        mm=idx[j,i]; diag=0
        for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
            ii,jj=i+di,j+dj
            if 0<=ii<Nx and 0<=jj<Ny:
                v=bc(jj,ii)
                if gel[jj,ii]: diag+=1; A[mm,idx[jj,ii]]=1
                elif v is not None: diag+=1; b[mm]-=v
        A[mm,mm]=-max(diag,1)
Ps=spla.spsolve(A.tocsr(),b); Pf=np.full((Ny,Nx),np.nan)
for j in range(Ny):
    for i in range(Nx):
        if idx[j,i]>=0: Pf[j,i]=Ps[idx[j,i]]
        elif chA[j,i]: Pf[j,i]=Part[j,i]
        elif chV[j,i]: Pf[j,i]=Pven[j,i]
        elif ub[j,i]: Pf[j,i]=1.90

# ---- velocities ----
Q=0.06e-6; d=1.8e-3; Ach=np.pi*d**2/4; vmean=Q/Ach*100.0; PEAK=5.0; Re_mean=1000*(vmean/100)*d/1e-3
# lumen: Poiseuille parabola across the LOCAL bore (fast 1.8mm gel, slower 2.4mm connector)
vmean_loc=vmean*(0.9/Rvar)**2                        # Q/A with local radius (1.8mm->vmean, 2.4mm->slower)
def lumen_profile(cxx):
    r=np.abs(X-cxx)/Rvar; return np.clip(2*(1-r**2),0,None)
Vlum=np.full((Ny,Nx),np.nan)
Vlum[chA]=(lumen_profile(AX)*vmean_loc)[chA]; Vlum[chV]=(lumen_profile(VX)*vmean_loc)[chV]
Vlum[ub]=vmean*(1.8/2.4)**2                          # wider U-bend bore -> slower flow (Q/A)
# gel poroelastic tissue speed: SHAPE ~ local ΔP (strain ∝ ΔP/E), SCALE anchored to the
# imaged optical-flow motion (~0.15 mm/s peak at the organoids). ~1000x slower than lumen,
# but nonzero -- this IS the displacement we measure, and ∝1/E (an elasticity effect).
GEL_VPEAK_MMPS = 0.15                                    # from imaging (amp map, px->mm->/s)
gel_tissue = np.nan_to_num(Pf)/np.nanmax(Pf)*GEL_VPEAK_MMPS*1e3   # micron/s, pattern ~ Pf
gel_tissue[~gel]=np.nan
gy,gx=np.gradient(-np.nan_to_num(Pf),dx);

def over(ax,F,cmap,vmax,label,vmin=0):
    ax.imshow(BG,extent=ext,origin="upper",cmap="gray",vmin=0,vmax=1.1)   # BG built in image convention -> origin upper
    im=ax.imshow(np.ma.masked_invalid(F),extent=ext,origin="lower",cmap=cmap,vmin=vmin,vmax=vmax,alpha=0.82)
    ax.set_xlim(-21,21); ax.set_ylim(-21,21); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")  # centered, square
    plt.colorbar(im,ax=ax,fraction=0.046,pad=0.02,label=label)
    return im

fig,ax=plt.subplots(1,3,figsize=(15.5,7.6))
over(ax[0],Pf,"RdBu_r",9.26,"ΔP amplitude (mmHg)",vmin=1.33)
sk=9; gxq=np.where(gel,gx,np.nan); gyq=np.where(gel,gy,np.nan)
ax[0].quiver(X[::sk,::sk],Y[::sk,::sk],gxq[::sk,::sk],gyq[::sk,::sk],color="k",scale=40,width=0.004,alpha=0.7)
ax[0].set_title("a  Pressure + trans-gel flow (model)",fontsize=10)
over(ax[1],Vlum*PEAK,"turbo",vmean*PEAK*2,"lumen velocity (cm/s), peak systole")
ax[1].set_title("b  Lumen velocity — Poiseuille (0 at wall, 2× at centre)",fontsize=10)
over(ax[2],gel_tissue,"magma",np.nanmax(gel_tissue)*1.0,"gel tissue speed (µm/s), imaging-anchored")
ax[2].set_title("c  Gel poroelastic velocity = imaged motion (~1000× slower than lumen, ∝1/E)",fontsize=9.5)
fig.suptitle("Top view down the gravity (depth) axis — gel fills the FULL chamber cross-section (fill & wells-down are in depth). "
             "1.8mm gel lumen, 2.4mm U-bend (slower). Velocities NOT constant: lumen parabolic; gel moves (poroelastic, ∝1/E)",
             y=1.0,fontsize=9.3)
fig.tight_layout(); fig.savefig(f"{S}/improved_field.png",dpi=145,bbox_inches="tight")
print("wrote improved_field.png; vmean=%.1f peak lumen centre=%.1f cm/s; gel tissue max=%.3f mm/s"%(vmean,vmean*PEAK*2,np.nanmax(gel_tissue)))

# ---------- TIME-RESOLVED ANIMATION (elasticity dynamics) ----------
import subprocess, imageio_ffmpeg
ph=np.linspace(0,1,56,endpoint=False)
wsys=np.exp(-((ph-0.26)/0.13)**2)-0.18*np.exp(-((ph-0.6)/0.2)**2); wsys=(wsys-wsys.min())/(wsys.max()-wsys.min())  # flow waveform 0..1
wdot=np.gradient(wsys); wdot=np.abs(wdot)/np.abs(wdot).max()                                                       # strain rate 0..1
Qwave=0.08+(PEAK-0.08)*wsys                                                                                        # lumen flow multiplier: diastole ~0.08x to systole PEAKx
bgrgb=np.repeat(np.nan_to_num(BG,nan=0.05)[...,None],3,2); bgrgb=bgrgb/np.nanmax(bgrgb)*0.5   # dark device so field pops
turbo=cm.turbo; magma=cm.magma
Hh,Ww=BG.shape
# map field grid (mm) onto the BG pixel grid
fi=((X-(-m))/(2*m)*(Ww-1)).astype(int); fj=((1-(Y-(-m))/(2*m))*(Hh-1)).astype(int)
lum_mask=chan & ~np.isnan(Vlum); gel_mask=gel
ff=imageio_ffmpeg.get_ffmpeg_exe(); mp4=f"{S}/improved_field_anim.mp4"
proc=subprocess.Popen([ff,"-y","-hide_banner","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
    "-s",f"{Ww}x{Hh}","-r","20","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","20",mp4],stdin=subprocess.PIPE)
vlum_pk=vmean*PEAK*2; Vlum0=np.nan_to_num(Vlum)
for t in range(len(ph)):
    frame=bgrgb.copy()
    # lumen: Poiseuille x instantaneous flow -> turbo
    lv=Vlum0*Qwave[t]/vlum_pk
    cols=turbo(np.clip(lv,0,1))[...,:3]
    for jj,ii,cc,lm in zip(fj[lum_mask],fi[lum_mask],cols[lum_mask],lv[lum_mask]):
        if lm>0.01: frame[jj,ii]=0.1*frame[jj,ii]+0.9*cc
    # gel: tissue speed ~ pattern x strain-rate(t) -> magma
    gt=np.nan_to_num(gel_tissue)/np.nanmax(gel_tissue)*wdot[t]
    gc=magma(np.clip(gt,0,1))[...,:3]
    for jj,ii,cc,gm in zip(fj[gel_mask],fi[gel_mask],gc[gel_mask],gt[gel_mask]):
        frame[jj,ii]=(1-0.85*gm)*frame[jj,ii]+0.85*gm*cc
    img8=(np.clip(frame,0,1)*255).astype(np.uint8)
    import cv2
    cv2.putText(img8,"phase %.2f  lumen flow + gel motion (poroelastic)"%ph[t],(12,24),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1,cv2.LINE_AA)
    bar=int(140*wsys[t]); cv2.rectangle(img8,(12,36),(12+bar,46),(80,200,255),-1); cv2.rectangle(img8,(12,36),(152,46),(200,200,200),1)
    proc.stdin.write(img8.tobytes())
proc.stdin.close(); proc.wait(); print("wrote",mp4)
pal=f"{S}/if.png"; gif=f"{S}/improved_field_anim.gif"
subprocess.run([ff,"-y","-hide_banner","-loglevel","error","-i",mp4,"-vf","fps=16,scale=720:-1:flags=lanczos,palettegen=max_colors=160",pal],check=True)
subprocess.run([ff,"-y","-hide_banner","-loglevel","error","-i",mp4,"-i",pal,"-lavfi","fps=16,scale=720:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3","-loop","0",gif],check=True)
print("wrote",gif,round(os.path.getsize(gif)/1e6,1),"MB")
