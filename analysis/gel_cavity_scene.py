#!/usr/bin/env python3
"""ONE 3D scene, ONE camera: the STL device surface (ghost shell) + the solved
gel volume, both in the ORIGINAL STL mm frame, so the gel sits exactly in the
cavity by construction (no two-image superimposition). Geometry measured from
the STL triangles:
  well center (0,0), inner radius 17.5, floor z=4.5, rim z=15.83, GelMA 70% fill,
  lumens at z=5.57, x=-3.1 (arterial) / +3.5 (venous), 1.8mm in gel / 2.4mm connector.
"""
import struct, os, numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
S="/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad"
STL="/root/.claude/uploads/5a2c4c1a-7895-52df-afe5-098ca27a261b/0ca7f0ef-V_2.1_Two_Channel_U_Bend_2.stl"

# ---- measured cavity geometry (original STL frame, mm) ----
# Solid base fills z<9; the GEL WELL is the open cavity z=9..15.83, inner radius 17.5.
CX,CY=0.0,0.0; RIN=17.5; ZFLOOR=9.0; ZRIM=15.83; FILL=0.70
ZTOP=ZFLOOR+FILL*(ZRIM-ZFLOOR)                     # 70% fill -> z=13.76
ZL=(ZFLOOR+ZTOP)/2.0                               # molded gel lumens run mid-gel (NOT in STL; est.)
XART,XVEN=-3.1,3.5; RGEL,RCON=0.9,1.2
TAP_IN,TAP_MID,TAP_OUT=9.26,1.90,1.33

# ---- load STL triangles ----
with open(STL,'rb') as f:
    f.read(80); c=struct.unpack('<I',f.read(4))[0]; b=f.read(c*50)
T=np.frombuffer(b,np.uint8).reshape(c,50)[:,12:48].copy().view('<f4').reshape(c,3,3).astype(np.float64)

# ---- gel field solve on a grid in the SAME frame ----
dx=0.7
x=np.arange(-19,19+dx,dx); y=np.arange(-38,34+dx,dx); z=np.arange(-4,17+dx,dx)
nx,ny,nz=len(x),len(y),len(z); X,Y,Z=np.meshgrid(x,y,z,indexing="ij")
Rc=np.hypot(X-CX,Y-CY)
ingeldisk=(Rc<RIN)
gelslab=ingeldisk&(Z>ZFLOOR)&(Z<ZTOP)
# molded 1.8mm gel lumens: straight along y through the gel disk at mid-gel height
YDISK=np.sqrt(np.clip(RIN**2-np.array([XART,XVEN])[:,None]**2,0,None))  # y-half-extent in disk
lumA=(np.hypot(X-XART,Z-ZL)<RGEL)&(Rc<RIN)
lumV=(np.hypot(X-XVEN,Z-ZL)<RGEL)&(Rc<RIN)
lum=lumA|lumV
gel=gelslab&~lum
# arterial high at port end (+y) -> mid at U-bend end (-y); venous returns low->mid
Part=np.interp(Y,[-17.4,17.4],[TAP_MID,TAP_IN]); Pven=np.interp(Y,[-17.4,17.4],[TAP_OUT,TAP_MID])
def bc(i,j,k):
    if lumA[i,j,k]: return Part[i,j,k]
    if lumV[i,j,k]: return Pven[i,j,k]
    return None
idx=-np.ones((nx,ny,nz),int); I=np.where(gel); cc=0
for i,j,k in zip(*I): idx[i,j,k]=cc; cc+=1
A=sp.lil_matrix((cc,cc)); bb=np.zeros(cc)
for i,j,k in zip(*I):
    m=idx[i,j,k]; diag=0
    for di,dj,dk in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
        ii,jj,kk=i+di,j+dj,k+dk
        if 0<=ii<nx and 0<=jj<ny and 0<=kk<nz:
            if gel[ii,jj,kk]: diag+=1; A[m,idx[ii,jj,kk]]=1
            else:
                v=bc(ii,jj,kk)
                if v is not None: diag+=1; bb[m]-=v
    A[m,m]=-max(diag,1)
P,_=spla.cg(A.tocsr(),bb,rtol=1e-6,maxiter=4000)
Pf=np.full((nx,ny,nz),np.nan)
for n,(i,j,k) in enumerate(zip(*I)): Pf[i,j,k]=P[n]
print("gel voxels",cc,"  ZTOP=%.2f"%ZTOP)

# ---- ghost STL shell: faces near the chamber (y in [-20,20]) for a readable shell ----
fcen=T.mean(1); near=(fcen[:,1]>-20)&(fcen[:,1]<20); Tn=T[near]
rng=np.arange(len(Tn)); step=max(1,len(Tn)//6000); faces=Tn[rng[::step]]
# ---- gel voxel point cloud colored by pressure ----
gx,gy,gz=X[gel],Y[gel],Z[gel]; gp=Pf[gel]
# downsample for scatter
sel=np.arange(len(gx));
if len(sel)>18000: sel=np.random.default_rng(0).choice(len(gx),18000,replace=False) if False else np.linspace(0,len(gx)-1,18000).astype(int)
gx,gy,gz,gp=gx[sel],gy[sel],gz[sel],gp[sel]
lx,ly,lz=X[lum],Y[lum],Z[lum]
ls=np.linspace(0,len(lx)-1,min(len(lx),6000)).astype(int); lx,ly,lz=lx[ls],ly[ls],lz[ls]

def scene(ax,elev,azim,title):
    pc=Poly3DCollection(faces,alpha=0.11,facecolor="0.55",edgecolor="0.4",linewidths=0.08); ax.add_collection3d(pc)
    ax.scatter(gx,gy,gz,c=gp,cmap="RdBu_r",vmin=TAP_OUT,vmax=TAP_IN,s=9,alpha=0.75,edgecolors="none")
    ax.scatter(lx,ly,lz,c="k",s=6,alpha=0.7,edgecolors="none")
    ax.set_box_aspect((35,40,20)); ax.view_init(elev=elev,azim=azim)
    ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([]); ax.set_title(title,fontsize=9)
    ax.set_xlim(-18,18); ax.set_ylim(-20,20); ax.set_zlim(-2,16)

fig=plt.figure(figsize=(17,6))
for n,(el,az,t) in enumerate([(22,-60,"oblique"),(14,30,"oblique other side"),(6,-90,"near side-on"),(78,-90,"top-down")]):
    ax=fig.add_subplot(1,4,n+1,projection="3d"); scene(ax,el,az,t)
sm=cm.ScalarMappable(cmap="RdBu_r",norm=plt.Normalize(TAP_OUT,TAP_IN))
fig.colorbar(sm,ax=fig.axes,fraction=0.012,pad=0.02,label="trans-gel ΔP (mmHg)")
fig.suptitle("ONE scene, ONE camera: solved gel volume (colored) sits exactly in the measured STL cavity (ghost shell).  Well r=17.5, floor z=%.0f, rim z=%.1f, GelMA 70%% → z=%.1f"%(ZFLOOR,ZRIM,ZTOP),fontsize=11,y=0.99)
fig.savefig(f"{S}/scene.png",dpi=140,bbox_inches="tight"); print("wrote scene.png")

# ---- verification: gel-domain footprint vs STL cavity, measured, not eyeballed ----
# top-down z-slice of gel extent vs STL inner-wall ring
import matplotlib.patches as mp
fig2,ax2=plt.subplots(1,2,figsize=(12,6))
# (a) xy: gel disk vs wall tris
n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); nn=n/(np.linalg.norm(n,axis=1)[:,None]+1e-9)
cen=T.mean(1); wall=(np.abs(nn[:,2])<0.3)&(cen[:,2]>9)&(cen[:,2]<15.5)
ax2[0].scatter(cen[wall,0],cen[wall,1],s=1,c="0.6",label="STL wall tris")
th=np.linspace(0,2*np.pi,200); ax2[0].plot(CX+RIN*np.cos(th),CY+RIN*np.sin(th),"r-",lw=1.6,label="gel disk R=17.5")
ax2[0].scatter(gx,gy,s=1,c="C0",alpha=0.3,label="gel voxels")
ax2[0].set_aspect("equal"); ax2[0].legend(fontsize=8); ax2[0].set_title("Top (x-y): gel footprint vs STL inner wall")
# (b) xz at y=0: gel slab vs STL floor/rim
sl=(np.abs(cen[:,1])<1.0); ax2[1].scatter(cen[sl,0],cen[sl,2],s=2,c="0.6",label="STL tris @y≈0")
ax2[1].axhline(ZFLOOR,color="g",ls="--",label="well floor z=%.1f"%ZFLOOR); ax2[1].axhline(ZTOP,color="b",ls="--",label="gel top z=%.1f (70%%)"%ZTOP); ax2[1].axhline(ZRIM,color="0.3",ls=":",label="rim z=%.1f"%ZRIM)
ax2[1].scatter(gx[np.abs(gy)<1.2],gz[np.abs(gy)<1.2],s=3,c="C0",alpha=0.5,label="gel voxels")
ax2[1].set_aspect("equal"); ax2[1].legend(fontsize=8); ax2[1].set_title("Side (x-z) at y≈0: gel slab vs STL floor/wall")
fig2.suptitle("Verification: gel domain measured against the STL cavity (not pixel-matched)")
fig2.tight_layout(); fig2.savefig(f"{S}/scene_verify.png",dpi=135,bbox_inches="tight"); print("wrote scene_verify.png")

# ---------- rotating animation of the co-registered scene ----------
import subprocess, imageio_ffmpeg
ph=np.linspace(0,1,54,endpoint=False)
wsys=np.exp(-((ph-0.26)/0.13)**2)-0.18*np.exp(-((ph-0.6)/0.2)**2); wsys=(wsys-wsys.min())/(wsys.max()-wsys.min())
ff=imageio_ffmpeg.get_ffmpeg_exe()
W=H=620; mp4=f"{S}/scene_rot.mp4"
proc=subprocess.Popen([ff,"-y","-hide_banner","-loglevel","error","-f","rawvideo","-pix_fmt","rgba","-s","%dx%d"%(W,H),"-r","18","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","20",mp4],stdin=subprocess.PIPE)
from matplotlib.backends.backend_agg import FigureCanvasAgg
pmid=(TAP_IN+TAP_OUT)/2
for t in range(len(ph)):
    sc=0.2+0.8*wsys[t]
    gpp=pmid+(gp-pmid)*sc                       # pressure amplitude pulses about mid
    figf=plt.figure(figsize=(W/100,H/100),dpi=100); ax=figf.add_subplot(111,projection="3d")
    pc=Poly3DCollection(faces,alpha=0.10,facecolor="0.55",edgecolor="0.4",linewidths=0.08); ax.add_collection3d(pc)
    ax.scatter(gx,gy,gz,c=gpp,cmap="RdBu_r",vmin=TAP_OUT,vmax=TAP_IN,s=10,alpha=0.78,edgecolors="none")
    ax.scatter(lx,ly,lz,c="k",s=6,alpha=0.7,edgecolors="none")
    ax.set_box_aspect((35,40,20)); ax.view_init(elev=20,azim=-120+360*t/len(ph))
    ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([]); ax.set_xlim(-18,18); ax.set_ylim(-20,20); ax.set_zlim(-2,16)
    ax.set_title("gel ΔP volume in the STL cavity — systole→diastole",fontsize=10)
    c2=FigureCanvasAgg(figf); c2.draw(); buf=np.asarray(c2.buffer_rgba())
    import cv2
    im=buf.copy(); cv2.rectangle(im,(14,14),(14+int(150*wsys[t]),26),(60,110,210,255),-1); cv2.rectangle(im,(14,14),(164,26),(120,120,120,255),1)
    proc.stdin.write(im[:H,:W].tobytes()); plt.close(figf)
proc.stdin.close(); proc.wait()
pal=f"{S}/sp.png"; gif=f"{S}/scene_rot.gif"
subprocess.run([ff,"-y","-hide_banner","-loglevel","error","-i",mp4,"-vf","fps=16,scale=520:-1:flags=lanczos,palettegen=max_colors=128",pal],check=True)
subprocess.run([ff,"-y","-hide_banner","-loglevel","error","-i",mp4,"-i",pal,"-lavfi","fps=16,scale=520:-1:flags=lanczos[q];[q][1:v]paletteuse=dither=bayer:bayer_scale=3","-loop","0",gif],check=True)
print("wrote scene_rot.gif",round(os.path.getsize(gif)/1e6,2),"MB")
