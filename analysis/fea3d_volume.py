#!/usr/bin/env python3
"""Smooth 3D volume renders of the bioreactor FEA: pressure and flow at several
angles / rotating / pulsing in time, plus an elasticity-aware Reynolds model
(the molded gel lumen dilates as it pulses, so Re ~ Q/D is partly self-damping).

Reuses the fea3d geometry (1.8mm molded gel lumens, 2.4mm plastic connectors,
GelMA 70% depth). Volume rendering = rotate the field (smooth interpolation) +
front-to-back alpha compositing, so the output is smooth, not voxel-pixelated.

    FIG_OUT=vol python analysis/fea3d_volume.py
"""
from __future__ import annotations
import os, subprocess, numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy.ndimage import rotate as ndrot, zoom, gaussian_filter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm
import imageio_ffmpeg

S = os.environ.get("FIG_OUT", "vol_out"); os.makedirs(S, exist_ok=True)
TAP_IN, TAP_MID, TAP_OUT = 9.26, 1.90, 1.33
AX, VX, RGEL, RCON = -4.4, 3.5, 0.9, 1.2
ytop, ybot = 32.0, -33.0; UXC = (AX+VX)/2; URAD = (VX-AX)/2
YGLO, YGHI = -21.0, 16.0; ZBOT, ZTOP, FILL = -8.0, 8.0, 0.70; ZFILL = ZBOT+FILL*(ZTOP-ZBOT)
CHCX, CHCY, CHR = 0.0, -2.61, 18.72        # measured chamber circle (diameter 37.4 mm)
Q, PEAK = 0.06e-6, 5.0
vmean = lambda d: Q/(np.pi*d**2/4)*100.0
nx, ny, nz = 58, 116, 40
x = np.linspace(-20,20,nx); y = np.linspace(-36,36,ny); z = np.linspace(-9,9,nz)
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
ingel = (Y > YGLO) & (Y < YGHI); Rvar = np.where(ingel, RGEL, RCON)
cham = (((X-CHCX)**2 + (Y-CHCY)**2) < CHR**2) & (Z > ZBOT) & (Z < ZFILL)
lumA = (np.hypot(X-AX,Z) < Rvar) & (Y>ybot) & (Y<ytop)
lumV = (np.hypot(X-VX,Z) < Rvar) & (Y>ybot) & (Y<ytop)
ub = (np.hypot(np.hypot(X-UXC,Y-ytop)-URAD,Z) < RCON) & (Y>=ytop)
lum = lumA | lumV | ub; gel = cham & ~lum
Part = np.interp(Y,[ybot,ytop],[TAP_IN,TAP_MID]); Pven = np.interp(Y,[ybot,ytop],[TAP_OUT,TAP_MID])
def bc(i,j,k):
    if lumA[i,j,k]: return Part[i,j,k]
    if lumV[i,j,k]: return Pven[i,j,k]
    if ub[i,j,k]:   return TAP_MID
    return None
idx=-np.ones((nx,ny,nz),int); c=0; I=np.where(gel)
for i,j,k in zip(*I): idx[i,j,k]=c; c+=1
A=sp.lil_matrix((c,c)); b=np.zeros(c)
for i,j,k in zip(*I):
    m=idx[i,j,k]; diag=0
    for di,dj,dk in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
        ii,jj,kk=i+di,j+dj,k+dk
        if 0<=ii<nx and 0<=jj<ny and 0<=kk<nz:
            if gel[ii,jj,kk]: diag+=1; A[m,idx[ii,jj,kk]]=1
            else:
                v=bc(ii,jj,kk)
                if v is not None: diag+=1; b[m]-=v
    A[m,m]=-max(diag,1)
P,_=spla.cg(A.tocsr(),b,rtol=1e-6,maxiter=3000)
Pf=np.full((nx,ny,nz),np.nan)
for n,(i,j,k) in enumerate(zip(*I)): Pf[i,j,k]=P[n]
# fill lumens for the pressure volume (continuous field)
Pfull=Pf.copy(); Pfull[lumA]=Part[lumA]; Pfull[lumV]=Pven[lumV]; Pfull[ub]=TAP_MID
# velocity (local-bore Poiseuille, peak systole)
d_loc=2*Rvar*1e-3; vml=Q/(np.pi*(d_loc/2)**2)*100.0
rA=np.hypot(X-AX,Z); rV=np.hypot(X-VX,Z)
Vf=np.zeros((nx,ny,nz))
Vf[lumA]=(2*vml*PEAK*np.clip(1-(rA/Rvar)**2,0,None))[lumA]
Vf[lumV]=(2*vml*PEAK*np.clip(1-(rV/Rvar)**2,0,None))[lumV]
Vf[ub]=vmean(2.4e-3)*PEAK
print("solved; gel voxels",c)

# ---------- smooth volume renderer ----------
UP = 1.7
def prep(vol, mask):
    v = zoom(np.nan_to_num(vol), UP, order=1); a = zoom(mask.astype(float), UP, order=1)
    return gaussian_filter(v,0.8), np.clip(gaussian_filter(a,0.8),0,1)

def render(valn, alpha, elev, azim, cmap, W=600):
    # rotate volume so the view direction becomes +z (axis 2), then composite
    v = ndrot(valn, azim, axes=(0,2), reshape=True, order=1, cval=0, mode="constant")
    a = ndrot(alpha, azim, axes=(0,2), reshape=True, order=1, cval=0, mode="constant")
    v = ndrot(v, elev, axes=(1,2), reshape=True, order=1, cval=0, mode="constant")
    a = ndrot(a, elev, axes=(1,2), reshape=True, order=1, cval=0, mode="constant")
    H0,W0,D = v.shape
    img = np.ones((H0,W0,3)); acc = np.zeros((H0,W0))
    cmp = cmap(np.clip(v,0,1))[...,:3]                 # (H0,W0,D,3)
    for k in range(D):                                 # back(k=0)->front
        ak = a[:,:,k]*(1-acc)
        img = img*(1-ak[...,None]) + cmp[:,:,k,:]*ak[...,None]
        acc = acc + ak
    # display: rows=y (axis1) up, cols=x (axis0)
    out = np.transpose(img,(1,0,2))[::-1]
    return out

norm = plt.Normalize(1.33, 9.26); Pn = np.where(np.isnan(Pfull), 0, (Pfull-1.33)/(9.26-1.33))
alphaP = gel*0.05 + lum*0.12                           # gel translucent, lumens a bit more
Pn_u, aP_u = prep(np.where(np.isnan(Pfull),1.33,Pfull), None) if False else (None,None)
Pn_u = gaussian_filter(zoom(Pn,UP,order=1),0.8); aP_u = np.clip(gaussian_filter(zoom(alphaP,UP,order=1),0.8),0,1)
vmax_v = float(np.nanmax(Vf)); Vn = Vf/vmax_v
Vn_u = gaussian_filter(zoom(Vn,UP,order=1),0.8); aV_u = np.clip(gaussian_filter(zoom((lum*0.5).astype(float),UP,order=1),0.9),0,1)

ANG = [(16,-38),(12,35),(26,-80),(6,-150)]
def panel(fname, valn_u, alpha_u, cmap, vmin, vmax, label, title):
    fig,ax=plt.subplots(1,4,figsize=(16,5.4))
    for a_,(el,az) in zip(ax,ANG):
        a_.imshow(render(valn_u,alpha_u,el,az,cmap)); a_.axis("off"); a_.set_title("elev %d azim %d"%(el,az),fontsize=9)
    sm=cm.ScalarMappable(cmap=cmap,norm=plt.Normalize(vmin,vmax)); fig.colorbar(sm,ax=ax,fraction=0.012,pad=0.02,label=label)
    fig.suptitle(title,y=1.0,fontsize=12); fig.savefig(f"{S}/{fname}",dpi=140,bbox_inches="tight"); print("wrote",fname); plt.close(fig)

panel("vol_pressure.png", Pn_u, aP_u, cm.RdBu_r, 1.33, 9.26, "ΔP (mmHg)",
      "3D trans-gel pressure — smooth volume (1.8mm molded gel lumens, 70% GelMA fill)")
panel("vol_flow.png", Vn_u, aV_u, cm.turbo, 0, vmax_v, "velocity (cm/s), peak systole",
      "3D perfusate velocity — smooth volume (fast 1.8mm gel lumen, slower 2.4mm connector)")

# ---------- rotating + pulsing animations ----------
ph = np.linspace(0,1,60,endpoint=False)
wsys = np.exp(-((ph-0.26)/0.13)**2)-0.18*np.exp(-((ph-0.6)/0.2)**2); wsys=(wsys-wsys.min())/(wsys.max()-wsys.min())
ff=imageio_ffmpeg.get_ffmpeg_exe()
def animate(name, base_valn_u, alpha_u, cmap, pulse_scale):
    mp4=f"{S}/{name}.mp4"; H=W=560
    proc=subprocess.Popen([ff,"-y","-hide_banner","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","%dx%d"%(W,H),"-r","20","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","20",mp4],stdin=subprocess.PIPE)
    for t in range(len(ph)):
        sc = pulse_scale(wsys[t])
        im = render(np.clip(base_valn_u*sc,0,1), alpha_u, 16, -180+360*t/len(ph), cmap, W=W)
        im8=(np.clip(im,0,1)*255).astype(np.uint8)
        from PIL import Image
        im8=np.array(Image.fromarray(im8).resize((W,H)))
        import cv2
        cv2.rectangle(im8,(12,12),(12+int(120*wsys[t]),22),(90,160,230),-1); cv2.rectangle(im8,(12,12),(132,22),(200,200,200),1)
        proc.stdin.write(im8.tobytes())
    proc.stdin.close(); proc.wait()
    pal=f"{S}/p.png"; gif=f"{S}/{name}.gif"
    subprocess.run([ff,"-y","-hide_banner","-loglevel","error","-i",mp4,"-vf","fps=16,scale=460:-1:flags=lanczos,palettegen=max_colors=128",pal],check=True)
    subprocess.run([ff,"-y","-hide_banner","-loglevel","error","-i",mp4,"-i",pal,"-lavfi","fps=16,scale=460:-1:flags=lanczos[q];[q][1:v]paletteuse=dither=bayer:bayer_scale=3","-loop","0",gif],check=True)
    print("wrote",gif,round(os.path.getsize(gif)/1e6,1),"MB")
# pressure pulses with w(t); flow pulses stronger (diastole->systole)
animate("vol_pressure_rot", Pn_u, aP_u, cm.RdBu_r, lambda w: 0.15+0.85*w)
animate("vol_flow_rot", Vn_u, aV_u, cm.turbo, lambda w: 0.08+0.92*w)

# ---------- elasticity-aware Reynolds in the lumen ----------
rho,mu=1000.,1e-3
Qt = Q*(0.1+(PEAK-0.1)*wsys)                           # flow over cycle
Plum = TAP_IN*wsys                                     # lumen pressure pulse (p2p scale)
BETA = 0.05                                            # ~5% peak dilation (ESTIMATE; confined-gel bound)
d_rigid = 1.8e-3; d_elastic = d_rigid*(1+BETA*wsys)
Re_rigid = 4*rho*Qt/(np.pi*d_rigid*mu)
Re_elastic = 4*rho*Qt/(np.pi*d_elastic*mu)
fig,ax=plt.subplots(1,2,figsize=(12,4.6))
ax[0].plot(ph,d_elastic*1e3,lw=2,color="#6f42c1"); ax[0].axhline(1.8,color="0.6",ls="--",lw=1,label="rigid 1.8 mm")
ax[0].set_xlabel("phase"); ax[0].set_ylabel("lumen diameter (mm)"); ax[0].set_title("a  Lumen dilates with the pulse (est. ~%d%% peak)"%(BETA*100),fontsize=10); ax[0].legend(fontsize=8); ax[0].grid(alpha=.2)
ax[1].plot(ph,Re_rigid,lw=2,color="0.4",label="rigid lumen"); ax[1].plot(ph,Re_elastic,lw=2.3,color="#d1242f",label="elastic (dilating)")
ax[1].set_xlabel("phase"); ax[1].set_ylabel("Reynolds (gel lumen)"); ax[1].set_title("b  Elasticity damps the systolic Re peak (Re ∝ Q/D)",fontsize=10); ax[1].legend(fontsize=8); ax[1].grid(alpha=.2)
fig.suptitle("Does elasticity move the lumen? Yes — the molded gel lumen dilates as it pulses, lowering peak Re vs a rigid tube",y=1.0,fontsize=11)
fig.tight_layout(); fig.savefig(f"{S}/reynolds_elastic.png",dpi=145,bbox_inches="tight"); print("wrote reynolds_elastic.png")
print("peak Re rigid %.0f vs elastic %.0f (%.0f%% lower)"%(Re_rigid.max(),Re_elastic.max(),100*(1-Re_elastic.max()/Re_rigid.max())))
