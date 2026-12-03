#!/usr/bin/env python3
"""3D trans-gel field FEA for the two-channel U-bend bioreactor.

Solves the pressure field in the chamber VOLUME (3D Laplace/Darcy) with the
1.8 mm gel lumens and 2.4 mm U-bend as 3D tubes carrying sensor-anchored
boundary pressures (arterial 9.26 -> U-bend 1.90 -> venous 1.33 mmHg p2p).
Gravity is along z (the ~20 mm depth); geometry is measured from the STL.

Outputs (FIG_OUT dir): isosurfaces, z-collapsed top-view fields (pressure /
velocity / Reynolds -- the field is nearly uniform in depth, so a top view is
faithful), an oblique colored volume, and a rotating animation.

    FIG_OUT=sim python analysis/fea3d.py
"""
from __future__ import annotations
import os, subprocess, numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy.ndimage import distance_transform_edt, gaussian_filter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes
import imageio_ffmpeg

S = os.environ.get("FIG_OUT", "fig_out"); os.makedirs(S, exist_ok=True)
TAP_IN, TAP_MID, TAP_OUT = 9.26, 1.90, 1.33
AX, VX, RL, RUB = -4.4, 3.5, 0.9, 1.2          # measured channel x; 1.8mm lumen, 2.4mm U-bend
ytop, ybot = 32.0, -33.0; UXC = (AX+VX)/2; URAD = (VX-AX)/2
Q, D, PEAK = 0.06e-6, 1.8e-3, 5.0
vmean = Q/(np.pi*D**2/4)*100.0; Re_lum = 1000*(vmean*PEAK/100)*D/1e-3

nx, ny, nz = 58, 116, 40
x = np.linspace(-20, 20, nx); y = np.linspace(-36, 36, ny); z = np.linspace(-9, 9, nz)
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
cham = ((X/18.5)**2 + ((Y+2.6)/15.0)**2 < 1.0) & (np.abs(Z) < 8.0)
lumA = (np.hypot(X-AX, Z) < RL) & (Y > ybot) & (Y < ytop)
lumV = (np.hypot(X-VX, Z) < RL) & (Y > ybot) & (Y < ytop)
ub = (np.hypot(np.hypot(X-UXC, Y-ytop)-URAD, Z) < RUB) & (Y >= ytop)
lum = lumA | lumV | ub; gel = cham & ~lum
Part = np.interp(Y, [ybot, ytop], [TAP_IN, TAP_MID]); Pven = np.interp(Y, [ybot, ytop], [TAP_OUT, TAP_MID])

def bc(i, j, k):
    if lumA[i, j, k]: return Part[i, j, k]
    if lumV[i, j, k]: return Pven[i, j, k]
    if ub[i, j, k]:   return TAP_MID
    return None

idx = -np.ones((nx, ny, nz), int); c = 0; I = np.where(gel)
for i, j, k in zip(*I): idx[i, j, k] = c; c += 1
print("3D gel voxels:", c)
A = sp.lil_matrix((c, c)); b = np.zeros(c)
for i, j, k in zip(*I):
    m = idx[i, j, k]; diag = 0
    for di, dj, dk in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
        ii, jj, kk = i+di, j+dj, k+dk
        if 0 <= ii < nx and 0 <= jj < ny and 0 <= kk < nz:
            if gel[ii, jj, kk]: diag += 1; A[m, idx[ii, jj, kk]] = 1
            else:
                v = bc(ii, jj, kk)
                if v is not None: diag += 1; b[m] -= v
    A[m, m] = -max(diag, 1)
P, info = spla.cg(A.tocsr(), b, rtol=1e-6, maxiter=3000); print("cg", info)
Pf = np.full((nx, ny, nz), np.nan)
for n, (i, j, k) in enumerate(zip(*I)): Pf[i, j, k] = P[n]

# velocity (3D Poiseuille in lumens; gel ~0) and Reynolds
rA = np.hypot(X-AX, Z); rV = np.hypot(X-VX, Z)
Vf = np.zeros((nx, ny, nz))
Vf[lumA] = (2*vmean*PEAK*np.clip(1-(rA/RL)**2, 0, None))[lumA]
Vf[lumV] = (2*vmean*PEAK*np.clip(1-(rV/RL)**2, 0, None))[lumV]
Vf[ub] = vmean*PEAK*(D/2.4e-3*1e3/1000*1000)**0  # placeholder set below
Vf[ub] = vmean*PEAK*(1.8/2.4)**2
Ref = np.zeros((nx, ny, nz))
Ref[lumA | lumV] = Re_lum; Ref[ub] = Re_lum*(1.8/2.4)        # Re ~ 1/D at fixed Q

# fill pressure through lumens + nearest-extrapolate for isosurfaces
Pfull = Pf.copy(); Pfull[lumA] = Part[lumA]; Pfull[lumV] = Pven[lumV]; Pfull[ub] = TAP_MID
defd = ~np.isnan(Pfull)
ind = distance_transform_edt(~defd, return_distances=False, return_indices=True)
Pfill = gaussian_filter(Pfull[tuple(ind)], 0.8)
device = cham | lum
sx, sy, sz = x[1]-x[0], y[1]-y[0], z[1]-z[0]

def iso_tris(level):
    verts, faces, *_ = marching_cubes(Pfill, level=level, spacing=(sx, sy, sz))
    verts = verts + np.array([x[0], y[0], z[0]])
    # keep triangles whose centroid is inside the device
    ctr = verts[faces].mean(1)
    gi = np.clip(((ctr[:,0]-x[0])/sx).astype(int), 0, nx-1)
    gj = np.clip(((ctr[:,1]-y[0])/sy).astype(int), 0, ny-1)
    gk = np.clip(((ctr[:,2]-z[0])/sz).astype(int), 0, nz-1)
    keep = device[gi, gj, gk]
    return verts, faces[keep]

ISO = [3.0, 5.0, 7.0]; cmap = cm.RdBu_r; norm = plt.Normalize(1.33, 9.26)
iso_data = [(lv, *iso_tris(lv)) for lv in ISO]
lx, ly, lz = X[lum], Y[lum], Z[lum]

def draw_iso(ax, alpha=0.5):
    for lv, verts, faces in iso_data:
        pc = Poly3DCollection(verts[faces], alpha=alpha, facecolor=cmap(norm(lv)), edgecolor="none")
        ax.add_collection3d(pc)
    ax.scatter(lx, ly, lz, c="0.15", s=2, alpha=0.35, edgecolors="none")
    ax.set_xlim(-20,20); ax.set_ylim(-36,36); ax.set_zlim(-12,12)
    ax.set_box_aspect((40,72,24)); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

# ---- isosurface figure (oblique) ----
fig = plt.figure(figsize=(16,5.8))
for n,(el,az) in enumerate([(24,-58),(16,34),(6,-92)]):
    ax = fig.add_subplot(1,3,n+1,projection="3d"); draw_iso(ax); ax.view_init(elev=el,azim=az)
    ax.set_title("iso ΔP = 3 / 5 / 7 mmHg  (elev %d azim %d)"%(el,az),fontsize=9)
sm=cm.ScalarMappable(cmap=cmap,norm=norm); fig.colorbar(sm,ax=fig.axes,fraction=0.015,pad=0.02,label="trans-gel ΔP (mmHg)")
fig.suptitle("3D trans-gel pressure FEA — isosurfaces (chamber volume, 1.8mm lumens + 2.4mm U-bend)",y=1.0,fontsize=11)
fig.savefig(f"{S}/fea3d_iso.png",dpi=140,bbox_inches="tight"); print("wrote fea3d_iso.png")

# ---- top-view fields (z-mid; field ~uniform in depth) ----
kz = nz//2
cham_xy = cham[:,:,kz] | lum[:,:,kz]
def topfield(F, cmap_, label, title, vmin, vmax, ax):
    M = np.where(cham_xy, F[:,:,kz], np.nan)
    im = ax.imshow(np.ma.masked_invalid(M).T, extent=[x[0],x[-1],y[0],y[-1]], origin="lower",
                   cmap=cmap_, vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_title(title,fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im,ax=ax,fraction=0.046,pad=0.02,label=label)
fig,ax=plt.subplots(1,3,figsize=(14,6.6))
topfield(Pf, "RdBu_r","ΔP (mmHg)","a  Pressure (top view)",1.33,9.26,ax[0])
topfield(Vf, "turbo","velocity (cm/s)","b  Velocity — peak systole (gel~0)",0,2*vmean*PEAK,ax[1])
topfield(Ref,"inferno","Reynolds","c  Reynolds — peak systole",0,Re_lum*1.05,ax[2])
fig.suptitle("3D FEA, top view (looking down gravity/depth) — field is ~uniform through depth. 1.8mm lumen (fast) vs 2.4mm U-bend (slower)",y=0.98,fontsize=10)
fig.tight_layout(); fig.savefig(f"{S}/fea3d_top.png",dpi=145,bbox_inches="tight"); print("wrote fea3d_top.png")

# ---- oblique colored volume (no slices): alpha voxel cloud ----
fig=plt.figure(figsize=(8,7)); ax=fig.add_subplot(111,projection="3d")
gp=Pf[gel]; gx,gy,gz=X[gel],Y[gel],Z[gel]
ax.scatter(gx,gy,gz,c=gp,cmap="RdBu_r",vmin=1.33,vmax=9.26,s=9,alpha=0.1,edgecolors="none")
ax.set_box_aspect((40,72,24)); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.view_init(22,-58)
sm=cm.ScalarMappable(cmap="RdBu_r",norm=norm); fig.colorbar(sm,ax=ax,fraction=0.03,pad=0.02,label="ΔP (mmHg)")
ax.set_title("3D pressure volume (no slices) — oblique",fontsize=10)
fig.savefig(f"{S}/fea3d_volume.png",dpi=140,bbox_inches="tight"); print("wrote fea3d_volume.png")

# ---- rotating animation of the isosurfaces ----
ff=imageio_ffmpeg.get_ffmpeg_exe(); mp4=f"{S}/fea3d_rotate.mp4"
import matplotlib.animation as _
frames=48; W=720; H=620
proc=subprocess.Popen([ff,"-y","-hide_banner","-loglevel","error","-f","rawvideo","-pix_fmt","rgba",
    "-s","%dx%d"%(W,H),"-r","20","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","20",mp4],stdin=subprocess.PIPE)
figA=plt.figure(figsize=(W/100,H/100),dpi=100); axA=figA.add_subplot(111,projection="3d")
for t in range(frames):
    axA.clear(); draw_iso(axA,alpha=0.45); axA.view_init(elev=18,azim=-180+360*t/frames)
    axA.set_title("3D trans-gel ΔP isosurfaces (3/5/7 mmHg)",fontsize=9)
    figA.canvas.draw(); buf=np.asarray(figA.canvas.buffer_rgba()); proc.stdin.write(buf.tobytes())
proc.stdin.close(); proc.wait(); print("wrote",mp4)
pal=f"{S}/r.png"; gif=f"{S}/fea3d_rotate.gif"
subprocess.run([ff,"-y","-hide_banner","-loglevel","error","-i",mp4,"-vf","fps=16,scale=560:-1:flags=lanczos,palettegen=max_colors=120",pal],check=True)
subprocess.run([ff,"-y","-hide_banner","-loglevel","error","-i",mp4,"-i",pal,"-lavfi","fps=16,scale=560:-1:flags=lanczos[q];[q][1:v]paletteuse=dither=bayer:bayer_scale=3","-loop","0",gif],check=True)
print("wrote",gif,round(os.path.getsize(gif)/1e6,1),"MB")
