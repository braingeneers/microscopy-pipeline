#!/usr/bin/env python3
"""Voxelize the device STL into a SOLID mask (true mm frame), then locate the
gel-well cavity directly from the geometry. x-scanline parity fill with (y,z)
bucketing. Saves solid.npz (mask + axes) and diagnostic slice images."""
import struct, numpy as np, os, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S="/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad"
STL="/root/.claude/uploads/5a2c4c1a-7895-52df-afe5-098ca27a261b/0ca7f0ef-V_2.1_Two_Channel_U_Bend_2.stl"
with open(STL,'rb') as f:
    f.read(80); c=struct.unpack('<I',f.read(4))[0]; b=f.read(c*50)
T=np.frombuffer(b,np.uint8).reshape(c,50)[:,12:48].copy().view('<f4').reshape(c,3,3).astype(np.float64)
# true-frame axes (0.4 mm)
dx=0.4
x=np.arange(-18.6,18.6+dx,dx); y=np.arange(-39.0,33.7+dx,dx); z=np.arange(-3.7,17.2+dx,dx)
nx,ny,nz=len(x),len(y),len(z)
print("grid",nx,ny,nz,"=",nx*ny*nz)
# project triangles to (y,z); bucket by (y,z) cell of centroid-bbox
Ty=T[:,:,1]; Tz=T[:,:,2]; Tx=T[:,:,0]
ymin,ymax=Ty.min(1),Ty.max(1); zmin,zmax=Tz.min(1),Tz.max(1)
jlo=np.clip(((ymin-y[0])/dx).astype(int),0,ny-1); jhi=np.clip(((ymax-y[0])/dx).astype(int),0,ny-1)
klo=np.clip(((zmin-z[0])/dx).astype(int),0,nz-1); khi=np.clip(((zmax-z[0])/dx).astype(int),0,nz-1)
from collections import defaultdict
buck=defaultdict(list)
for t in range(c):
    for j in range(jlo[t],jhi[t]+1):
        for k in range(klo[t],khi[t]+1):
            buck[(j,k)].append(t)
print("buckets",len(buck))
# precompute 2D (y,z) triangle verts
ay,az=Ty[:,0],Tz[:,0]; by,bz=Ty[:,1],Tz[:,1]; cy2,cz=Ty[:,2],Tz[:,2]
solid=np.zeros((nx,ny,nz),bool)
# plane for x: x = (-(n_y*(y-x0y)+n_z*(z-x0z)) )/n_x  using triangle normal
N=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);
for j in range(ny):
    y0=y[j]
    for k in range(nz):
        z0=z[k]
        cand=buck.get((j,k))
        if not cand: continue
        xs=[]
        for t in cand:
            # point-in-triangle in (y,z)
            denom=((bz[t]-cz[t])*(ay[t]-cy2[t])+(cy2[t]-by[t])*(az[t]-cz[t]))
            if abs(denom)<1e-12: continue
            a=((bz[t]-cz[t])*(y0-cy2[t])+(cy2[t]-by[t])*(z0-cz[t]))/denom
            bb=((cz[t]-az[t])*(y0-cy2[t])+(ay[t]-cy2[t])*(z0-cz[t]))/denom
            cc=1-a-bb
            if a<-1e-9 or bb<-1e-9 or cc<-1e-9: continue
            nx_=N[t,0]
            if abs(nx_)<1e-12: continue
            xi=T[t,0,0]+( -(N[t,1]*(y0-T[t,0,1])+N[t,2]*(z0-T[t,0,2])) )/nx_
            xs.append(xi)
        if len(xs)<2: continue
        xs=np.sort(xs)
        # parity fill
        for a2 in range(0,len(xs)-1,2):
            i0=int(np.ceil((xs[a2]-x[0])/dx)); i1=int(np.floor((xs[a2+1]-x[0])/dx))
            if i1>=i0:
                solid[max(i0,0):min(i1+1,nx),j,k]=True
    if j%20==0: print("row",j,"/",ny)
np.savez_compressed(f"{S}/solid.npz",solid=solid,x=x,y=y,z=z)
print("solid frac",solid.mean(),"solid vox",solid.sum())
# ---- diagnostic slices ----
fig,ax=plt.subplots(2,3,figsize=(15,9))
# z-slices (horizontal, top view) at several depths
for a,zq in zip(ax[0],[0.0,6.0,12.0]):
    k=int((zq-z[0])/dx); a.imshow(solid[:,:,k].T,origin="lower",extent=[x[0],x[-1],y[0],y[-1]],cmap="gray",aspect="equal")
    a.set_title("z=%.1f  (solid=white)"%z[k]); a.axhline(-2.64,color="r",lw=.5); a.axvline(-4.4,color="c",lw=.5); a.axvline(3.5,color="y",lw=.5)
# y-slices (vertical)
for a,yq in zip(ax[1],[-2.64,-20,20]):
    j=int((yq-y[0])/dx); a.imshow(solid[:,j,:].T,origin="lower",extent=[x[0],x[-1],z[0],z[-1]],cmap="gray",aspect="equal")
    a.set_title("y=%.1f  (x-z, depth up)"%y[j])
fig.suptitle("STL solid voxelization — locate the gel well cavity (empty region inside walls)")
fig.tight_layout(); fig.savefig(f"{S}/solid_slices.png",dpi=120); print("wrote solid_slices.png")
