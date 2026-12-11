import struct, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os, sys
# usage: python analysis/stl_render.py [device.stl]   (FIG_OUT env sets output dir)
S = os.environ.get("FIG_OUT", "fig_out"); os.makedirs(S, exist_ok=True)
STL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("STL_PATH", "bioreactor.stl")

def load(p):
    with open(p,'rb') as f:
        f.read(80); cnt=struct.unpack('<I',f.read(4))[0]; buf=f.read(cnt*50)
    T=np.empty((cnt,3,3),np.float32)
    data=np.frombuffer(buf,dtype=np.uint8).reshape(cnt,50)
    fl=data[:,12:48].copy().view('<f4').reshape(cnt,3,3)   # skip normal(12B), 3 verts
    return fl
T=load(STL); print("tris",len(T))
V=T.reshape(-1,3); cen=(V.min(0)+V.max(0))/2; T=T-cen
rad=np.linalg.norm(T.reshape(-1,3),axis=1).max()

def rot(az,el):
    a,e=np.radians(az),np.radians(el)
    Ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    Rx=np.array([[1,0,0],[0,np.cos(e),-np.sin(e)],[0,np.sin(e),np.cos(e)]])
    return Rx@Ry

def render(az,el,W=900,H=760,mode="clean",ymin=None,ymax=None):
    R=rot(az,el); P=T@R.T                      # (N,3,3) rotated
    n=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); ln=np.linalg.norm(n,axis=1)+1e-9; n=n/ln[:,None]
    light=np.array([-0.35,-0.45,0.82]); light/=np.linalg.norm(light)
    shade=np.clip(n@light,0,1)*0.8+0.2          # Lambert + ambient
    front=n[:,2]>-0.05                           # keep front-ish faces
    # screen coords
    sx=P[...,0]; sy=P[...,1]; sz=P[...,2]
    m=rad*1.08; px=(sx/m*0.5+0.5)*(W-1); py=(1-(sy/m*0.5+0.5))*(H-1)
    tri=np.stack([px,py],axis=2)                 # (N,3,2)
    depth=sz
    if mode=="clean":
        base=np.array([0.62,0.66,0.72])
        col=(base[None,:]*shade[:,None])
    else:                                         # gradient along flow axis (orig y)
        yc=(T[:,:,1].mean(1))                      # pre-rotation y = flow axis
        s=np.clip((ymax-yc)/(ymax-ymin),0,1)       # 0 at port(+y) .. 1 at U-bend(-y)
        pos=np.array([0.0,0.33,0.67,1.0]); amp=np.array([1.0,1.481,0.447,0.243])*8.87
        dp=np.interp(s,pos,amp)                    # imaging-anchored ΔP in mmHg
        cmap=cm.turbo; cc=cmap((dp-dp.min())/(dp.max()-dp.min()+1e-9))[:,:3]
        col=cc*shade[:,None]*0.85+0.1*shade[:,None,]
        render.dp=dp
    # z-buffer rasterize
    img=np.ones((H,W,3))*0.11; zb=np.full((H,W),1e9)
    order=np.where(front)[0]
    for i in order:
        xs=tri[i,:,0]; ys=tri[i,:,1]
        xmin,xmax=int(max(0,np.floor(xs.min()))),int(min(W-1,np.ceil(xs.max())))
        ymn,ymx=int(max(0,np.floor(ys.min()))),int(min(H-1,np.ceil(ys.max())))
        if xmax<=xmin or ymx<=ymn: continue
        xx,yy=np.meshgrid(np.arange(xmin,xmax+1),np.arange(ymn,ymx+1))
        x1_,y1_=xs[0],ys[0]; x2_,y2_=xs[1],ys[1]; x3_,y3_=xs[2],ys[2]
        den=(y2_-y3_)*(x1_-x3_)+(x3_-x2_)*(y1_-y3_)
        if abs(den)<1e-6: continue
        a=((y2_-y3_)*(xx-x3_)+(x3_-x2_)*(yy-y3_))/den
        b=((y3_-y1_)*(xx-x3_)+(x1_-x3_)*(yy-y3_))/den
        c=1-a-b
        inside=(a>=0)&(b>=0)&(c>=0)
        if not inside.any(): continue
        zz=a*depth[i,0]+b*depth[i,1]+c*depth[i,2]
        sub=zb[ymn:ymx+1,xmin:xmax+1]
        upd=inside&(zz<sub)
        sub[upd]=zz[upd]
        isub=img[ymn:ymx+1,xmin:xmax+1]; isub[upd]=col[i]
    return np.clip(img,0,1)

yc_all=T[:,:,1].mean(1); YMIN,YMAX=yc_all.min(),yc_all.max()
# clean: two angles
for az,el,tag in [(35,22,"a"),(-40,18,"b")]:
    im=render(az,el,mode="clean")
    plt.imsave(f"{S}/stl_clean_{tag}.png",im)
    print("clean",tag)
# gradient
im=render(35,22,mode="grad",ymin=YMIN,ymax=YMAX)
fig,ax=plt.subplots(figsize=(8,7)); ax.imshow(im); ax.axis("off")
dp=render.dp; sm=cm.ScalarMappable(cmap=cm.turbo,norm=plt.Normalize(dp.min(),dp.max()))
cb=fig.colorbar(sm,ax=ax,fraction=0.04,pad=0.02); cb.set_label("trans-gel ΔP (mmHg, imaging-anchored)")
ax.set_title("Pressure gradient on the device (port → U-bend)\nimaging-anchored, peak ~13 mmHg near the port",fontsize=10)
fig.savefig(f"{S}/stl_gradient.png",dpi=150,bbox_inches="tight"); print("gradient dp range",round(dp.min(),1),round(dp.max(),1))
