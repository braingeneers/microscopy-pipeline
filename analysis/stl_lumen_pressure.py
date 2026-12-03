import struct, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.cm as cm
import os, sys
# usage: python analysis/stl_lumen_pressure.py [two_channel_u_bend.stl]
S = os.environ.get("FIG_OUT", "fig_out"); os.makedirs(S, exist_ok=True)
_STL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("STL_PATH", "bioreactor.stl")
def load(p):
    with open(p,'rb') as f:
        f.read(80); c=struct.unpack('<I',f.read(4))[0]; b=f.read(c*50)
    d=np.frombuffer(b,np.uint8).reshape(c,50); return d[:,12:48].copy().view('<f4').reshape(c,3,3)
T=load(_STL)
V=T.reshape(-1,3); cen=(V.min(0)+V.max(0))/2; T=T-cen
T[:,:,1]*=-1.0                                  # flip vertically -> U-bend UP (like Fig 3)
rad=np.linalg.norm(T.reshape(-1,3),axis=1).max()
C=T.mean(1)                                    # triangle centroids (centred)

# ---- flow path (centred coords): inlet(top,arterial) -> U-bend -> outlet(top,venous) ----
yt, yb = -30.0, 28.0                            # ports now at bottom (-y), U-bend at top (+y)
A=np.array([-4,yt,0]); B=np.array([-4,yb,0]); Bc=np.array([5,yb,0]); D=np.array([5,yt,0])
segs=[(A,B,9.26,1.90),(B,Bc,1.90,1.90),(Bc,D,1.90,1.33)]   # (p0,p1,P0,P1)
def path_pressure(pts):
    best=np.full(len(pts),1e9); pres=np.zeros(len(pts))
    for p0,p1,P0,P1 in segs:
        d=p1-p0; L2=d@d
        t=np.clip(((pts-p0)@d)/L2,0,1)
        proj=p0[None,:]+t[:,None]*d[None,:]
        dist=np.linalg.norm(pts-proj,axis=1)
        hit=dist<best; best[hit]=dist[hit]; pres[hit]=(P0+t*(P1-P0))[hit]
    return pres,best
pres,dist=path_pressure(C)
R_lumen=7.5                                     # tube/column radius -> lumen mask
lumen = dist<R_lumen
# sensor slots (centred): input(left top), output(right top), midpoint(U-bend)
slots={"input\n9.26 mmHg":np.array([-7.2,-18.6,0.7]),
       "output\n1.33 mmHg":np.array([7.5,-18.2,0.2]),
       "midpoint\n1.90 mmHg":np.array([0.0,27.0,0.0])}
for k in slots: slots[k]=slots[k]-0   # already centred frame (uploads centred via cen below) -> adjust
slots={k:(v) for k,v in slots.items()}
slots={k:(v) for k,v in slots.items()}

def rot(az,el):
    a,e=np.radians(az),np.radians(el)
    Ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    Rx=np.array([[1,0,0],[0,np.cos(e),-np.sin(e)],[0,np.sin(e),np.cos(e)]])
    return Rx@Ry

def render(az,el,W=950,H=820):
    Rm=rot(az,el); P=T@Rm.T
    n=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); ln=np.linalg.norm(n,axis=1)+1e-9; n/=ln[:,None]
    light=np.array([-0.35,-0.45,0.82]); light/=np.linalg.norm(light)
    shade=np.clip(n@light,0,1)*0.8+0.2; front=n[:,2]>-0.05
    m=rad*1.08; sx=P[...,0]; sy=P[...,1]
    px=(sx/m*0.5+0.5)*(W-1); py=(1-(sy/m*0.5+0.5))*(H-1)
    tri=np.stack([px,py],2); depth=P[...,2]
    cmap=cm.turbo; pn=(pres-1.33)/(9.26-1.33)
    gray=np.array([0.40,0.43,0.48])
    col=np.where(lumen[:,None], cmap(pn)[:,:3], gray[None,:])*shade[:,None]
    img=np.ones((H,W,3))*0.10; zb=np.full((H,W),1e9)
    for i in np.where(front)[0]:
        xs=tri[i,:,0]; ys=tri[i,:,1]
        xmn,xmx=int(max(0,xs.min())),int(min(W-1,np.ceil(xs.max())))
        ymn,ymx=int(max(0,ys.min())),int(min(H-1,np.ceil(ys.max())))
        if xmx<=xmn or ymx<=ymn: continue
        xx,yy=np.meshgrid(np.arange(xmn,xmx+1),np.arange(ymn,ymx+1))
        x1,y1=xs[0],ys[0]; x2,y2=xs[1],ys[1]; x3,y3=xs[2],ys[2]
        den=(y2-y3)*(x1-x3)+(x3-x2)*(y1-y3)
        if abs(den)<1e-6: continue
        a=((y2-y3)*(xx-x3)+(x3-x2)*(yy-y3))/den; b=((y3-y1)*(xx-x3)+(x1-x3)*(yy-y3))/den; c=1-a-b
        ins=(a>=0)&(b>=0)&(c>=0)
        if not ins.any(): continue
        zz=a*depth[i,0]+b*depth[i,1]+c*depth[i,2]
        sub=zb[ymn:ymx+1,xmn:xmx+1]; up=ins&(zz<sub); sub[up]=zz[up]
        isub=img[ymn:ymx+1,xmn:xmx+1]; isub[up]=col[i]
    # project slots
    sp={}
    for k,v in slots.items():
        vp=v@Rm.T; sp[k]=((vp[0]/m*0.5+0.5)*(W-1),(1-(vp[1]/m*0.5+0.5))*(H-1))
    return np.clip(img,0,1),sp

for az,el,tag in [(35,18,"iso"),(0,0,"front")]:
    img,sp=render(az,el)
    fig,ax=plt.subplots(figsize=(9.5,8.2)); ax.imshow(img); ax.axis("off")
    for k,(x,y) in sp.items():
        ax.plot(x,y,marker="o",mfc="white",mec="k",ms=13,mew=2)
        ax.annotate(k,(x,y),xytext=(18,0 if "mid" not in k else 18),textcoords="offset points",
                    color="white",fontsize=9,fontweight="bold",
                    bbox=dict(boxstyle="round",fc="black",ec="white",alpha=0.6),
                    arrowprops=dict(arrowstyle="->",color="white"))
    sm=cm.ScalarMappable(cmap=cm.turbo,norm=plt.Normalize(1.33,9.26))
    cb=fig.colorbar(sm,ax=ax,fraction=0.04,pad=0.02); cb.set_label("lumen pulse pressure (mmHg, sensor taps)")
    ax.set_title("Pressure along the flow path (inlet → arterial leg → U-bend → venous leg → outlet)\n"
                 "painted on the lumen only; sensor slots marked  [arterial = smaller-bore port = left]",fontsize=9.5)
    fig.savefig(f"{S}/gradient_3d_ubendup_{tag}.png",dpi=150,bbox_inches="tight"); print("wrote",tag)
print("lumen tris:",int(lumen.sum()),"of",len(T))
