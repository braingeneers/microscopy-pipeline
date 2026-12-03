import sys, os, numpy as np, cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/home/user/microscopy-pipeline")
from pulsatility import load_video_gray, stabilize_frames
import os
# usage: python analysis/imaging_fields.py [bioreactor_video.mov]  (writes fields.npz + figures)
S = os.environ.get("FIG_OUT", "fig_out"); os.makedirs(S, exist_ok=True)
VID = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("VIDEO_PATH", "bioreactor.mov")   # clean rep2
f0_bpm = 108.5

# rep2 organoid ROIs (from trans_gel_pressure CFG), fraction x,y,w,h for above/below boxes
O=(0.29,0.37); u=(0.080,-0.013); v=(0.013,-0.072); BW,BH=0.050,0.040
WV=(0.900,0.290,0.100,0.120)   # within-vessel = U-bend end
orgs=[]
for i in range(4):
    ox,oy=O[0]+i*u[0],O[1]+i*u[1]; orgs.append((ox,oy))

frames, fps, scale = load_video_gray(VID, resize_width=360, frame_stride=2, max_frames=900, return_scale=True)
frames = stabilize_frames(frames, mode="euclidean", reference="mid")
H,W = frames[0].shape
dt = 2.0/fps; f0 = f0_bpm/60.0
print("frames",len(frames),"HxW",H,W,"eff fps",fps/2)

# accumulate per-pixel complex Fourier coeff of flow (u,v) at f0, mean magnitude, and
# stash the full signed-projection movie compactly for time-point reconstruction
Cu=np.zeros((H,W),complex); Cv=np.zeros((H,W),complex)
magsum=np.zeros((H,W)); n=0
prev=cv2.GaussianBlur(frames[0],(0,0),1.0)
base=frames[len(frames)//2].copy()   # mid reference frame for background
for i in range(1,len(frames)):
    cur=cv2.GaussianBlur(frames[i],(0,0),1.0)
    fl=cv2.calcOpticalFlowFarneback(prev,cur,None,0.5,3,15,3,5,1.2,0)
    uu,vv=fl[...,0],fl[...,1]
    ph=np.exp(-1j*2*np.pi*f0*i*dt)
    Cu+=uu*ph; Cv+=vv*ph
    magsum+=np.hypot(uu,vv); n+=1
    prev=cur
Cu*=2.0/n; Cv*=2.0/n   # amplitude of the f0 component
amp=np.hypot(np.abs(Cu),np.abs(Cv))           # pulsation amplitude map (px/frame at f0)
phase=np.angle(Cu+1j*0 + Cv)                   # coarse phase
meanmag=magsum/n
np.savez(f"{S}/fields.npz", base=base, Cu=Cu, Cv=Cv, amp=amp, meanmag=meanmag, f0=f0, orgs=np.array(orgs))
print("amp map: max %.3f mean %.4f"%(amp.max(),amp.mean()))

def draw_orgs(ax):
    for j,(ox,oy) in enumerate(orgs):
        ax.plot(ox*W, oy*H, 'o', mfc='none', mec='w', ms=14, mew=2)
        ax.text(ox*W, oy*H-10, f"o{j+1}", color='w', fontsize=9, ha='center', fontweight='bold')
    wx,wy,ww,wh=WV; ax.add_patch(plt.Rectangle((wx*W,wy*H),ww*W,wh*H,fill=False,ec='cyan',lw=1.5))
    ax.text((wx+ww/2)*W,(wy-0.02)*H,"U-bend",color='cyan',fontsize=8,ha='center')

# ---------- FIGURE 1: field maps ----------
fig,ax=plt.subplots(2,2,figsize=(13,9))
ax[0,0].imshow(base,cmap='gray'); draw_orgs(ax[0,0])
ax[0,0].set_title("a  Stabilized frame + organoid ROIs (o1=port … o4=U-bend)",fontsize=10)
im=ax[0,1].imshow(amp,cmap='inferno'); ax[0,1].imshow(base,cmap='gray',alpha=0.25)
ax[0,1].imshow(amp,cmap='inferno',alpha=0.75); draw_orgs(ax[0,1])
ax[0,1].set_title("b  Pulsation amplitude at f0 (px/frame) — the gradient, spatially",fontsize=10)
fig.colorbar(im,ax=ax[0,1],fraction=0.046)
# vector field at peak systole: real part of (Cu,Cv) (the f0 flow pattern)
ax[1,0].imshow(base,cmap='gray')
st=12
ys,xs=np.mgrid[0:H:st,0:W:st]
U=np.real(Cu)[::st,::st]; V=np.real(Cv)[::st,::st]
M=np.hypot(U,V)
q=ax[1,0].quiver(xs,ys,U,V,M,cmap='viridis',scale=0.6,width=0.003)
draw_orgs(ax[1,0]); ax[1,0].set_title("c  Optical-flow vector field at systole (f0 component)",fontsize=10)
im3=ax[1,1].imshow(np.ma.masked_where(amp<amp.max()*0.08,phase),cmap='twilight')
ax[1,1].imshow(base,cmap='gray',alpha=0.3); ax[1,1].imshow(np.ma.masked_where(amp<amp.max()*0.08,phase),cmap='twilight',alpha=0.7)
draw_orgs(ax[1,1]); ax[1,1].set_title("d  Phase map (timing of the beat across the chamber)",fontsize=10)
fig.colorbar(im3,ax=ax[1,1],fraction=0.046,label="phase (rad)")
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
fig.suptitle("Imaging field maps — bioreactor (clean rep2, 108.5 bpm): where and how the gel pulses",y=0.98,fontsize=12)
fig.tight_layout(rect=[0,0,1,0.96]); fig.savefig(f"{S}/imaging_fields.png",dpi=140,bbox_inches="tight")
print("wrote imaging_fields.png")

# ---------- FIGURE 2: time-point sequence over one cycle ----------
NP=6; fig2,axs=plt.subplots(1,NP,figsize=(17,3.4))
for k in range(NP):
    tph=2*np.pi*k/NP
    Uk=np.real(Cu*np.exp(1j*tph)); Vk=np.real(Cv*np.exp(1j*tph))
    mag=np.hypot(Uk,Vk)
    axs[k].imshow(base,cmap='gray')
    axs[k].imshow(np.ma.masked_where(amp<amp.max()*0.06,mag),cmap='inferno',alpha=0.75)
    axs[k].quiver(xs,ys,Uk[::st,::st],Vk[::st,::st],color='cyan',scale=0.6,width=0.004)
    axs[k].set_title("phase %d/%d"%(k+1,NP),fontsize=9); axs[k].set_xticks([]); axs[k].set_yticks([])
fig2.suptitle("Time points through one perfusion cycle — flow magnitude (heat) + vector field (cyan)",y=1.02,fontsize=11)
fig2.tight_layout(); fig2.savefig(f"{S}/imaging_timepoints.png",dpi=140,bbox_inches="tight")
print("wrote imaging_timepoints.png")
