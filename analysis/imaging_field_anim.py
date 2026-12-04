import numpy as np, cv2, os, subprocess, imageio_ffmpeg
import os, sys
# usage: python analysis/imaging_field_anim.py   (consumes fields.npz written by imaging_fields.py)
S = os.environ.get("FIG_OUT", "fig_out"); os.makedirs(S, exist_ok=True)
d = np.load(sys.argv[1] if len(sys.argv) > 1 else f"{S}/fields.npz")
base, Cu, Cv, amp, orgs = d["base"], d["Cu"], d["Cv"], d["amp"], d["orgs"]
H, W = base.shape
bg = cv2.cvtColor(base.astype(np.uint8), cv2.COLOR_GRAY2BGR)
amax = amp.max(); st = 11
ys, xs = np.mgrid[0:H:st, 0:W:st]
NF = 48
ff = imageio_ffmpeg.get_ffmpeg_exe()
mp4 = f"{S}/field_anim.mp4"
proc = subprocess.Popen([ff,"-y","-hide_banner","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24",
    "-s",f"{W}x{H}","-r","24","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","20", mp4],
    stdin=subprocess.PIPE)
import matplotlib; matplotlib.use("Agg"); import matplotlib.cm as cm
inferno = (cm.inferno(np.linspace(0,1,256))[:, :3]*255).astype(np.uint8)
for k in range(NF):
    tph = 2*np.pi*k/NF
    Uk = np.real(Cu*np.exp(1j*tph)); Vk = np.real(Cv*np.exp(1j*tph))
    mag = np.hypot(Uk, Vk)
    heat = np.clip(mag/ (amax*1.1), 0, 1)
    hcol = inferno[(heat*255).astype(np.uint8)]           # HxWx3 RGB
    hcol = hcol[..., ::-1]                                 # ->BGR
    alpha = (np.clip(heat*1.4,0,1)*0.7)[..., None]
    frame = (bg*(1-alpha) + hcol*alpha).astype(np.uint8)
    # quiver
    for (yy,xx) in zip(ys.ravel(), xs.ravel()):
        u = Uk[yy,xx]; v = Vk[yy,xx]; m = np.hypot(u,v)
        if m < amax*0.12: continue
        sc = 70
        p2 = (int(xx+u*sc), int(yy+v*sc))
        cv2.arrowedLine(frame, (xx,yy), p2, (255,255,80), 1, tipLength=0.4)
    for j,(ox,oy) in enumerate(orgs):
        c=(int(ox*W),int(oy*H)); cv2.circle(frame,c,13,(255,255,255),2)
        cv2.putText(frame,f"o{j+1}",(c[0]-10,c[1]-18),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(frame,"optical-flow field (f0), looped over one beat",(10,H-12),
                cv2.FONT_HERSHEY_SIMPLEX,0.5,(200,255,200),1,cv2.LINE_AA)
    for _ in range(2): proc.stdin.write(frame.tobytes())   # 2x each -> slower loop
proc.stdin.close(); proc.wait()
print("wrote", mp4)
# gif
gif=f"{S}/field_anim.gif"; pal=f"{S}/fa.png"
subprocess.run([ff,"-y","-hide_banner","-loglevel","error","-i",mp4,"-vf","fps=16,scale=620:-1:flags=lanczos,palettegen=max_colors=160",pal],check=True)
subprocess.run([ff,"-y","-hide_banner","-loglevel","error","-i",mp4,"-i",pal,"-lavfi","fps=16,scale=620:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3","-loop","0",gif],check=True)
print("wrote", gif, round(os.path.getsize(gif)/1e6,1),"MB")
