import json,cv2,sys,numpy as np
S="/tmp/claude-0/-home-user-microscopy-pipeline/5a2c4c1a-7895-52df-afe5-098ca27a261b/scratchpad/brain_dilation"
img=cv2.imread(S+"/user_V3/clips/Pt1_V3/field_native.png")
seg=json.load(open(S+"/user_V3/segmap.json"))
def crop(cx,cy,h,out,extra=[],sc=1.0):
    x0=max(0,int(cx-h));y0=max(0,int(cy-h));x1=min(img.shape[1],int(cx+h));y1=min(img.shape[0],int(cy+h))
    c=img[y0:y1,x0:x1].copy()
    c=cv2.resize(c,None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC)
    for (q0,q1,col,lab) in extra:
        a=((np.array(q0)-[x0,y0])*sc).astype(int);b=((np.array(q1)-[x0,y0])*sc).astype(int)
        cv2.line(c,tuple(a),tuple(b),col,1);cv2.putText(c,lab,tuple((a+b)//2),cv2.FONT_HERSHEY_SIMPLEX,0.5,col,1)
    for gx in range((x0//50+1)*50,x1,50):
        cv2.putText(c,str(gx),(int((gx-x0)*sc),12),cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,255,255),1);cv2.line(c,(int((gx-x0)*sc),14),(int((gx-x0)*sc),22),(255,255,255),1)
    for gy in range((y0//50+1)*50,y1,50):
        cv2.putText(c,str(gy),(0,int((gy-y0)*sc)+4),cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,255,255),1);cv2.line(c,(30,int((gy-y0)*sc)),(38,int((gy-y0)*sc)),(255,255,255),1)
    cv2.imwrite(out,c)
if __name__=="__main__":
    ex=[(s["q0"],s["q1"],(0,255,255) if s["user"] in("U1","U3","U8","U9","U12","U13","U14") else (0,255,0),s["user"]) for s in seg]
    crop(img.shape[1]/2,img.shape[0]/2,900,S+"/user_V3_search/ov_full.png",ex,0.7)
