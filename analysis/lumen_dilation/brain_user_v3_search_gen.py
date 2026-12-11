import json,numpy as np
from brain_user_v3_search_ov import *
# polylines in field px, by eye. entries: mark -> (type, [pts], anchor point (mark centre), L)
PL={
"U2":("vein",[(330,350),(400,315),(457,290),(540,265),(620,245),(700,232)],(457,285),130),
"U4":("vein",[(120,525),(180,541),(250,558),(325,578),(400,615),(470,648)],(252,559),130),
"U5":("vein",[(187,764),(250,730),(300,701),(337,673),(370,648)],(260,722),110),
"U6":("vein",[(300,945),(380,930),(445,918),(500,895),(545,850)],(445,926),100),
"U7":("vein",[(650,468),(700,474),(770,487),(838,510),(900,547),(960,585),(1050,625)],(838,506),130),
"U10":("artery",[(1010,335),(1060,355),(1098,378),(1110,402),(1085,430),(1045,458)],(1100,385),80),
"U11":("vein",[(960,565),(1040,610),(1125,653),(1200,684),(1275,710),(1340,735)],(1125,640),130),
"U15":("artery",[(1255,497),(1335,489),(1400,478),(1445,455)],(1335,490),105),
"U16":("artery",[(1380,690),(1440,658),(1500,628),(1555,603),(1610,578)],(1500,628),120),
"U17":("artery",[(750,1008),(830,1015),(900,1020),(960,1010),(1040,1000),(1100,1005)],(940,1008),130),
"U18":("artery",[(1250,925),(1320,962),(1383,992),(1470,1030),(1560,1062),(1650,1090)],(1450,1020),130),
}
SKIP0={"U4","U5","U6","U7","U15","U16","U17","U18"}
def arc(P):
    P=np.array(P,float); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; return P,d
def at(P,d,s): return np.array([np.interp(s,d,P[:,0]),np.interp(s,d,P[:,1])])
def gen(offs=(-150,-100,-50,-25,0,25,50,100,150)):
    out=[]
    for m,(t,pts,anc,L) in PL.items():
        P,d=arc(pts); q=np.linalg.norm(P-anc,axis=1); # project anchor
        sa=min(np.arange(0,d[-1],1.0),key=lambda s:np.linalg.norm(at(P,d,s)-anc))
        for o in offs:
            s=sa+o
            if o==0 and m in SKIP0: continue
            if s-L/2<-0.1 or s+L/2>d[-1]+0.1: continue
            p0=at(P,d,s-L/2);p1=at(P,d,s+L/2);c=(p0+p1)/2
            out.append(dict(name=f"{m}{'m' if o<0 else 'p'}{abs(o)}",parent=m,type=t,p0=p0.tolist(),p1=p1.tolist(),centre=c.tolist(),off=o))
    return out
if __name__=="__main__":
    C=gen(); json.dump(C,open("cand_draft.json","w"))
    cols=[(0,255,255),(0,255,0),(255,255,0),(255,128,0),(255,0,255),(0,128,255),(255,255,255)]
    for m in PL:
        cc=[c for c in C if c["parent"]==m]; a=PL[m][2]
        ex=[(c["p0"],c["p1"],cols[i%7],c["name"][len(m):]) for i,c in enumerate(cc)]
        crop(a[0],a[1],240,f"d_{m}.png",ex,1.6)
        print(m,len(cc))
