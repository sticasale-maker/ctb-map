# South Steyne corner, traced by hand (owner 20 Dec 2026). Points are z20 NSW aerial pixels (corner_z20.json);
# the ramp and forecourt were checked against the owner's Google Earth screenshot, used for tracing only.
import json,os,numpy as np,cv2
from geo import px2grid,px2ll
if not os.path.exists('land_classes_v2_auto.npy'): np.save('land_classes_v2_auto.npy',np.load('land_classes_v2.npy'))
K=np.load('land_classes_v2_auto.npy').copy(); Hp,Wp=K.shape
def poly(pts):
    g=np.array([px2grid(x,y) for x,y in pts],np.float32); m=np.zeros((Hp,Wp),np.uint8)
    cv2.fillPoly(m,[np.round(g*4).astype(np.int32)],1,lineType=cv2.LINE_8,shift=2); return m.astype(bool)
P=dict(
 sand=[(700,470),(1060,470),(1058,535),(1030,590),(1000,601),(940,606),(890,606),(840,602),(790,595),(740,575),(700,558)],
 prom=[(600,505),(640,525),(690,555),(740,575),(790,595),(840,602),(890,606),(940,606),(1000,601),(1012,632),(1048,636),(1062,652),(1062,682),(940,690),(830,682),(660,680),(600,600)],
 forecourt=[(747,587),(790,596),(840,603),(890,607),(940,607),(1000,602),(1012,632),(1010,640),(940,641),(939,680),(832,680),(805,650),(765,610)],
 ramp=[(1012,632),(1058,535),(1102,536),(1048,636)],
 rock=[(1102,536),(1125,500),(1160,460),(1200,425),(1250,396),(1250,497),(1100,594),(1050,632)],
 path=[(1010,642),(1100,594),(1250,496),(1250,532),(1105,617),(1060,650),(1010,660)],
 bush=[(1062,652),(1105,617),(1250,532),(1250,720),(1062,720)],
 stairs=[(1080,692),(1210,662),(1215,673),(1085,703)])
M={k:poly(v) for k,v in P.items()}
K[M['sand']&(K>0)]=3
K[M['prom']&np.isin(K,[3,4,7,8,10,11])]=6
K[M['forecourt']]=12
K[M['rock']]=4
K[M['bush']&np.isin(K,[3,4,6,7,10,11])]=1
K[M['path']]=8
K[M['stairs']]=14
K[M['ramp']]=13
np.save('land_classes_v2.npy',K)
L=dict(wall=[(640,525),(690,555),(740,575),(790,595),(840,602),(890,606),(940,606),(1000,601),(1031,589)],
       rail=[(1048,622),(1100,594),(1250,496)],
       ramp_w=[(1012,632),(1058,535)],ramp_e=[(1102,536),(1048,636)],
       ramp_axis=[((1012+1048)/2,(632+636)/2),((1058+1102)/2,(535+536)/2)])
json.dump({k:[[float(c) for c in px2grid(x,y)] for x,y in v] for k,v in L.items()},open('corner_lines.json','w'))
c=np.array(P['ramp'],float).mean(0); lon,lat=px2ll(*c); print('ramp centre %.6f, %.6f'%(lat,lon))
for k in ('ramp','forecourt','stairs'): print(k,int(M[k].sum()*0.04),'m2')
