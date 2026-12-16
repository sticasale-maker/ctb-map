import json,numpy as np,cv2,sys
from PIL import Image
im=np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype(int)
R,G,B=im[...,0],im[...,1],im[...,2]
blue=(B>180)&(R<60)&(G<120)&(G>30)
ys,xs=np.nonzero(blue); print('blue px',len(xs),xs.min(),xs.max(),ys.min(),ys.max())
# order along the line: bin by x then take mean y; line is monotone in x
pts=[]
for x0 in range(xs.min(),xs.max()+1,6):
    m=(xs>=x0)&(xs<x0+6)
    if m.sum(): pts.append((xs[m].mean(),ys[m].mean()))
pix=np.array([[240,597],[591,384],[906,202]],float)
ll=np.array([[151.296285,-33.798315],[151.296793,-33.798058],[151.2972493,-33.7978388]])
KX,KY=92505.2,110574.0
lon0,lat0=ll[0]
M=np.c_[(ll[:,0]-lon0)*KX,(ll[:,1]-lat0)*KY]          # metres E,N
Aff,_,_,_=np.linalg.lstsq(np.c_[pix,np.ones(3)],M,rcond=None)
P=np.c_[np.array(pts),np.ones(len(pts))]@Aff
print('scale m/px',np.linalg.norm(Aff[0]),'line length m',np.sum(np.linalg.norm(np.diff(P,axis=0),axis=1)))
sg=(np.array([591,384,1])@Aff)
# offset toward Stargazer side by 35 m
off=[]
for k in range(len(P)):
    a=P[max(k-1,0)];b=P[min(k+1,len(P)-1)]; t=(b-a)/np.linalg.norm(b-a); nrm=np.array([-t[1],t[0]])
    if np.dot(sg-P[k],nrm)<0: nrm=-nrm
    off.append(P[k]+nrm*35)
ring=np.r_[P,np.array(off)[::-1]]
G_=json.load(open('georef_gps.json')); a,b=G_['a'],G_['b'];d=a*a+b*b
out=[]
for e_,n_ in ring:
    lon=lon0+e_/KX; lat=lat0+n_/KY
    e=(lon-G_['lon0'])*G_['kx']-G_['tx']; n=(lat-G_['lat0'])*G_['ky']-G_['ty']
    out.append([(a*e+b*n)/d,(b*e-a*n)/d])
json.dump(out,open('boulder_line2_pt.json','w'))
json.dump([[lon0+e/KX,lat0+n/KY] for e,n in P],open('boulder_line2_lonlat.json','w'))
print(len(out),'ring pts')
