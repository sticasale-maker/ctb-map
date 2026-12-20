# Owner, 20 Dec 2026: the walk has ONE width. In the strip's land classes the old pale path's flare (class 8 next to
# the walk but outside the new band) takes its nearest non-path neighbour (sand/boulders/water on the sea side,
# garden/bush/grass on the land side); the band itself is path. Forecourt (12), ramp (13) and stairs (14) untouched.
import os,json,numpy as np
from scipy import ndimage as nd
from walkline import masks
B=json.load(open('strip_bounds.json')); RES=B['res']; KX,KY=92505.2,110574.0
if not os.path.exists('land_classes_v2_s6.npy'): np.save('land_classes_v2_s6.npy',np.load('land_classes_v2.npy'))
K=np.load('land_classes_v2_s6.npy').copy(); H,Wd=K.shape
band,rim,d,side=masks(lambda lo:(lo-B['W'])*KX/RES-0.5,lambda la:(B['N']-la)*KY/RES-0.5,(H,Wd),RES)
keep=np.isin(K,[12,13,14])
# the forecourt apron (paved, class 8, west of where the walk leaves it) stays exactly as it is
LONg=B['W']+(np.arange(Wd)+0.5)*RES/KX; LATg=B['N']-(np.arange(H)+0.5)*RES/KY
apron=(K==8)&(LONg[None,:]<151.290735)&(LATg[:,None]<-33.79953)
keep|=apron
lab,_=nd.label(K==8); hit=np.unique(lab[band&(K==8)]); hit=hit[hit>0]
flare=np.isin(lab,hit)&~band&(d<9.0)&~apron
allowed=np.isin(K,[0,1,2,3,10,11,15])&~band     # never grow rock (4) into the gap
_,(iy,ix)=nd.distance_transform_edt(~allowed,return_indices=True)
K[flare]=K[iy[flare],ix[flare]]
K[band&~keep]=8
# Owner, 20 Dec 2026 (55.png, "remove the reef"): the grey-brown boulder wedge between the ramp and the start of the walk,
# and any boulders/rock (or bush/grass) on the walk's sea side out to the strip's east end, go. The satellite shows the beach's sand running
# up to the wall foot from the ramp (a wedge that narrows to nothing ~35 m east), then shallow sandy seabed.
box=(LONg[None,:]>151.2906)&(LONg[None,:]<151.2913)&(LATg[:,None]>-33.79975)&(LATg[:,None]<-33.7990)
cor=box&((K==15)|(np.isin(K,[1,2,4,10])&side)|((K==3)&side&(LONg[None,:]>151.2908)))&~keep&~band
shore=band|np.isin(K,[12,13,14])|apron
ds=nd.distance_transform_edt(~shore)*RES
sw=5.0*np.clip((151.29105-LONg)/(151.29105-151.29075),0,1)[None,:]**0.8
K[cor]=np.where(ds[cor]<sw.repeat(H,0)[cor],3,0)
lab3,_=nd.label(cor&(K==3)); sz=np.bincount(lab3.ravel()); small=(sz<400); small[0]=False
K[small[lab3]]=0     # loose specks off the ramp's tip are sea, not islands of sand
print('corner px',int(cor.sum()),'-> sand',int((cor&(K==3)).sum()))
np.save('land_classes_v2.npy',K); print('flare px',int(flare.sum()),'band px',int((band&~keep).sum()))
