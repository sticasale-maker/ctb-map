import numpy as np,cv2,sys
from scipy import ndimage as nd
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
K=np.load('land_classes.npy'); A=np.load('land_aerial.npy').astype(np.float32); RES=0.2
land=K>0
# candidate band: up to 8 m seaward of the drawn land
lab0,n0=nd.label(~land); big=np.bincount(lab0.ravel())[1:].argmax()+1; sea=lab0==big
dsea=nd.distance_transform_edt(~land)*RES
band=sea&(dsea<8)
hsv=cv2.cvtColor(np.clip(A,0,255).astype(np.uint8),cv2.COLOR_RGB2HSV).astype(np.float32)
Hh,S,V=hsv[...,0]*2,hsv[...,1]/255,hsv[...,2]/255
r,g,b=A[...,0],A[...,1],A[...,2]
warm=(r-b)
rockish=(warm>8)&(V>0.28)&(V<0.92)            # tan/brown sandstone, not blue water
concrete=(S<0.16)&(V>0.70)&(warm>-4)          # pale grey/white walls (foam too, filtered below)
near0=nd.distance_transform_edt(~np.isin(K,[6,8,9]))*RES<3.0
cand=band&(rockish|(concrete&near0))
cand=nd.binary_opening(cand,iterations=2)
# keep only pieces connected to the drawn land
lab,n=nd.label(cand|land); keep=np.isin(lab,np.unique(lab[land]))
new=cand&keep
new=nd.binary_closing(new|land,iterations=3)&~land
new=nd.binary_fill_holes(new|land)&~land
lab2,n2=nd.label(new); bad=set()
for i in range(1,n2+1):
    m=lab2==i; nb=nd.binary_dilation(m,iterations=2)&land
    if np.isin(K[nb],[2,7]).any() or np.nonzero(m)[1].mean()>3800: bad.add(i)
new&=~np.isin(lab2,list(bad))
print('added m2',new.sum()*RES*RES,'dropped pieces',len(bad))
np.save('shore_add.npy',new)

near=nd.distance_transform_edt(~np.isin(K,[6,8,9]))*RES<2.0
K2=K.copy(); K2[new]=4; K2[new&concrete&near]=6
np.save('land_classes_v2.npy',K2); print('pavement px',(new&concrete&near).sum())
# pool wall: 1 m of concrete round every ocean pool where the drawn land is rock
wall=nd.binary_dilation(K2==9,iterations=5)&(K2==4)
pl,pn=nd.label(K2==9); big=[i+1 for i,s in enumerate(nd.sum(np.ones_like(K2),pl,range(1,pn+1))) if s>3000]
wall&=nd.binary_dilation(np.isin(pl,big),iterations=5)
K2[wall]=6; np.save('land_classes_v2.npy',K2); print('wall px',wall.sum())
