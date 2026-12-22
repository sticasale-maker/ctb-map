# round 4: true waterline on the old box grid from the NSW aerial: sea = open water + whitewater connected to the open sea,
# boulders standing alone in the whitewater count as sea (the coast is the landward edge of the whitewater) -> r4/sea.npy
import sys,json,numpy as np,cv2
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb east ext")
T=json.load(open('tex_bounds.json')); RES=0.2; KX,KY=92505.2,110574.0
A=np.load('r4/tex_aerial.npy').astype(np.float32); H,W=A.shape[:2]
px=lambda lon,lat:(int((lon-T['W'])*KX/RES),int((T['N']-lat)*KY/RES))
# work window: the east side of the headland
x0,y0=px(151.2975,-33.7970); x1,y1=W,H
a=cv2.GaussianBlur(A[y0:y1,x0:x1],(0,0),1.0); R,G,B=a[...,0],a[...,1],a[...,2]
mx=a.max(2); mn=a.min(2)
white=(mn>150)&((mx-mn)<60)
water=(mx<95)&(B>=R+4)
sea=white|water
sea=cv2.morphologyEx(sea.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))).astype(bool)
lab,_=nd.label(sea); s=lab[5,-5]; sea=lab==s
# boulders / dark gaps enclosed by sea, < 40 m2 -> sea
hol=nd.binary_fill_holes(sea)&~sea; hl,nh=nd.label(hol); sz=nd.sum(hol,hl,range(1,nh+1))
sea|=np.isin(hl,np.nonzero(sz<1000)[0]+1)
# land specks (rock fringes poking into surf) smaller than 2 m wide go: open + smooth to a ~1 m natural edge
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
sea=cv2.morphologyEx(sea.astype(np.uint8),cv2.MORPH_CLOSE,k).astype(bool)
sm=cv2.GaussianBlur(sea.astype(np.float32),(0,0),5.0)>0.5
lab,_=nd.label(sm); sm=lab==lab[5,-5]
land=~sm; ll,nl=nd.label(land); sz=nd.sum(land,ll,range(1,nl+1)); land=np.isin(ll,np.nonzero(sz>=sz.max()*0.2)[0]+1) if nl else land
full=np.zeros((H,W),bool); full[y0:y1,x0:x1]=~land
np.save('r4/sea.npy',full); np.save('r4/win.npy',np.array([x0,y0,x1,y1]))
print('window',x0,y0,x1,y1,'sea frac %.2f'%(~land).mean())
