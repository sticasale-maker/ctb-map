# classes inside the 52.webp loop on the aligned satellite: 0 sand, 1 dense reef, 2 boulders (wall-line rocks + isolated rocks)
import cv2,numpy as np
from scipy import ndimage as nd
def classes():
    s=cv2.imread('sat52al.png').astype(np.float32)
    from walkgeom import walk
    ins=np.load('ins52.npy'); full,gap,_=walk(); band=np.load('walk_band.npy')
    # never written: the old walk band + 0.5 m, and the bridged middle itself (its sea edge gets a wall line instead)
    prot=(cv2.dilate(band.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))|cv2.dilate(gap,np.ones((3,3),np.uint8))).astype(np.uint8)
    ff=prot.copy(); cv2.floodFill(ff,np.zeros((prot.shape[0]+2,prot.shape[1]+2),np.uint8),(600,50),2); sea=(ff==2)
    sm=cv2.GaussianBlur(s,(0,0),6)            # ~0.6 m
    lb=0.3*sm[...,2]+0.59*sm[...,1]+0.11*sm[...,0]
    dark=(lb<82)&sea
    dark=cv2.morphologyEx(dark.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    dark=cv2.morphologyEx(dark,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    lab,n=nd.label(dark); sz=nd.sum(dark,lab,range(1,n+1))
    big=np.isin(lab,1+np.where(sz>=2000)[0])               # >= 20 m2: the reef mass
    big=nd.binary_fill_holes(big)|big
    holes=nd.binary_fill_holes(big)&~big
    small=dark.astype(bool)&~big
    # rocks hugging the wall: darker than the water beside them, within 2.5 m of the sea edge of the walk
    prot=~sea; dw=cv2.distanceTransform((~prot).astype(np.uint8),cv2.DIST_L2,5)
    lb2=0.3*cv2.GaussianBlur(s,(0,0),2)[...,2]+0.59*cv2.GaussianBlur(s,(0,0),2)[...,1]+0.11*cv2.GaussianBlur(s,(0,0),2)[...,0]
    bgw=cv2.GaussianBlur(lb2,(0,0),40)
    # the satellite shows a dark rock line along the whole wall east of the beach steps; it sits ~3 m off the
    # map's walk here (local fit), so the line is drawn hugging the map's wall: 0-1.0 m seaward of the protected walk
    wallr=(dw<=10)&sea&(np.arange(sea.shape[1])[None,:]>=380)
    # exposed grey-brown rock (red not far below green, mid brightness: not turquoise water, not surf, not beach sand)
    s3=cv2.GaussianBlur(s,(0,0),3); l3=0.3*s3[...,2]+0.59*s3[...,1]+0.11*s3[...,0]
    rk=(sea&(s3[...,2]>0.8*s3[...,1])&(l3<150)&(l3>60)&(np.arange(sea.shape[1])[None,:]>=640)).astype(np.uint8)   # rocky east end only; the beach end is sand
    rk=cv2.morphologyEx(rk,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))>0
    wallr=wallr|rk
    cls=np.zeros(sea.shape,np.uint8); cls[big]=1; cls[(small|wallr)&~big]=2
    cls[~sea]=255
    return cls,ins,sea
if __name__=='__main__':
    cls,ins,sea=classes(); np.save('cls52.npy',cls)
    v=cv2.imread('sat52al.png'); o=v.copy()
    o[cls==1]=(0,0,255); o[cls==2]=(0,255,255); o[cls==255]=(80,80,80)
    o=cv2.addWeighted(v,0.5,o,0.5,0); L=np.load('loop52_px.npy'); cv2.polylines(o,[L.astype(np.int32)],True,(255,0,255),2)
    cv2.imwrite('cls52.jpg',cv2.resize(np.hstack([v,o]),None,fx=0.5,fy=0.5))
