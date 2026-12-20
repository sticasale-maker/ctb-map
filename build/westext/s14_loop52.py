# 52.webp (owner's satellite with the loop, tracing only) -> 49.jpg (386,125) x1.40 -> NSW z19 -> lon/lat; sat crop of the loop box at 0.1 m
import cv2,numpy as np,json,math as m
from PIL import Image
I=r'C:/Users/stica/AppData/Local/Temp/claude/6c5b5f204eb7a798/7ae169fb-0766-4e60-addc-54fc53e0095a/images/'
P=np.array(Image.open(I+'52.webp').convert('RGB')).astype(int)
g49=cv2.imread(I+'49.jpg'); bm=None
pb=P[:,:,::-1].astype(np.uint8); red=((P[...,0]>170)&(P[...,1]<90)&(P[...,2]<90)).astype(np.uint8)
mk=(cv2.dilate(red,np.ones((7,7),np.uint8))==0).astype(np.uint8)
for s in np.arange(1.37,1.43,0.005):
    t=cv2.resize(pb,None,fx=s,fy=s); k=cv2.resize(mk,None,fx=s,fy=s,interpolation=cv2.INTER_NEAREST)
    r=cv2.matchTemplate(g49,t,cv2.TM_CCORR_NORMED,mask=k); _,v,_,loc=cv2.minMaxLoc(r)
    if bm is None or v>bm[0]: bm=(v,s,loc)
print('52 in 49:',bm); _,S5,(ox,oy)=bm
red=cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
cs,_=cv2.findContours(red,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
c=max(cs,key=cv2.contourArea); mm=np.zeros(red.shape,np.uint8); cv2.drawContours(mm,[c],-1,1,-1); mm=cv2.erode(mm,np.ones((3,3),np.uint8),iterations=2)  # centre of the red line
c2=max(cv2.findContours(mm,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
c2=cv2.approxPolyDP(c2,1.0,True)[:,0,:].astype(float)
T=np.load('g49_to_nsw19.npy'); J=json.load(open('nsw19.json')); n=2**J['z']*256
def g49_to_ll(p):
    q=(T[:2,:2]@p.T).T+T[:2,2]; gx=J['X0']*256+q[:,0]; gy=J['Y0']*256+q[:,1]
    return gx/n*360-180, np.degrees(np.arctan(np.sinh(np.pi*(1-2*gy/n))))
lon,lat=g49_to_ll(np.c_[ox+S5*c2[:,0],oy+S5*c2[:,1]])
json.dump([[float(a),float(b)] for a,b in zip(lon,lat)],open('loop52_ll.json','w'))
print(len(lon),lon.min(),lon.max(),lat.min(),lat.max())
KX,KY=92505.2,110574.0; R=0.1
W,E,N,S=lon.min()-12/KX,lon.max()+12/KX,lat.max()+12/KY,lat.min()-12/KY
w,h=int((E-W)*KX/R),int((N-S)*KY/R)
LON,LAT=np.meshgrid(W+(np.arange(w)+0.5)*(E-W)/w,N-(np.arange(h)+0.5)*(N-S)/h)
gx=(LON+180)/360*n-J['X0']*256; gy=(1-np.arcsinh(np.tan(np.radians(LAT)))/np.pi)/2*n-J['Y0']*256
Ti=np.linalg.inv(T); px=Ti[0,0]*gx+Ti[0,1]*gy+Ti[0,2]; py=Ti[1,0]*gx+Ti[1,1]*gy+Ti[1,2]
crop=cv2.remap(g49,px.astype(np.float32),py.astype(np.float32),cv2.INTER_CUBIC)
cv2.imwrite('sat52box.png',crop); open('box52.txt','w').write('%.12f %.12f %.12f %.12f %d %d'%(W,E,N,S,w,h))
L=np.array([[(a-W)/(E-W)*w,(N-b)/(N-S)*h] for a,b in zip(lon,lat)],np.int32)
v=crop.copy(); cv2.polylines(v,[L],True,(0,0,255),2)
for i in range(0,w,100): cv2.line(v,(i,0),(i,h),(255,255,255),1); cv2.putText(v,str(i),(i+2,14),0,0.45,(255,255,255),1)
for j in range(0,h,100): cv2.line(v,(0,j),(w,j),(255,255,255),1); cv2.putText(v,str(j),(2,j-3),0,0.45,(255,255,255),1)
cv2.imwrite('sat52grid.png',v); print(w,h)
