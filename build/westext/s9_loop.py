import cv2,numpy as np,json
from PIL import Image
P=np.array(Image.open(r'C:/Users/stica/AppData/Local/Temp/claude/6c5b5f204eb7a798/7ae169fb-0766-4e60-addc-54fc53e0095a/images/50.webp').convert('RGB')).astype(int)
red=((P[...,0]>170)&(P[...,1]<90)&(P[...,2]<90)).astype(np.uint8)
red=cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
cs,_=cv2.findContours(red,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
c=max(cs,key=cv2.contourArea); m=np.zeros(red.shape,np.uint8); cv2.drawContours(m,[c],-1,1,-1); m=cv2.erode(m,np.ones((3,3),np.uint8),iterations=2)
c2=max(cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
c2=cv2.approxPolyDP(c2,1.0,True)[:,0,:].astype(float)
g49=np.c_[378+1.42*c2[:,0],116+1.42*c2[:,1]]          # 50.webp sits in 49.jpg at (378,116), x1.42 (template match 0.97)
T=np.load('g49_to_nsw19.npy'); J=json.load(open('nsw19.json')); n=2**J['z']*256
q=(T[:2,:2]@g49.T).T+T[:2,2]; gx=J['X0']*256+q[:,0]; gy=J['Y0']*256+q[:,1]
lon=gx/n*360-180; lat=np.degrees(np.arctan(np.sinh(np.pi*(1-2*gy/n))))
json.dump([[float(a),float(b)] for a,b in zip(lon,lat)],open('loop_ll.json','w'))
print(len(lon),lon.min(),lon.max(),lat.min(),lat.max())
