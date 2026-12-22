# round 2: the south band's north-east corner (below the old map's SE corner, ~151.3005 -33.8013) shows aerial surf as a
# white block. Fill bright grey surf there with the plain tone of the rock around it (as e3b does for the east box).
import json,numpy as np,cv2,os,shutil,sys
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb east ext")
Image.MAX_IMAGE_PIXELS=None
B=json.load(open('south_bounds.json')); RES=B['res']; KX,KY=92505.2,110574.0
if not os.path.exists('south_painted_raw.jpg'): shutil.copy('south_painted.jpg','south_painted_raw.jpg')
P=np.asarray(Image.open('south_painted_raw.jpg').convert('RGB')); A=np.load('south_aerial.npy'); Hp,Wp=P.shape[:2]
LON=B['W']+(np.arange(Wp)+0.5)*RES/KX; LAT=B['N']-(np.arange(Hp)+0.5)*RES/KY
box=(LON[None,:]>151.2996)&(LAT[:,None]>-33.8030)
s=cv2.GaussianBlur(A,(0,0),2.5).astype(np.int16); L=s.mean(2); sat=s.max(2)-s.min(2)
W=box&(L>165)&(sat<60)&((s[...,0]-s[...,2])<12)
W=cv2.dilate(cv2.morphologyEx(W.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8)),np.ones((9,9),np.uint8))>0
print('south surf filled m2 %.0f'%(W.sum()*RES*RES))
y0,y1=np.where(box.any(1))[0][[0,-1]]; x0,x1=np.where(box.any(0))[0][[0,-1]]
sub=P[y0:y1+1,x0:x1+1].astype(np.float32); V=(~W[y0:y1+1,x0:x1+1]).astype(np.float32); need=W[y0:y1+1,x0:x1+1]
F=np.zeros_like(sub); got=np.zeros(need.shape,bool); sg=1.5/RES
for _ in range(6):
    den=cv2.GaussianBlur(V,(0,0),sg); num=cv2.GaussianBlur(sub*V[...,None],(0,0),sg)
    ok=(den>0.05)&~got; F[ok]=num[ok]/den[ok][:,None]; got|=ok
    if got[need].all(): break
    sg*=2
a=cv2.GaussianBlur(need.astype(np.float32),(0,0),2)[...,None]
out=P.copy(); out[y0:y1+1,x0:x1+1]=(sub*(1-a)+F*a).astype(np.uint8)
Image.fromarray(out).save('south_painted.jpg',quality=92)
