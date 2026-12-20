# west strip: the illustrated base exactly as illus.py makes it (stylised NSW aerial), resampled to the 0.2 m strip grid -> T_painted.jpg
import json,math as m,numpy as np,cv2,os,sys
from PIL import Image
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
B=json.load(open('strip_bounds.json')); RES=B['res']; KX,KY=92505.2,110574.0
Wp=round((B['E']-B['W'])*KX/RES); Hp=round((B['N']-B['S'])*KY/RES)
z=19;n=2**z
tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n
x0,x1=int(tx(B['W']))-1,int(tx(B['E']))+1; y0,y1=int(ty(B['N']))-1,int(ty(B['S']))+1
mos=np.zeros(((y1-y0+1)*256,(x1-x0+1)*256,3),np.uint8)
for X in range(x0,x1+1):
    for Y in range(y0,y1+1):
        mos[(Y-y0)*256:(Y-y0+1)*256,(X-x0)*256:(X-x0+1)*256]=np.asarray(Image.open('tiles/%d_%d_%d.jpg'%(z,X,Y)).convert('RGB'))
b=mos.copy()
for _ in range(3): b=cv2.bilateralFilter(b,9,40,7)
f=b.astype(float)/255; f=f**0.75
hsv=cv2.cvtColor((f*255).astype(np.uint8),cv2.COLOR_RGB2HSV).astype(float); hsv[...,1]*=1.15
f=cv2.cvtColor(np.clip(hsv,0,255).astype(np.uint8),cv2.COLOR_HSV2RGB).astype(float)
st=(np.round(f/24)*24)*0.55+f*0.45
gray=cv2.cvtColor(b,cv2.COLOR_RGB2GRAY); e=cv2.Canny(gray,60,140); e=cv2.GaussianBlur(e.astype(np.float32),(0,0),0.8)/255
st=np.clip(st*(1-0.35*e[...,None]),0,255).astype(np.uint8)
LON=B['W']+(np.arange(Wp)+0.5)*RES/KX; LAT=B['N']-(np.arange(Hp)+0.5)*RES/KY
mx=((tx(0)*0+(LON+180)/360*n-x0)*256).astype(np.float32); my=(((1-np.arcsinh(np.tan(np.radians(LAT)))/np.pi)/2*n-y0)*256).astype(np.float32)
MX,MY=np.meshgrid(mx,my); P=cv2.remap(st,MX,MY,cv2.INTER_LINEAR)
Image.fromarray(P).save('T_painted.jpg',quality=92); print('painted',P.shape)
