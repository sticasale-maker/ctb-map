# aligned satellite (49.jpg, tracing only) on a 0.1 m grid around the loop and north/north-east of it -> satx.png, boxx.txt
import cv2,numpy as np,json
I=r'C:/Users/stica/AppData/Local/Temp/claude/6c5b5f204eb7a798/7ae169fb-0766-4e60-addc-54fc53e0095a/images/'
T=np.load('g49_to_nsw19.npy'); J=json.load(open('nsw19.json')); n=2**J['z']*256
Wb,Eb,Nb,Sb,wb,hb=[float(v) for v in open('box52.txt').read().split()]
W2=np.array([[0.9999,0.0114,16.07],[-0.0114,0.9999,-15.08],[0,0,1]]); W2i=np.linalg.inv(W2)
KX,KY=92505.2,110574.0
W,E,N,S=Wb-5/KX,Eb+110/KX,Nb+90/KY,Sb
w,h=int((E-W)*KX/0.1),int((N-S)*KY/0.1)
LON,LAT=np.meshgrid(W+(np.arange(w)+0.5)*(E-W)/w,N-(np.arange(h)+0.5)*(N-S)/h)
bx=(LON-Wb)/(Eb-Wb)*wb; by=(Nb-LAT)/(Nb-Sb)*hb                      # aligned box52 px
rx=W2i[0,0]*bx+W2i[0,1]*by+W2i[0,2]; ry=W2i[1,0]*bx+W2i[1,1]*by+W2i[1,2]   # raw-fit box52 px
lon=Wb+rx/wb*(Eb-Wb); lat=Nb-ry/hb*(Nb-Sb)
gx=(lon+180)/360*n-J['X0']*256; gy=(1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2*n-J['Y0']*256
Ti=np.linalg.inv(T); px=Ti[0,0]*gx+Ti[0,1]*gy+Ti[0,2]; py=Ti[1,0]*gx+Ti[1,1]*gy+Ti[1,2]
g49=cv2.imread(I+'49.jpg'); H49,W49=g49.shape[:2]
crop=cv2.remap(g49,px.astype(np.float32),py.astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
valid=((px>8)&(py>8)&(px<W49-8)&(py<H49-8)).astype(np.uint8)
cv2.imwrite('satx.png',crop); np.save('satx_valid.npy',valid)
open('boxx.txt','w').write('%.12f %.12f %.12f %.12f %d %d'%(W,E,N,S,w,h)); print(w,h,valid.mean())
