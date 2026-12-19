# render the map into 52.webp's own frame (same extent and orientation) and put it beside 52.webp
import sys,cv2,numpy as np,json,subprocess,os
from PIL import Image
I=r'C:/Users/stica/AppData/Local/Temp/claude/6c5b5f204eb7a798/7ae169fb-0766-4e60-addc-54fc53e0095a/images/'
S5,ox,oy=1.415,380,118
T=np.load('g49_to_nsw19.npy'); J=json.load(open('nsw19.json')); n=2**J['z']*256
Wb,Eb,Nb,Sb,wb,hb=[float(v) for v in open('box52.txt').read().split()]
W2=np.float32([[0.9999,0.0114,16.07],[-0.0114,0.9999,-15.08]])
def p52_to_ll(p):
    g=np.c_[ox+S5*p[:,0],oy+S5*p[:,1]]; q=(T[:2,:2]@g.T).T+T[:2,2]
    gx=J['X0']*256+q[:,0]; gy=J['Y0']*256+q[:,1]
    lon=gx/n*360-180; lat=np.degrees(np.arctan(np.sinh(np.pi*(1-2*gy/n))))
    bx=(lon-Wb)/(Eb-Wb)*wb; by=(Nb-lat)/(Nb-Sb)*hb          # box px of the raw fit
    a=(W2[:,:2]@np.c_[bx,by].T).T+W2[:,2]                     # + local correction to the NSW aerial
    return Wb+a[:,0]/wb*(Eb-Wb), Nb-a[:,1]/hb*(Nb-Sb)
im=np.array(Image.open(I+'52.webp').convert('RGB'))[:,:,::-1]; h,w=im.shape[:2]
C=np.array([[0,0],[w,0],[0,h],[w,h]],float); lon,lat=p52_to_ll(C)
W,E,N,S=lon.min(),lon.max(),lat.max(),lat.min()
R=1300; RH=int(R*(N-S)*110574/((E-W)*92505.2))
tag=sys.argv[1]; out='vs52_%s.png'%tag
subprocess.run(['python','tilecomp.py','%.12f'%W,'%.12f'%E,'%.12f'%N,'%.12f'%S,str(R),str(RH),'20',out,'nat'],check=True)
mp=cv2.imread(out)
src=np.float32(np.c_[(lon[:3]-W)/(E-W)*R,(N-lat[:3])/(N-S)*RH]); dst=np.float32(C[:3]*2)
Mw=cv2.getAffineTransform(src,dst); warped=cv2.warpAffine(mp,Mw,(2*w,2*h),flags=cv2.INTER_AREA)
cv2.imwrite('vs52_%s_frame.png'%tag,warped)
