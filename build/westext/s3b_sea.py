# west strip seabed: sand (paint3.py's sand, no reef: nothing is mapped here) tinted by depth, plus the Underwater tint (uwtint.py)
import json,math as m,numpy as np,cv2,sys
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
Image.MAX_IMAGE_PIXELS=None
B=json.load(open('strip_bounds.json')); RES=B['res']; KX,KY=92505.2,110574.0
Wp=round((B['E']-B['W'])*KX/RES); Hp=round((B['N']-B['S'])*KY/RES)
LON=B['W']+(np.arange(Wp)+0.5)*RES/KX; LAT=B['N']-(np.arange(Hp)+0.5)*RES/KY
K=np.load('land_classes_v2.npy'); LANDk=(K>0)&(K!=11)
landA=np.asarray(Image.open('T_land2.png'))[...,3].astype(np.float32)/255
# 2018 depths (m below zero tide), smoothed as uwtint.py does
REPO=r'C:/Users/stica/repos/ctb-map/'
DJ=json.load(open(REPO+'data/depth_seed2018.json')); DP=cv2.imread(REPO+'data/depth_seed2018.png',0)
bad=DP==255; idx=nd.distance_transform_edt(bad,return_distances=False,return_indices=True); Df=DP[idx[0],idx[1]].astype(np.float32)*0.1
def depth_on(lon,lat,extra_blur=15):
    mx=((lon-DJ['W'])/(DJ['E']-DJ['W'])*DJ['w']-0.5).astype(np.float32); my=((DJ['N']-lat)/(DJ['N']-DJ['S'])*DJ['h']-0.5).astype(np.float32)
    MX,MY=np.meshgrid(mx,my); D=cv2.remap(cv2.GaussianBlur(Df,(0,0),4),MX,MY,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    return cv2.GaussianBlur(D,(0,0),extra_blur)
Dm=depth_on(LON,LAT)
# the old seabed's tint uses depthfield.npy (0..1); fit it to metres on the old map's first 60 m so the colours meet at the seam
T=json.load(open('tex_bounds.json')); DF=np.load('depthfield.npy',mmap_mode='r')
nc=300; oLON=T['W']+(np.arange(nc)+0.5)*RES/KX; oLAT=T['N']-(np.arange(DF.shape[0])+0.5)*RES/KY
oD=np.array(DF[:,:nc],np.float32); oM=depth_on(oLON,oLAT)
ok=(oM>0.3)&(oD>0)
a,b=np.polyfit(oM[ok],oD[ok],1); print('depthfield = %.4f * m + %.4f  (n %d, depth %.1f-%.1f m)'%(a,b,ok.sum(),oM[ok].min(),oM[ok].max()))
D=np.clip(a*Dm+b,0,1)
def noise(scale_m,oct=4,seed=0):
    r=np.random.default_rng(seed); out=np.zeros((Hp,Wp),np.float32); amp=1; tot=0; s=scale_m/RES
    for o in range(oct):
        ss=max(2,int(s/(2**o))); h,w=Hp//ss+3,Wp//ss+3
        out+=amp*cv2.resize(r.random((h,w)).astype(np.float32),(w*ss,h*ss),interpolation=cv2.INTER_CUBIC)[:Hp,:Wp]; tot+=amp; amp*=0.5
    return out/tot
dl=(nd.distance_transform_edt(~LANDk)*RES).astype(np.float32)
shorefade=np.clip((dl-1.0)/6.0,0,1)**1.3
yy,xx=np.mgrid[0:Hp,0:Wp].astype(np.float32); ang=m.radians(30)
u=(xx*m.cos(ang)+yy*m.sin(ang))*RES+noise(8,2,2)*3; rip=np.sin(2*m.pi*u/0.6); del yy,xx,u
sand=np.array([226,212,172],np.float32)*(1+0.035*rip+0.06*(noise(25,3,3)-0.5))[...,None]
k=(0.10+0.55*D+0.05)[...,None]; seabed=sand*(1-k)+np.array([24,96,128],np.float32)*k
Image.fromarray(np.dstack([np.clip(seabed,0,255).astype(np.uint8),np.clip(shorefade*255,0,255).astype(np.uint8)])).save('T_seabed.png')
R=[(0,(150,235,225),0.10),(2,(80,200,205),0.22),(4,(40,160,190),0.36),(6,(22,120,170),0.50),(8,(20,100,155),0.56),(11,(16,78,132),0.64),(16,(12,58,108),0.70)]
d=[r[0] for r in R]
rgb=np.stack([np.interp(Dm,d,[r[1][c] for r in R]) for c in range(3)],-1); al=np.interp(Dm,d,[r[2] for r in R])*np.clip((0.85-landA)/0.5,0,1)
Image.fromarray(np.dstack([rgb,al*255]).clip(0,255).astype(np.uint8),'RGBA').save('T_uwtint.png'); print('sea done, depth %.1f-%.1f m'%(Dm.min(),Dm.max()))
