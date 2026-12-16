import json,math as m,numpy as np,cv2
from PIL import Image
B=json.load(open('tex_bounds.json')); RES=B['res']; KX,KY=92505.2,110574.0
Wp=round((B['E']-B['W'])*KX/RES); Hp=round((B['N']-B['S'])*KY/RES)
LON=B['W']+(np.arange(Wp)+0.5)*RES/KX; LAT=B['N']-(np.arange(Hp)+0.5)*RES/KY
# owner 17 Dec 2026: big patch on the video edge (sg/videoedge.py), not the merged outline
SG='../sg/'; Zs=np.load(SG+'patches.npz'); RS=float(Zs['res']); box=Zs['box']; c=np.load(SG+'cover_video.npy').astype(np.float32); g=json.load(open('../osm/georef.json'))
X=(g['X0']+(LON-g['lon0'])*g['kx']-box[0])/RS-0.5; Y=(g['Y0']-(LAT-g['lat0'])*g['ky']-box[1])/RS-0.5
MX,MY=np.meshgrid(X.astype(np.float32),Y.astype(np.float32))
cov=cv2.GaussianBlur(cv2.remap(c,MX,MY,cv2.INTER_LINEAR,borderValue=0),(0,0),2)
# owner 16 Dec 2026: the dark disc at the truck tyre is the tyre, not seagrass
for lo,la in [(151.295856,-33.7994377)]:
    cov[np.hypot(((LON-lo)*KX)[None,:],((LAT-la)*KY)[:,None])<4.0]=0
D=np.clip(np.load('depthfield.npy'),0,1); Hs=np.load('grid_hs.npy'); drop=np.load('grid_drop.npy')
r=np.random.default_rng(3)
# blades: random speckle smeared along a lean direction, with a slow sway
L=int(0.45/RES)*2+1; ker=np.zeros((L,L),np.float32); a=m.radians(60)
for t in np.linspace(-1,1,L*2): ker[int(L/2+t*L/2*m.sin(a)*0.98),int(L/2+t*L/2*m.cos(a)*0.98)]=1
ker/=ker.sum()
sp=(r.random((Hp,Wp))<0.18).astype(np.float32)
bl=cv2.filter2D(sp,-1,ker); bl=(bl-bl.mean())/bl.std()
sway=cv2.resize(r.random((Hp//40+2,Wp//40+2)).astype(np.float32),(Wp,Hp),interpolation=cv2.INTER_CUBIC)
blade=np.clip((bl+1.6*cov-1.2+0.4*sway)*1.2,0,1)
dark=np.array([40,86,46],np.float32); light=np.array([104,150,72],np.float32); floor=np.array([92,104,70],np.float32)
col=floor*(1-blade[...,None])+(dark*(1-sway[...,None])+light*sway[...,None])*blade[...,None]
col=col*(0.75+0.35*blade)[...,None]*(1-0.25*drop)[...,None]
k=(0.10+0.55*D)[...,None]; col=col*(1-k)+np.array([24,96,128],np.float32)*k
alpha=np.clip((cov-0.06)/0.12,0,1)*(0.55+0.45*np.clip(cov*1.6,0,1))
Image.fromarray(np.dstack([np.clip(col,0,255).astype(np.uint8),(alpha*255).astype(np.uint8)])).save('T_seagrass.png'); print('saved seagrass')
