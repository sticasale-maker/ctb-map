import json,math,numpy as np,cv2
from PIL import Image
from scipy import ndimage as nd
exec(open('paint.py').read().split('# ---------- helpers')[0])          # canvas + raster()
def save(name,rgb,alpha):
    a=np.clip(alpha*255,0,255).astype(np.uint8); Image.fromarray(np.dstack([np.clip(rgb,0,255).astype(np.uint8),a])).save('L_%s.png'%name,optimize=True); print('saved',name)
SG='../sg/'; Zs=np.load(SG+'patches.npz'); RS=float(Zs['res']); box=Zs['box']; c=np.load(SG+'cover_single.npy'); g=json.load(open('../osm/georef.json'))
LON=W_+(np.arange(Wp)+0.5)*RES/KX; LAT=N_-(np.arange(Hp)+0.5)*RES/KY
X=g['X0']+(LON-g['lon0'])*g['kx']; Y=g['Y0']-(LAT-g['lat0'])*g['ky']
MX,MY=np.meshgrid(((X-box[0])/RS-0.5).astype(np.float32),((Y-box[1])/RS-0.5).astype(np.float32))
cov=cv2.remap(c.astype(np.float32),MX,MY,cv2.INTER_LINEAR,borderValue=0)
D=np.load('depthfield.npy'); seabed=np.load('seabed_rgb.npy').astype(np.float32)
r=np.random.default_rng(71)
img=np.ascontiguousarray((seabed*(1-0.55*cov[...,None])+np.array([34,70,40])*0.55*cov[...,None]).astype(np.uint8))
ys,xs=np.nonzero(cov>0.08); w=cov[ys,xs]; w=w/w.sum()
n=int((cov>0.08).sum()*RES*RES*9*cov[cov>0.08].mean())
idx=r.choice(len(xs),n,p=w)
cols=np.array([[46,96,52],[60,118,58],[38,82,46],[78,128,64],[56,104,48]])
lean=math.radians(25)
for k in idx:
    x,y=int(xs[k]),int(ys[k]); a=lean+r.normal(0,0.45); L=(0.25+0.35*r.random())/RES
    c_=cols[r.integers(0,len(cols))]*(0.85+0.3*r.random()); bend=r.normal(0,0.35)
    pts=np.array([(x+math.cos(a+bend*t)*L*t, y-math.sin(a+bend*t)*L*t) for t in np.linspace(0,1,4)],np.int32)
    cv2.polylines(img,[pts],False,tuple(int(v) for v in c_),2,cv2.LINE_AA)
out=img.astype(np.float32); D0=1-np.exp(-2.0*np.clip(D,0,1))[...,None]
out=out*(1-0.35*D0)+np.array([30,90,110])*0.35*D0
save('seagrass',out,np.clip(cov/0.12,0,1)*0.95)
