# tile the west strip into tiles/west_<layer>, same scheme as build/tiler.py (z16-20, WebP).
# painted: opaque west of the old edge, fading to nothing over the 25 m overlap so it melts into the old tiles (which are black west of their edge);
# seabed and uwtint stop exactly at the old edge: both are the same depth formulas as the old layers, so they meet without a blend
import json,math as m,numpy as np,cv2,os,sys
from PIL import Image
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
Image.MAX_IMAGE_PIXELS=None
B=json.load(open('strip_bounds.json')); RES=B['res']; KX,KY=92505.2,110574.0
OUT=r'C:/Users/stica/repos/ctb-map/tiles/'
def layer(im):
    Hp,Wp=im.shape[:2]; lon=B['W']+(np.arange(Wp)+0.5)*RES/KX
    return lon
def tile_layer(im,name,zooms=range(16,21),q=80,comp=False):
    Hp,Wp=im.shape[:2]; cnt=0
    for z in zooms:
        n=2**z; mpp=156543.03*m.cos(m.radians((B['N']+B['S'])/2))/n; f=max(1.0,mpp/RES)
        src=im if f<1.5 else cv2.resize(im,(int(Wp/f),int(Hp/f)),interpolation=cv2.INTER_AREA)
        tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n
        for X in range(int(tx(B['W'])),int(tx(B['E']))+1):
            for Y in range(int(ty(B['N'])),int(ty(B['S']))+1):
                px=(X+(np.arange(256)+0.5)/256); py=(Y+(np.arange(256)+0.5)/256)
                lon=px/n*360-180; lat=np.degrees(np.arctan(np.sinh(np.pi*(1-2*py/n))))
                g=(1 if f<1.5 else f)
                mx=((lon-B['W'])*KX/RES/g-0.5).astype(np.float32); my=((B['N']-lat)*KY/RES/g-0.5).astype(np.float32)
                MX,MY=np.meshgrid(mx,my)
                t=cv2.remap(src,MX,MY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
                if comp:      # top up the old layer only where it falls short: strip alpha w with w + old*(1-w) = target
                    of=OUT+'%s/%d/%d/%d.webp'%(name,z,X,Y)
                    if os.path.exists(of):
                        ao=np.asarray(Image.open(of).convert('RGBA'))[...,3].astype(np.float32)/255; at=t[...,3].astype(np.float32)/255
                        t=t.copy(); t[...,3]=(255*np.clip((at-ao)/np.maximum(1-ao,0.05),0,1)*(at>0)).astype(np.uint8)
                if t[...,3].max()==0: continue
                d=OUT+'west_%s/%d/%d'%(name,z,X); os.makedirs(d,exist_ok=True)
                Image.fromarray(t).save('%s/%d.webp'%(d,Y),quality=q,method=4); cnt+=1
    print(name,cnt,'tiles',flush=True)
lonc=B['W']+(np.arange(round((B['E']-B['W'])*KX/RES))+0.5)*RES/KX
over=np.clip((B['E']-lonc)/(B['E']-B['oldW']),0,1)**1.0          # 1 west of the old edge, 0 at the strip's east end
inside=(lonc<B['oldW']+10/KX).astype(np.float32)   # 10 m past the old edge, topped up against the old tiles (comp) so nothing doubles
P=np.asarray(Image.open('T_paintedA2.png').convert('RGBA')).copy(); P[...,3]=(255*np.minimum(over,1))[None,:].astype(np.uint8)
import os as _o
if not _o.environ.get('SKIP_PAINTED'): tile_layer(P,'painted')
# seabed is opaque in the sea: lie over the old layer and fade out on top of it (5-12 m past the edge), so no gap can open between them
fadeS=np.clip((B['oldW']+12/KX-lonc)/(7/KX),0,1).astype(np.float32)
A=np.asarray(Image.open('T_seabed.png').convert('RGBA')).copy(); A[...,3]=(A[...,3]*fadeS[None,:]).astype(np.uint8); tile_layer(A,'seabed')
# the underwater tint is see-through, so stacking would darken: the plain strip tint here, and s21_uwseam.py then
# partitions it against the old tiles (the old layer owns the tile column holding the old edge; w14)
A=np.asarray(Image.open('T_uwtint.png').convert('RGBA')).copy(); tile_layer(A,'uwtint')
