# Seagrass Spy map picture from the live diver map's tiles (owner 18 Dec 2026: "switch the old map with the new map").
# Same frame and scale as the old spy/ctb-map.jpg (CTB@2x at half size, 2.83 px per m, GEO fit in spy/index.html),
# so every landmark, the walk and the solver stay as they are. Layers stacked as on the map, Underwater style (default).
import math,os,numpy as np
from PIL import Image
R='C:/Users/stica/repos/ctb-map/'
W,H=2528,1744; DPM=5.66*0.5
G=dict(lat0=-33.8,lon0=151.29,kx=92505.19111961823,ky=110574,X0=-97.94869205840365,Y0=510.67747274622786)
Z=19; N=2**Z
jj,ii=np.mgrid[0:H,0:W].astype(np.float64)
X=(ii+.5)/DPM; Y=(jj+.5)/DPM
lat=G['lat0']+(G['Y0']-Y)/G['ky']; lon=G['lon0']+(X-G['X0'])/G['kx']
tx=(lon+180)/360*N*256
ty=(1-math.log(1)-np.log(np.tan(np.radians(lat))+1/np.cos(np.radians(lat)))/math.pi)/2*N*256
out=np.zeros((H,W,3),np.float64); out[:]=(16,40,62)
cache={}
def tile(layer,x,y):
    k=(layer,x,y)
    if k not in cache:
        p=f'{R}tiles/{layer}/{Z}/{x}/{y}.webp'
        cache[k]=np.asarray(Image.open(p).convert('RGBA'),np.float64) if os.path.exists(p) else None
    return cache[k]
txi=np.floor(tx).astype(int); tyi=np.floor(ty).astype(int)
for layer in ['painted','seabed','kelp','shore','deepreef','boulders','fringe','seagrass','uwtint']:
    rgba=np.zeros((H,W,4))
    for (bx,by) in set(zip((txi//256).ravel().tolist(),(tyi//256).ravel().tolist())):
        t=tile(layer,bx,by)
        if t is None: continue
        m=(txi//256==bx)&(tyi//256==by)
        rgba[m]=t[tyi[m]%256,txi[m]%256]
    a=rgba[...,3:4]/255
    out=out*(1-a)+rgba[...,:3]*a
    print(layer,'done')
Image.fromarray(out.clip(0,255).astype(np.uint8)).save(R+'spy/ctb-map-2026.jpg',quality=86)
print('lat',lat.min(),lat.max(),'lon',lon.min(),lon.max())
