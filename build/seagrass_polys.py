# Seagrass outlines for data/survey2026.geojson (boat.html reads them): bands 10/40/70% cover
# from sg/cover_video.npy (owner 17 Dec 2026: big patch on the video edge). Run from ctbmap/.
import json,numpy as np,cv2,sys
SG='../sg/'; Z=np.load(SG+'patches.npz'); RES=float(Z['res']); box=Z['box']
c=np.load(SG+'cover_video.npy').astype(np.float32); g=json.load(open('../osm/georef.json'))
def ll(x,y): return g['lon0']+(x-g['X0'])/g['kx'], g['lat0']+(g['Y0']-y)/g['ky']
KX,KY=92505.2,110574.0
# the dark disc at the truck tyre is the tyre, not seagrass (owner 16 Dec 2026)
H,W=c.shape; yy,xx=np.mgrid[0:H,0:W]
for lo,la in [(151.295856,-33.7994377)]:
    x=g['X0']+(lo-g['lon0'])*g['kx']; y=g['Y0']-(la-g['lat0'])*g['ky']
    c[np.hypot(xx-(x-box[0])/RES,yy-(y-box[1])/RES)*RES*1.0<4.0]=0
c=cv2.GaussianBlur(c,(0,0),2)
F=[]
for lo_,name in [(0.1,'sparse (10-40%)'),(0.4,'medium (40-70%)'),(0.7,'dense (70-100%)')]:
    cs,_=cv2.findContours((c>=lo_).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    for cc in cs:
        if cv2.contourArea(cc)*RES*RES<1.0: continue
        pts=[ll(box[0]+(px+0.5)*RES,box[1]+(py+0.5)*RES) for px,py in cv2.approxPolyDP(cc,0.6,True)[:,0,:]]
        pts.append(pts[0])
        F.append({'type':'Feature','geometry':{'type':'Polygon','coordinates':[[[round(a,7),round(b,7)] for a,b in pts]]},
                  'properties':{'layer':'seagrass','band':name,'min':lo_}})
path=sys.argv[1]; d=json.load(open(path))
d['features']=[f for f in d['features'] if f['properties'].get('layer')!='seagrass']+F
json.dump(d,open(path,'w'),separators=(', ',': '))
from collections import Counter; print(Counter(f['properties']['band'] for f in F))
