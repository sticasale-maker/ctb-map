# land mask on a box grid: landward side of the OSM coastline (as westext/s2_land.py), sea = the components holding the
# open-sea seed points. usage: python e4_land.py east|south  -> <box>_land.npy (bool) + v_<box>_land.jpg overlay
import json,numpy as np,cv2,sys
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb east ext")
NAME=sys.argv[1]
B=json.load(open(NAME+'_bounds.json')); RES=B['res']; KX,KY=92505.2,110574.0
Wp=round((B['E']-B['W'])*KX/RES); Hp=round((B['N']-B['S'])*KY/RES)
px=lambda lon,lat:((lon-B['W'])*KX/RES,(B['N']-lat)*KY/RES)
O=json.load(open('osmland/land.json',encoding='utf-8'))['elements']
bar=np.zeros((Hp,Wp),np.uint8)
for e in O:
    if e.get('tags',{}).get('natural')=='coastline':
        pts=np.round(np.array([px(p['lon'],p['lat']) for p in e['geometry']])).astype(np.int32); cv2.polylines(bar,[pts],False,1,3)
lab,_=nd.label(bar==0)
SEEDS={'east':[(151.3090,-33.7960),(151.3090,-33.8080)],'south':[]}[NAME]   # south: harbour water comes from the aerial (e5)
ids=set()
for lo,la in SEEDS:
    x,y=px(lo,la); ids.add(lab[int(y),int(x)])
if NAME=='south':     # round 3: the sea the east box has in the 5 m overlap seeds the south band's sea (one coastline, no seam)
    EB=json.load(open('east_bounds.json')); EL=np.load('east_land.npy')
    xs=np.arange(Wp); lon=B['W']+(xs+0.5)*RES/KX; cols=xs[lon>=EB['W']]
    for y in range(0,Hp,5):
        la=B['N']-(y+0.5)*RES/KY; ey=int((EB['N']-la)*KY/RES)
        if not (0<=ey<EL.shape[0]): continue
        for x in cols[::3]:
            ex=int((B['W']+(x+0.5)*RES/KX-EB['W'])*KX/RES)
            if 0<=ex<EL.shape[1] and not EL[ey,ex] and bar[y,x]==0: ids.add(lab[y,x])
ids.discard(0); sea=np.isin(lab,list(ids)); sea=nd.binary_dilation(sea,iterations=2)&(bar>0)|sea
LAND=~sea; np.save(NAME+'_land.npy',LAND); print(NAME,'land frac %.3f'%LAND.mean(),'sea comps',ids)
A=np.load(NAME+'_aerial.npy'); v=A.copy(); edge=LAND^nd.binary_erosion(LAND,iterations=3); v[edge]=(255,0,255)
cv2.imwrite('v_%s_land.jpg'%NAME,cv2.cvtColor(cv2.resize(v,None,fx=0.25,fy=0.25,interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2BGR))
