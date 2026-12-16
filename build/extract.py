import math
import json,pickle,numpy as np,cv2
from scipy import ndimage as nd
G=json.load(open('georef_gps.json'))
def ll(x,y):  # pdf pt -> [lon,lat]
    e=G['a']*x+G['b']*y+G['tx']; n=G['b']*x-G['a']*y+G['ty']
    return [round(G['lon0']+e/G['kx'],7), round(G['lat0']+n/G['ky'],7)]
dr=pickle.load(open('drawings.pkl','rb'))
def bez(p0,p1,p2,p3,n=10):
    t=np.linspace(0,1,n)[:,None]; P=[np.array([q.x,q.y]) for q in (p0,p1,p2,p3)]
    return ((1-t)**3*P[0]+3*(1-t)**2*t*P[1]+3*(1-t)*t**2*P[2]+t**3*P[3]).tolist()
def paths(x):
    out=[];cur=[]
    for it in x['items']:
        a=it[1]
        if cur and (abs(cur[-1][0]-a.x)>0.05 or abs(cur[-1][1]-a.y)>0.05): out.append(cur);cur=[]
        if it[0]=='l': cur=(cur or [[a.x,a.y]])+[[it[2].x,it[2].y]]
        elif it[0]=='c': cur=(cur or [])+bez(*it[1:5])
    if cur: out.append(cur)
    return out
feats=[]
def F(geom,props): feats.append({'type':'Feature','geometry':geom,'properties':props})
# ---- vector lines
for idx,layer,name in [(1190,'reserve','Cabbage Tree Bay Aquatic Reserve boundary'),(1684,'line8','8 m depth line at 0.2 m low tide (earlier survey)'),
                       (1687,'line8','8 m depth line at 2 m high tide (earlier survey)'),(1689,'weedyland','Weedyland (generic area)'),
                       (1251,'goggles','Goggles Graveyard'),(1674,'pocillopora','Pocillopora aliciae transect')]:
    for p in paths(dr[idx]): F({'type':'LineString','coordinates':[ll(*q) for q in p]},{'layer':layer,'name':name})
# ---- water depth shading bands (nested shapes, shallow->deep order as drawn)
for k,idx in enumerate(range(203,214)):
    rings=[[ll(*q) for q in p] for p in paths(dr[idx]) if len(p)>3]
    for r in rings: r.append(r[0])
    if rings: F({'type':'Polygon','coordinates':rings},{'layer':'depthshade','band':k})
# ---- zones traced from the colour classes
cls=np.load('cls.npy'); S=1.5
land=np.load('landmask.npy')
bad=(cls==0)|((cls==6)&~land)
for x0,y0,x1,y1 in [(469,100,2170,265),(85,385,880,825),(150,115,380,335),(100,935,1135,1000)]:
    bad[int(y0*S):int(y1*S),int(x0*S):int(x1*S)]=True
# lines and label boxes take the class of the nearest real zone
bad=nd.binary_dilation(bad,iterations=2)
idx=nd.distance_transform_edt(bad,return_distances=False,return_indices=True)
cls=cls[idx[0],idx[1]]
out=np.zeros_like(cls); best=np.zeros(cls.shape,np.float32)
for i in range(1,6):
    sm=nd.uniform_filter((cls==i).astype(np.float32),25); m=sm>best; out[m]=i; best[m]=sm[m]
rf=nd.binary_opening(cls==2,iterations=2); cls=out; cls[rf]=2; cls[land]=6
# owner 16 Dec 2026: the eastern fringe around the Pocillopora transect is barren boulders
lf,nf=nd.label(cls==3)
for i in range(1,nf+1):
    if np.nonzero(lf==i)[1].min()/S>2100: cls[lf==i]=5
# owner 16 Dec 2026: barren boulders reach the blue line drawn from The Big Cube round to the east reef
bl=json.load(open('boulder_line_pt.json'))
ring=np.array([[x*S,y*S] for x,y in bl]+[[bl[-1][0]*S,1150*S],[bl[0][0]*S,1150*S]],np.int32)
pm=np.zeros(cls.shape,np.uint8); cv2.fillPoly(pm,[ring],1)
cls[(pm>0)&np.isin(cls,[1,3])]=5
# owner 16 Dec 2026 (2): barren boulders reach the blue line from The Big Cube up to The Dragon Tooth (35 m band on the boulder side)
b2=np.array(json.load(open('boulder_line2_pt.json')))*S      # the line itself, in grid px
gg=json.load(open('georef_gps.json')); mpp=math.sqrt(gg['a']**2+gg['b']**2)/S   # metres per grid px
def to_px(lon,lat):
    e=(lon-gg['lon0'])*gg['kx']-gg['tx']; n=(lat-gg['lat0'])*gg['ky']-gg['ty']; dd=gg['a']**2+gg['b']**2
    return np.array([(gg['a']*e+gg['b']*n)/dd,(gg['b']*e-gg['a']*n)/dd])*S
ln=np.ones(cls.shape,np.uint8); cv2.polylines(ln,[b2.astype(np.int32)],False,0,1)
dist,(iy,ix)=nd.distance_transform_edt(ln,return_indices=True)
tg=np.gradient(b2,axis=0); tg/=np.linalg.norm(tg,axis=1)[:,None]
lp=np.argwhere(ln==0)                                           # line pixels (y,x)
kk=np.argmin(((b2[None,:,:]-lp[:,None,::-1])**2).sum(2),1)
TX=np.zeros(cls.shape,np.float32); TY=np.zeros(cls.shape,np.float32)
TX[lp[:,0],lp[:,1]]=tg[kk,0]; TY[lp[:,0],lp[:,1]]=tg[kk,1]
YY,XX=np.indices(cls.shape)
cr=TX[iy,ix]*(YY-iy)-TY[iy,ix]*(XX-ix); del YY,XX
sx,sy=to_px(151.296793,-33.798058).astype(int)                 # Stargazer Rock is on the boulder side
side=np.sign(cr[sy,sx])
band=(dist*mpp<=35)&(np.sign(cr)==side)
# stop at the line's ends: the nearest line point must not be an end vertex (no caps)
endk=np.zeros(cls.shape,bool); endk[lp[:,0],lp[:,1]]=(kk==0)|(kk==len(b2)-1)
band&=~endk[iy,ix]
cls[band&np.isin(cls,[1,2,3])]=5
print('boulder line 2 px',int((band&np.isin(cls,[5])).sum()))
# owner 17 Dec 2026: the band along the west edge of the boulders, below the kelp at The Big Cube, is the same kelp reef
_gg=json.load(open('georef_gps.json')); _dd=_gg['a']**2+_gg['b']**2; _mpp=math.sqrt(_dd)/S
def _pt(lon,lat):
    e=(lon-_gg['lon0'])*_gg['kx']-_gg['tx']; n=(lat-_gg['lat0'])*_gg['ky']-_gg['ty']; return ((_gg['a']*e+_gg['b']*n)/_dd*S,(_gg['b']*e-_gg['a']*n)/_dd*S)
_box=np.array([_pt(lo,la) for lo,la in [(151.2957,-33.7985),(151.2966,-33.7985),(151.2966,-33.7994),(151.2957,-33.7994)]],np.int32)
_bm=np.zeros(cls.shape,np.uint8); cv2.fillPoly(_bm,[_box],1)
# owner 17 Dec 2026: carry it round the south edge of the boulders to the headland
_box2=np.array([_pt(lo,la) for lo,la in [(151.2962,-33.7993),(151.2978,-33.7993),(151.2978,-33.8001),(151.2962,-33.8001)]],np.int32)
cv2.fillPoly(_bm,[_box2],1)
_ds=nd.distance_transform_edt(~np.isin(cls,[1,4]))*_mpp
cls[(_bm>0)&(((cls==5)&(_ds<=8))|(cls==4))]=2
print('west-edge kelp band px',int(((_bm>0)&(cls==2)&(_ds<=8)).sum()))
# owner 17 Dec 2026: south-shore reef/sand line comes from build/shore_trace_2026-07.* and is applied in paint2.py at 0.2 m (finer than this grid)
# owner 16 Dec 2026: scattered boulders (~20% cover) on sand around Sarah's outboard
sp=json.load(open('scattered_pt.json'))
pm=np.zeros(cls.shape,np.uint8); cv2.fillPoly(pm,[np.array([[x*S,y*S] for x,y in sp],np.int32)],1)
cls[(pm>0)&(cls!=6)]=7
np.save('cls_clean.npy',cls)
excl=np.zeros(cls.shape,bool)
names={2:('reef','Reef'),3:('fringe','Reef fringe'),4:('shore','Shallow rocky reef'),5:('boulders','Barren boulders'),7:('scattered','Scattered boulders')}
for c,(layer,name) in names.items():
    m=(cls==c)&~excl
    m=nd.binary_opening(m,iterations=2); m=nd.binary_closing(m,iterations=3)
    lab,n=nd.label(m); sz=nd.sum(m,lab,range(1,n+1)); keep=np.isin(lab,1+np.flatnonzero(sz>=60))
    cs,hier=cv2.findContours(keep.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if hier is None: continue
    hier=hier[0]
    for i,cnt in enumerate(cs):
        if hier[i][3]!=-1 or cv2.contourArea(cnt)<60: continue
        def ring(cc):
            cc=cv2.approxPolyDP(cc,1.0,True)[:,0,:]; r=[ll(px/S,py/S) for px,py in cc]; r.append(r[0]); return r
        rings=[ring(cnt)]; j=hier[i][2]
        while j!=-1:
            if cv2.contourArea(cs[j])>=40 and len(cs[j])>=3: rings.append(ring(cs[j]))
            j=hier[j][0]
        if len(rings[0])>=4: F({'type':'Polygon','coordinates':rings},{'layer':layer,'name':name})
json.dump({'type':'FeatureCollection','features':feats},open('ctb_zones.geojson','w'))
import collections; print(collections.Counter(f['properties']['layer'] for f in feats))
