# east reef field from SEED (owner, 22 Dec 2026): NSW Statewide Seabed Landforms (DCCEEW 2022, derived from the marine
# LiDAR; Coastal_Marine/SeabedLandforms/MapServer/0), reef-type classes Reefs + Peaks + Scarps + Rugose depressions;
# Plains and Smooth depressions are sand. Inside the old map this matches the drawn reef at IoU 0.73 (recall 0.97,
# precision 0.75; e8_reefsrc.py). The polygons follow the 2 m LiDAR cells, so they are resampled, not drawn as is:
# rasterised at 0.2 m, blurred (sigma 2.5 m: the polygons step in ~5 m stairs) into a continuous score, thresholded at 0.5 +- 0.12 of multi-scale noise
# (edges curve and look organic; moves measured below), sand holes under 15 m2 and reef specks under 4 m2 removed, then faded over 2 m; the tiler
# breaks that fade into whole stones (as s17). Only outside the old box (east of tex.E, or south of tex.S) and never on land.
# -> east_reefA.npy (float16 0..1 on the east grid), v_reef_before_after.jpg
import json,numpy as np,cv2,sys
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb east ext")
NAME=sys.argv[1] if len(sys.argv)>1 else 'east'
B=json.load(open(NAME+'_bounds.json')); T=json.load(open('tex_bounds.json')); RES=B['res']; KX,KY=92505.2,110574.0
Wp=round((B['E']-B['W'])*KX/RES); Hp=round((B['N']-B['S'])*KY/RES)
G=json.load(open('lf_union.geojson')); REEFK={'Reefs','Peaks','Scarps','Depressions and channels Rugose'}
PAD=150 if NAME=='fix' else 0     # round 4: the fix box sits inside the map; rasterise 30 m beyond it so the blur has no border effect
M=np.zeros((Hp+2*PAD,Wp+2*PAD),np.uint8)
for f in G['features']:
    if f['properties']['LANDFORM'] not in REEFK: continue
    gg=f['geometry']; polys=[gg['coordinates']] if gg['type']=='Polygon' else gg['coordinates']
    for pl in polys:
        rings=[np.round((np.c_[(np.array(r)[:,0]-B['W'])*KX/RES,(B['N']-np.array(r)[:,1])*KY/RES]+PAD)*4).astype(np.int32) for r in pl]
        cv2.fillPoly(M,rings[:1],1,shift=2)
        for r in rings[1:]: cv2.fillPoly(M,[r],0,shift=2)
LAND=np.load(NAME+'_land.npy')
if NAME=='south':
    _A=np.load('south_aerial.npy').astype(np.float32); _s=cv2.GaussianBlur(_A,(0,0),2.5); del _A
    _w=((_s[...,2]-_s[...,0])>12)&(_s[...,2]>0.8*_s[...,1])&(_s[...,1]>55); del _s
    _l,_=nd.label(cv2.morphologyEx(_w.astype(np.uint8),cv2.MORPH_OPEN,np.ones((9,9),np.uint8))); _id=_l[Hp-20,20]
    if _id: LAND&=~nd.binary_fill_holes(_l==_id)     # harbour water as e5_sea.py
# round 3: the threshold noise lives on the global z20 pixel lattice, so the east box and the south band agree where they meet
from reeftex import _noise
def gnoise():
    out=np.zeros((Hp,Wp),np.float32); n=2**20*256
    gx=((B['W']+(np.arange(Wp)+0.5)*RES/KX)+180)/360*n
    for y0 in range(0,Hp,512):
        y1=min(Hp,y0+512); la=B['N']-(np.arange(y0,y1)+0.5)*RES/KY
        gy=(1-np.arcsinh(np.tan(np.radians(la)))/np.pi)/2*n
        GX,GY=np.meshgrid(gx,gy)
        out[y0:y1]=0.5*_noise(GX,GY,141,40.0)+0.3*_noise(GX,GY,142,20.0)+0.2*_noise(GX,GY,143,10.0)
    return out
sc=cv2.GaussianBlur(M.astype(np.float32),(0,0),2.5/RES)    # the polygons step in ~5 m stairs: 2.5 m rounds them off
if PAD: sc=sc[PAD:-PAD,PAD:-PAD]; M=M[PAD:-PAD,PAD:-PAD]
nz=gnoise()-0.5
R=(sc>0.5+0.24*nz)&~LAND
R=nd.binary_fill_holes(R) if False else R
lab,k=nd.label(~R); sz=nd.sum(~R,lab,range(1,k+1)); R|=np.isin(lab,1+np.where(sz<375)[0])&~LAND      # sand holes < 15 m2 (round 2: they read as light spots)
lab,k=nd.label(R); sz=nd.sum(R,lab,range(1,k+1)); R&=~np.isin(lab,1+np.where(sz<100)[0])            # specks < 4 m2
LON=B['W']+(np.arange(Wp)+0.5)*RES/KX
LAT=B['N']-(np.arange(Hp)+0.5)*RES/KY
BAND=15.0     # round 3: the east reef also runs 15 m inside the old box's east/south edges, where e6 crossfades it over the old map
outside=(LON>=T['E'])[None,:]|(LAT<T['S'])[:,None]
band=((LON>=T['E']-BAND/KX)[None,:]&(LAT>T['S'])[:,None])|((LAT<T['S']+BAND/KY)[:,None]&(LON>=B['W'])[None,:])
if NAME=='fix': outside=np.ones((Hp,Wp),bool)     # round 4: the fix box is inside the old box; r4_patch.py decides where it is used
R&=outside|(band if NAME=='east' else False)
# edge honesty: how far did the resampled edge move from the polygons'?
e_src=M.astype(bool)^nd.binary_erosion(M.astype(bool)); e_new=R^nd.binary_erosion(R)
dist=nd.distance_transform_edt(~e_src)*RES; sel=e_new&outside&~nd.binary_dilation(LAND,iterations=10)
print('resampled edge vs SEED polygon edge: median %.2f m, p95 %.2f m, max %.2f m'%(np.median(dist[sel]),np.percentile(dist[sel],95),dist[sel].max()))
dc=np.where(R,nd.distance_transform_edt(R),-nd.distance_transform_edt(~R))*RES
A=np.clip(0.5+dc/2.0,0,1).astype(np.float32); A[LAND]=0
np.save(NAME+'_reefA.npy',A.astype(np.float16))
water=~LAND&outside
print(NAME,'reef cover of water %.2f (SEED polygons %.2f)'%(R[water].mean(),M.astype(bool)[water].mean()))
# before/after crop: 150 x 100 m of reef edges mid-box
y0,x0={'east':(2450,1750),'south':(0,4500)}.get(NAME,(0,0)); c=(slice(y0,y0+500),slice(x0,x0+750))
bef=np.dstack([M[c]*200+30]*3).astype(np.uint8); bef[LAND[c]]=(90,70,40)
aft=np.dstack([(A[c]*200+30)]*3).astype(np.uint8); aft[LAND[c]]=(90,70,40)
cv2.imwrite('v_reef_before_after_%s.jpg'%NAME,np.hstack([bef,np.full((500,8,3),255,np.uint8),aft]))
