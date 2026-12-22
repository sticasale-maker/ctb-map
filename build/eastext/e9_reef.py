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
B=json.load(open('east_bounds.json')); T=json.load(open('tex_bounds.json')); RES=B['res']; KX,KY=92505.2,110574.0
Wp=round((B['E']-B['W'])*KX/RES); Hp=round((B['N']-B['S'])*KY/RES)
G=json.load(open('lf_union.geojson')); REEFK={'Reefs','Peaks','Scarps','Depressions and channels Rugose'}
M=np.zeros((Hp,Wp),np.uint8)
for f in G['features']:
    if f['properties']['LANDFORM'] not in REEFK: continue
    gg=f['geometry']; polys=[gg['coordinates']] if gg['type']=='Polygon' else gg['coordinates']
    for pl in polys:
        rings=[np.round(np.c_[(np.array(r)[:,0]-B['W'])*KX/RES,(B['N']-np.array(r)[:,1])*KY/RES]*4).astype(np.int32) for r in pl]
        cv2.fillPoly(M,rings[:1],1,shift=2)
        for r in rings[1:]: cv2.fillPoly(M,[r],0,shift=2)
LAND=np.load('east_land.npy')
def noise(scale_m,oct=3,seed=0):
    r=np.random.default_rng(seed); out=np.zeros((Hp,Wp),np.float32); amp=1; tot=0; s=scale_m/RES
    for o in range(oct):
        ss=max(2,int(s/(2**o))); h,w=Hp//ss+3,Wp//ss+3
        out+=amp*cv2.resize(r.random((h,w)).astype(np.float32),(w*ss,h*ss),interpolation=cv2.INTER_CUBIC)[:Hp,:Wp]; tot+=amp; amp*=0.5
    return out/tot
sc=cv2.GaussianBlur(M.astype(np.float32),(0,0),2.5/RES)    # the polygons step in ~5 m stairs: 2.5 m rounds them off
nz=noise(5,3,41)-0.5
R=(sc>0.5+0.24*nz)&~LAND
R=nd.binary_fill_holes(R) if False else R
lab,k=nd.label(~R); sz=nd.sum(~R,lab,range(1,k+1)); R|=np.isin(lab,1+np.where(sz<375)[0])&~LAND      # sand holes < 15 m2 (round 2: they read as light spots)
lab,k=nd.label(R); sz=nd.sum(R,lab,range(1,k+1)); R&=~np.isin(lab,1+np.where(sz<100)[0])            # specks < 4 m2
LON=B['W']+(np.arange(Wp)+0.5)*RES/KX
LAT=B['N']-(np.arange(Hp)+0.5)*RES/KY
R&=(LON>=T['E'])[None,:]|(LAT<T['S'])[:,None]      # outside the old box only
# edge honesty: how far did the resampled edge move from the polygons'?
e_src=M.astype(bool)^nd.binary_erosion(M.astype(bool)); e_new=R^nd.binary_erosion(R)
dist=nd.distance_transform_edt(~e_src)*RES; sel=e_new&(LON>=T['E']+5/KX)[None,:]&~nd.binary_dilation(LAND,iterations=10)
print('resampled edge vs SEED polygon edge: median %.2f m, p95 %.2f m, max %.2f m'%(np.median(dist[sel]),np.percentile(dist[sel],95),dist[sel].max()))
dc=np.where(R,nd.distance_transform_edt(R),-nd.distance_transform_edt(~R))*RES
A=np.clip(0.5+dc/2.0,0,1).astype(np.float32); A[LAND]=0
np.save('east_reefA.npy',A.astype(np.float16))
water=~LAND&(LON>=T['E'])[None,:]
print('east reef cover of water %.2f (SEED polygons %.2f)'%(R[water].mean(),M.astype(bool)[water].mean()))
# before/after crop: 150 x 100 m of reef edges mid-box
y0,x0=2450,1750; c=(slice(y0,y0+500),slice(x0,x0+750))
bef=np.dstack([M[c]*200+30]*3).astype(np.uint8); bef[LAND[c]]=(90,70,40)
aft=np.dstack([(A[c]*200+30)]*3).astype(np.uint8); aft[LAND[c]]=(90,70,40)
cv2.imwrite('v_reef_before_after.jpg',np.hstack([bef,np.full((500,8,3),255,np.uint8),aft]))
