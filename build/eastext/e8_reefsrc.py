# Reef vs sand for the east box from SEED only (owner, 22 Dec 2026: no GPS sand line, too deep for the satellite).
# Candidates, scored against the old map's reef layers inside BOUNDS.tex (where reef/sand is drawn already):
#  A) NSW Statewide Seabed Landforms (SEED, Coastal_Marine/SeabedLandforms/MapServer/0): reef-type landforms
#  B) roughness of the 1 m LiDAR decode (std of detrended depth in a 5 m window)
import json,math as m,numpy as np,cv2,os,sys
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb east ext")
TL='C:/Users/stica/repos/ctb-map/tiles/'
DB=json.load(open('dem_cal_union.json')); dep=np.load('dem_cal_union.npy'); h,w=dep.shape; d1=(DB['E']-DB['W'])/w
T=json.load(open('tex_bounds.json'))
# --- old map reef mask on the 1 m depth grid (z18 tiles, alpha of the reef layers)
z=18; n=2**z
def gpx(lon,lat): return (lon+180)/360*n*256,(1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2*n*256
LON=DB['W']+(np.arange(w)+0.5)*d1; LAT=DB['N']-(np.arange(h)+0.5)*d1
GX,GY=np.meshgrid(*[np.asarray(v,np.float64) for v in (gpx(LON,LAT[0])[0],gpx(LON[0],LAT)[1])])
old=np.zeros((h,w),np.float32); cache={}
inT=(LON[None,:]>T['W'])&(LON[None,:]<T['E'])&(LAT[:,None]<T['N'])&(LAT[:,None]>T['S'])
for L in ['shore','kelp','deepreef','boulders','fringe']:
    for X in range(int(GX[inT].min()//256),int(GX[inT].max()//256)+1):
        for Y in range(int(GY[inT].min()//256),int(GY[inT].max()//256)+1):
            p=TL+'%s/%d/%d/%d.webp'%(L,z,X,Y)
            if not os.path.exists(p): continue
            a=np.asarray(Image.open(p).convert('RGBA'))[...,3]/255.
            sel=inT&(GX//256==X)&(GY//256==Y)
            old[sel]=np.maximum(old[sel],a[(GY[sel]-Y*256).astype(int),(GX[sel]-X*256).astype(int)])
water=np.isfinite(dep)&inT
OLD=(cv2.GaussianBlur(old,(0,0),2)>0.5)&water
print('old map: water cells %d, reef fraction %.2f'%(water.sum(),OLD[water].mean()))
np.save('oldreef_1m.npy',OLD)
def score(M,name):
    M=M&water; tp=(M&OLD).sum(); fp=(M&~OLD).sum(); fn=(~M&OLD&water).sum()
    print('%-34s IoU %.2f  precision %.2f  recall %.2f'%(name,tp/(tp+fp+fn),tp/max(tp+fp,1),tp/max(tp+fn,1)))
# --- A) landforms
G=json.load(open('lf_union.geojson'))
cls={}
for f in G['features']:
    k=f['properties']['LANDFORM']; mk=cls.setdefault(k,np.zeros((h,w),np.uint8))
    gg=f['geometry']; polys=[gg['coordinates']] if gg['type']=='Polygon' else gg['coordinates']
    for pl in polys:
        rings=[np.round(np.c_[(np.array(r)[:,0]-DB['W'])/d1,(DB['N']-np.array(r)[:,1])/d1]*4).astype(np.int32) for r in pl]
        cv2.fillPoly(mk,rings[:1],1,shift=2)
        for r in rings[1:]: cv2.fillPoly(mk,[r],0,shift=2)
for k,v in cls.items(): print('  landform %-34s cover in old box %.3f, in east %.3f'%(k,(v>0)[water].mean(),(v>0)[np.isfinite(dep)&(LON[None,:]>T['E'])].mean()))
REEFK=['Reefs','Peaks','Scarps','Depressions and channels Rugose']
LF=np.zeros((h,w),bool)
for k in REEFK:
    if k in cls: LF|=cls[k]>0
score(LF,'A landforms (reef-type classes)')
np.save('lf_reef_1m.npy',LF)
# --- B) roughness
D=np.where(np.isfinite(dep),dep,0).astype(np.float32); V=np.isfinite(dep).astype(np.float32)
def nb(x,s): return cv2.GaussianBlur(x,(0,0),s)/np.maximum(cv2.GaussianBlur(V,(0,0),s),1e-3)
tr=nb(D*V,8)                                       # 8 m trend
r=(D-tr)*V; rough=np.sqrt(np.maximum(nb(r*r*V,2.5)-nb(r*V,2.5)**2,0))
np.save('rough_1m.npy',rough.astype(np.float32))
best=None
for t in (0.05,0.08,0.1,0.12,0.15,0.2,0.25,0.3):
    M=rough>t; Mw=M&water; tp=(Mw&OLD).sum(); fp=(Mw&~OLD).sum(); fn=(~Mw&OLD&water).sum(); iou=tp/(tp+fp+fn)
    print('B roughness > %.2f m  IoU %.2f  prec %.2f rec %.2f'%(t,iou,tp/max(tp+fp,1),tp/max(tp+fn,1)))
    if best is None or iou>best[0]: best=(iou,t)
print('best roughness threshold',best)
score(LF|(rough>best[1]),'A or B')
score(LF&(rough>best[1]*0.6),'A and B(0.6t)')
