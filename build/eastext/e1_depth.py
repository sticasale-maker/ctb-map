# Re-decode the NSW Marine LiDAR 2018 (layer 2) for the UNION box with the method of build/seed_depth_calib.py
# (export the coloured DEM at ~1 m, invert the legend ramp, isotonic-calibrate against identify point values).
# FIX (22 Dec 2026): ArcGIS export forces square pixels in degrees and silently widens the bbox. The 17 Dec export asked for
# N -33.7935 S -33.8030 at 1200x1050 and got N -33.7925625 S -33.8039375 (see the f=json extent), so the old grid was
# stretched north-south (up to ~100 m at its top/bottom rows). Here the request has square pixels, and the extent the
# server reports is asserted before use.
import json,base64,io,urllib.request,urllib.parse,numpy as np,time,cv2,os,sys
from PIL import Image
from scipy.spatial import cKDTree
from sklearn.isotonic import IsotonicRegression
S='https://mapprod2.environment.nsw.gov.au/arcgis/rest/services/Coastal_Marine/NSW_Marine_Lidar_Bathymetry_Data_2018/MapServer'
OLDSEED=r'C:/Users/stica/AppData/Local/Temp/claude/s/652016365131/scratchpad/seed/'
REPO='C:/Users/stica/repos/ctb-map/'
d1=0.013/1200                                    # 1 m (lon) pixel, square in degrees
W,N=151.2890,-33.7935; w=1894; h=1385; E=W+w*d1; So=N-h*d1
q=dict(bbox=f'{W},{So},{E},{N}',bboxSR=4326,imageSR=4326,size=f'{w},{h}',layers='show:2',format='png32',transparent='true')
ext=json.load(urllib.request.urlopen(S+'/export?'+urllib.parse.urlencode(dict(q,f='json'))))['extent']
assert abs(ext['xmin']-W)<1e-9 and abs(ext['xmax']-E)<1e-9 and abs(ext['ymin']-So)<1e-9 and abs(ext['ymax']-N)<1e-9, ext
print('export extent as asked',W,E,So,N,w,h)
if not os.path.exists('dem_union.png'):
    open('dem_union.png','wb').write(urllib.request.urlopen(S+'/export?'+urllib.parse.urlencode(dict(q,f='image')),timeout=120).read())
d=json.load(urllib.request.urlopen(S+'/legend?f=json'))
L=[l for l in d['layers'] if l['layerId']==2][0]['legend']
ramp=np.vstack([np.array(Image.open(io.BytesIO(base64.b64decode(x['imageData']))).convert('RGB'))[:,10] for x in L]).astype(np.float32)
t=np.linspace(0,len(ramp)-1,4000); R=np.array([np.interp(t,np.arange(len(ramp)),ramp[:,k]) for k in range(3)]).T
a=np.array(Image.open('dem_union.png').convert('RGBA')).astype(np.float32); ok=a[...,3]>200; print('shape',a.shape,'valid',ok.mean())
T=np.full(a.shape[:2],np.nan,np.float32); _,idx=cKDTree(R).query(a[...,:3][ok]); T[ok]=idx/4000.
def Tat(lo,la):
    j=int((lo-W)/d1); i=int((N-la)/d1); return T[i,j] if 0<=i<h and 0<=j<w else np.nan
# calibration points (lon, lat, identify value m AHD): the 17 Dec 130 + 155 taken 22 Dec, kept in calib_pts_2018.json
pts=json.load(open('calib_pts_2018.json'))['pts']
P=np.array([(Tat(lo,la),v,lo,la) for lo,la,v in pts]); P=P[np.isfinite(P[:,0])]
ir=IsotonicRegression(increasing=False,out_of_bounds='clip').fit(P[:,0],P[:,1])
res=ir.predict(P[:,0])-P[:,1]
nw=(P[:,2]>151.302)|(P[:,3]<-33.803)
print('calibration n %d  resid rms %.2f  max %.2f   (new area n %d rms %.2f max %.2f)'%(len(P),np.sqrt((res**2).mean()),np.abs(res).max(),nw.sum(),np.sqrt((res[nw]**2).mean()),np.abs(res[nw]).max()))
dep=np.full(T.shape,np.nan,np.float32); dep[ok]=ir.predict(T[ok]); np.save('dem_cal_union.npy',dep)
json.dump({'W':W,'E':E,'N':N,'S':So,'w':w,'h':h},open('dem_cal_union.json','w'))
# ---- 2 m grid in the page's format: cells 0.013/600 lon x 0.0095/525 lat (2.0 x 2.0 m), old grid's origin, extended
cx=0.013/600; cy=0.0095/525; gw=947; gh=829; GE=W+gw*cx; GS=N-gh*cy
# sample the 1 m grid at 4 sub-points per cell (nan-aware mean; cell valid if >= half its sub-points are)
ss=4; lo=W+(np.arange(gw*ss)+0.5)*cx/ss; la=N-(np.arange(gh*ss)+0.5)*cy/ss
MX,MY=np.meshgrid(((lo-W)/d1-0.5).astype(np.float32),((N-la)/d1-0.5).astype(np.float32))
cd=-dep-0.925; v=np.where(np.isfinite(cd),cd,0).astype(np.float32); m=np.isfinite(cd).astype(np.float32)
vs=cv2.remap(v*m,MX,MY,cv2.INTER_LINEAR); ms=cv2.remap(m,MX,MY,cv2.INTER_LINEAR)
vs=vs.reshape(gh,ss,gw,ss).sum((1,3)); ms=ms.reshape(gh,ss,gw,ss).sum((1,3))
G=np.where(ms>=ss*ss/2,vs/np.maximum(ms,1e-6),np.nan)
png=np.where(np.isfinite(G),np.clip(np.round(G*10),0,254),255).astype(np.uint8)
# ---- compare with the old grid inside the old box
import subprocess
gs=lambda f: subprocess.run(['git','-C',REPO,'show','db9d6c11:'+f],capture_output=True).stdout   # the 17 Dec grid
DJ=json.loads(gs('data/depth_seed2018.json')); OP=cv2.imdecode(np.frombuffer(gs('data/depth_seed2018.png'),np.uint8),0)
sub=png[:DJ['h'],:DJ['w']]; mm=(sub!=255)&(OP!=255); dd=(sub.astype(float)-OP)[mm]*0.1
print('vs the committed grid (as committed): median |d| %.2f m  p90 %.2f  max %.2f  n %d'%(np.median(np.abs(dd)),np.percentile(np.abs(dd),90),np.abs(dd).max(),mm.sum()))
# and vs the old decode put where ArcGIS says it was (N -33.7925625, 1200x1050 square pixels)
od=np.load(OLDSEED+'dem_cal.npy'); oN=-33.7925625
MX2,MY2=np.meshgrid(((lo-W)/d1-0.5).astype(np.float32),((oN-la)/d1-0.5).astype(np.float32))
ocd=-od-0.925; ov=np.where(np.isfinite(ocd),ocd,0).astype(np.float32); om=np.isfinite(ocd).astype(np.float32)
a_=cv2.remap(ov*om,MX2,MY2,cv2.INTER_LINEAR,borderValue=0).reshape(gh,ss,gw,ss).sum((1,3)); b_=cv2.remap(om,MX2,MY2,cv2.INTER_LINEAR,borderValue=0).reshape(gh,ss,gw,ss).sum((1,3))
OG=np.where(b_>=8,a_/np.maximum(b_,1e-6),np.nan); mm2=np.isfinite(OG)&np.isfinite(G); d2=(G-OG)[mm2]
print('vs the 17 Dec decode re-registered: median |d| %.2f m  p90 %.2f  max %.2f  n %d'%(np.median(np.abs(d2)),np.percentile(np.abs(d2),90),np.abs(d2).max(),mm2.sum()))
np.save('G2m.npy',G)
os.makedirs('out',exist_ok=True)
cv2.imwrite('out/depth_seed2018.png',png)
J=dict(DJ); J.update({'W':W,'E':round(GE,9),'S':round(GS,9),'N':N,'w':gw,'h':gh,
  'note':'22 Dec 2026: extended east/south to the North Head coast and re-registered (the 17 Dec export was stretched north-south by ArcGIS bbox widening)','source':'NSW Marine LiDAR Topo-Bathy 2018, SEED, CC BY; decoded from the map service and calibrated against %d point values (22 Dec 2026: re-registered, square-pixel export)'%len(P)})
json.dump(J,open('out/depth_seed2018.json','w')); print(J)
