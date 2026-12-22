# Depth contours from the NSW 2018 marine LiDAR (SEED), chart datum.
# owner 19 Dec 2026: smoother lines, every 1 m, so the map can offer 1, 2 or 5 m intervals.
# Input: the 1 m calibrated decode (AHD) and its box. 22 Dec 2026: the union box (old map + east/south extension) from
# build/eastext/e1_depth.py, square pixels: dem_cal_union.npy + dem_cal_union.json (W E S N). The old 17 Dec input
# (seed_depth_calib.py) was mis-registered north-south (ArcGIS widened its bbox), so it is not used any more.
import json,sys,os,numpy as np,cv2
import contourpy
SRC=sys.argv[1] if len(sys.argv)>1 else 'dem_cal_union.npy'
BX=json.load(open(os.path.splitext(SRC)[0]+'.json'))
dep=np.load(SRC); W,E,So,N=BX['W'],BX['E'],BX['S'],BX['N']; h,w=dep.shape
OUT=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'data','contours_seed2018.geojson')
cd=-dep-0.925; ok=np.isfinite(cd)
v=np.where(ok,cd,0).astype(np.float32); m=ok.astype(np.float32)
s=7.0   # was 4: the depths are decoded from a colour ramp, so the grid steps; a wider blur takes the stairs out
z=cv2.GaussianBlur(v,(0,0),s)/np.maximum(cv2.GaussianBlur(m,(0,0),s),1e-3); z[~ok]=np.nan
def along(p,sg=5.0):
    # resample at 1 cell and smooth the line itself, so the colour-ramp stairs do not show as wiggles
    closed=np.allclose(p[0],p[-1]); d=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]
    t=np.arange(0,d[-1],1.0); q=np.c_[np.interp(t,d,p[:,0]),np.interp(t,d,p[:,1])]
    k=np.exp(-0.5*(np.arange(-3*sg,3*sg+1)/sg)**2); k/=k.sum(); r=len(k)//2
    if closed: e=np.vstack([q[-r:],q,q[:r]]); out=np.c_[np.convolve(e[:,0],k,'valid'),np.convolve(e[:,1],k,'valid')]; return np.vstack([out,out[:1]])
    e=np.vstack([np.repeat(q[:1],r,0),q,np.repeat(q[-1:],r,0)]); out=np.c_[np.convolve(e[:,0],k,'valid'),np.convolve(e[:,1],k,'valid')]
    out[0],out[-1]=q[0],q[-1]; return out
def chaikin(p,n=3):
    closed=np.allclose(p[0],p[-1])
    for _ in range(n):
        q=p[:-1]*.75+p[1:]*.25; r=p[:-1]*.25+p[1:]*.75
        mid=np.empty((2*len(q),2)); mid[0::2]=q; mid[1::2]=r
        p=np.vstack([mid,mid[:1]]) if closed else np.vstack([p[:1],mid,p[-1:]])
    return p
F=[]
GEN=contourpy.contour_generator(z=np.ma.masked_invalid(z),line_type='Separate')
for lv in range(1,36):   # 22 Dec 2026: the extension reaches ~33 m off North Head
    for c in GEN.lines(lv):
        if len(c)<50: continue
        p=along(c.astype(np.float64))
        ap=cv2.approxPolyDP(p.astype(np.float32).reshape(-1,1,2),0.35,False)[:,0]
        ll=[[round(float(W+(x+.5)/w*(E-W)),6),round(float(N-(y+.5)/h*(N-So)),6)] for x,y in ap]
        F.append({'type':'Feature','geometry':{'type':'LineString','coordinates':ll},'properties':{'depth':lv}})
json.dump({'type':'FeatureCollection','note':'Depth contours every 1 m, metres below chart datum (zero tide = AHD - 0.925 m), from NSW Marine LiDAR Topo-Bathy 2018 (NSW DCCEEW, SEED, CC BY), smoothed','features':F},open(OUT,'w'),separators=(',',':'))
print(len(F),'lines', sorted(set(f['properties']['depth'] for f in F)))
