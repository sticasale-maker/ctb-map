import json,numpy as np,cv2
import contourpy
dep=np.load('dem_cal.npy'); W,E,So,N=151.2890,151.3020,-33.8030,-33.7935; h,w=dep.shape
cd=-dep-0.925; ok=np.isfinite(cd)
v=np.where(ok,cd,0).astype(np.float32); m=ok.astype(np.float32)
s=4.0; z=cv2.GaussianBlur(v,(0,0),s)/np.maximum(cv2.GaussianBlur(m,(0,0),s),1e-3); z[~ok]=np.nan
F=[]
GEN=contourpy.contour_generator(z=np.ma.masked_invalid(z),line_type='Separate')
for lv in range(2,22,2):
    for c in GEN.lines(lv):
        if len(c)<40: continue
        ap=cv2.approxPolyDP(c.astype(np.float32).reshape(-1,1,2),0.6,False)[:,0]
        ll=[[round(float(W+(x+.5)/w*(E-W)),6),round(float(N-(y+.5)/h*(N-So)),6)] for x,y in ap]
        F.append({'type':'Feature','geometry':{'type':'LineString','coordinates':ll},'properties':{'depth':lv}})
json.dump({'type':'FeatureCollection','note':'Depth contours, metres below chart datum (zero tide = AHD - 0.925 m), from NSW Marine LiDAR Topo-Bathy 2018 (NSW DCCEEW, SEED, CC BY), 5 m grid, smoothed','features':F},open('C:/Users/stica/repos/ctb-map/data/contours_seed2018.geojson','w'))
print(len(F),'lines', sorted(set(f['properties']['depth'] for f in F)))
