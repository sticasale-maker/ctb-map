# owner 18 Dec 2026: habitat layer in the reserve's own classes (NSW DPIRD subtidal habitats), from the painted layers + 2018 survey depths
import sys; sys.path.insert(0,r'C:\Users\stica'); import heavyq; heavyq.hold('ctb habitats')
import json,numpy as np,cv2
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
B=json.load(open('tex_bounds.json')); F=5                      # 0.2 m -> 1 m
def al(n):
    a=np.asarray(Image.open('T_%s.png'%n))[...,3].astype(np.float32)/255
    return cv2.resize(a,(a.shape[1]//F,a.shape[0]//F),interpolation=cv2.INTER_AREA)
sh,kp,dp,bo,fr,sb=[al(n) for n in ['shore','kelp','deepreef','boulders','fringe','seabed']]
la=np.asarray(Image.open('T_land2.png'))[...,3].astype(np.float32)/255; la=cv2.resize(la,(sh.shape[1],sh.shape[0]),interpolation=cv2.INTER_AREA)
H,W=sh.shape; RES=0.2*F
LON=B['W']+(np.arange(W)+0.5)/W*(B['E']-B['W']); LAT=B['N']-(np.arange(H)+0.5)/H*(B['N']-B['S']); LO,LA=np.meshgrid(LON,LAT)
DJ=json.load(open(r'C:/Users/stica/repos/ctb-map/data/depth_seed2018.json')); DP=cv2.imread(r'C:/Users/stica/repos/ctb-map/data/depth_seed2018.png',0)
dj=((LO-DJ['W'])/(DJ['E']-DJ['W'])*DJ['w']).astype(int).clip(0,DJ['w']-1); di=((DJ['N']-LA)/(DJ['N']-DJ['S'])*DJ['h']).astype(int).clip(0,DJ['h']-1)
DEP=DP[di,dj].astype(np.float32)*0.1; DEP[DP[di,dj]==255]=1.0; DEP=cv2.GaussianBlur(DEP,(0,0),2)
# seagrass from the Dec 2026 survey
S=json.load(open(r'C:/Users/stica/repos/ctb-map/data/survey2026.geojson')); sg=np.zeros((H,W),np.uint8)
def px(c): return np.array([[(x-B['W'])/(B['E']-B['W'])*W,(B['N']-y)/(B['N']-B['S'])*H] for x,y in c],np.int32)
for f in S['features']:
    g=f['geometry']; 
    if g['type'] not in('Polygon','MultiPolygon') or 'seagrass' not in json.dumps(f['properties']).lower(): continue
    for poly in ([g['coordinates']] if g['type']=='Polygon' else g['coordinates']):
        cv2.fillPoly(sg,[px(poly[0])],1)
        for h in poly[1:]: cv2.fillPoly(sg,[px(h)],0)
water=(la<0.5)&((sb>0.3)|(sh>0.3)|(kp>0.3)|(dp>0.3)|(bo>0.3)|(fr>0.3))
reef=(sh>0.5)|(kp>0.5); C=np.zeros((H,W),np.uint8)       # 0 none
C[water]=7                                               # sand flats
C[water&(fr>0.5)]=7
C[reef&(DEP<3)]=1; C[reef&(DEP>=3)&(DEP<5)]=2; C[reef&(DEP>=5)]=3   # shallow algae 1-3, 3-5, kelp forest
C[water&(dp>0.5)]=np.where(DEP[water&(dp>0.5)]>=8,5,3)               # deep reef: sponge garden beyond 8 m, else kelp
b=water&(bo>0.5); C[b]=np.where(DEP[b]>=8,5,4)                       # boulders: barrens, sponge garden beyond 8 m
C[water&(sg>0)&(C==7)]=6                                             # seagrass on sand
C=cv2.medianBlur(C,5)
np.save('habitat_1m.npy',C); json.dump({'W':B['W'],'E':B['E'],'N':B['N'],'S':B['S'],'w':W,'h':H},open('habitat_1m.json','w'))
NAMES={1:'Shallow algae, 1-3 m',2:'Shallow algae, 3-5 m',3:'Kelp forest',4:'Barrens / coralline flats',5:'Sponge garden',6:'Seagrass',7:'Sand flats'}
feats=[]
for k,nm in NAMES.items():
    m=(C==k).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    cs,hi=cv2.findContours(m,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if hi is None: continue
    hi=hi[0]
    for i,c in enumerate(cs):
        if hi[i][3]!=-1 or cv2.contourArea(c)<6: continue
        ring=lambda cc:[[round(B['W']+(x+0.5)/W*(B['E']-B['W']),7),round(B['N']-(y+0.5)/H*(B['N']-B['S']),7)] for x,y in cv2.approxPolyDP(cc,0.6,True)[:,0,:]]
        r=ring(c)
        if len(r)<3: continue
        rings=[r+[r[0]]]
        j=hi[i][2]
        while j!=-1:
            if cv2.contourArea(cs[j])>=6:
                h=ring(cs[j]); 
                if len(h)>=3: rings.append(h+[h[0]])
            j=hi[j][0]
        feats.append({'type':'Feature','properties':{'h':k,'name':nm,'area':round(float(cv2.contourArea(c))*RES*RES)},'geometry':{'type':'Polygon','coordinates':rings}})
json.dump({'type':'FeatureCollection','note':'Habitats in the classes of the NSW DPIRD Cabbage Tree Bay subtidal habitat pages, from the illustrated map layers and the NSW 2018 LiDAR depths (zero tide). Illustrative, not a survey.','features':feats},open(r'C:/Users/stica/repos/ctb-map/data/habitats.geojson','w'),separators=(',',':'))
for k,nm in NAMES.items(): print(nm,int((C==k).sum()),'m2')
# label points: deepest-inside point of each big patch
from scipy import ndimage as nd
MIN={1:600,2:400,3:800,4:800,5:500,6:800,7:20000}
for k,nm in NAMES.items():
    lab,n=nd.label(C==k)
    for i in range(1,n+1):
        m=lab==i
        if m.sum()<MIN[k]: continue
        d=nd.distance_transform_edt(m); y,x=np.unravel_index(d.argmax(),d.shape)
        feats.append({'type':'Feature','properties':{'h':k,'label':nm.split(',')[0]},'geometry':{'type':'Point','coordinates':[round(B['W']+(x+0.5)/W*(B['E']-B['W']),7),round(B['N']-(y+0.5)/H*(B['N']-B['S']),7)]}})
json.dump({'type':'FeatureCollection','note':'Habitats in the classes of the NSW DPIRD Cabbage Tree Bay subtidal habitat pages, from the illustrated map layers and the NSW 2018 LiDAR depths (zero tide). Illustrative, not a survey.','features':feats},open(r'C:/Users/stica/repos/ctb-map/data/habitats.geojson','w'),separators=(',',':'))
print('labels',sum(1 for f in feats if f['geometry']['type']=='Point'))
