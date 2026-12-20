import json,math as m,numpy as np,cv2,sys,os
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
Image.MAX_IMAGE_PIXELS=None
B=json.load(open('strip_bounds.json')); RES=B['res']; KX,KY=92505.2,110574.0
Wp=round((B['E']-B['W'])*KX/RES); Hp=round((B['N']-B['S'])*KY/RES)
LON=B['W']+(np.arange(Wp)+0.5)*RES/KX; LAT=B['N']-(np.arange(Hp)+0.5)*RES/KY
def px(lon,lat): return ((lon-B['W'])*KX/RES,(B['N']-lat)*KY/RES)
# ---- raw aerial into the grid
z=19; n=2**z
X0=int((B['W']+180)/360*n); Y0=int((1-m.asinh(m.tan(m.radians(B['N'])))/m.pi)/2*n)
X1=int((B['E']+180)/360*n); Y1=int((1-m.asinh(m.tan(m.radians(B['S'])))/m.pi)/2*n)
mos=np.zeros(((Y1-Y0+1)*256,(X1-X0+1)*256,3),np.uint8)
for X in range(X0,X1+1):
    for Y in range(Y0,Y1+1):
        f='tiles/%d_%d_%d.jpg'%(z,X,Y)
        if os.path.exists(f): mos[(Y-Y0)*256:(Y-Y0+1)*256,(X-X0)*256:(X-X0+1)*256]=np.asarray(Image.open(f).convert('RGB'))
mx=(((LON+180)/360*n-X0)*256).astype(np.float32); my=(((1-np.arcsinh(np.tan(np.radians(LAT)))/np.pi)/2*n-Y0)*256).astype(np.float32)
MX,MY=np.meshgrid(mx,my); A=cv2.remap(mos,MX,MY,cv2.INTER_LINEAR).astype(np.float32); del mos,MX,MY
# ---- land mask (same as the seabed's) and distance to water
# west strip: no hand-drawn class map here, so land = the landward side of the OSM coastline
O0=json.load(open('osmland/land.json',encoding='utf-8'))['elements']
bar=np.zeros((Hp,Wp),np.uint8)
for e in O0:
    if e.get('tags',{}).get('natural')=='coastline':
        pts=np.round(np.array([px(p['lon'],p['lat']) for p in e['geometry']])).astype(np.int32); cv2.polylines(bar,[pts],False,1,3)
lab,_=nd.label(bar==0); sea=lab==lab[2,Wp-3]          # the north-east corner is open sea
LAND=~sea; np.save('strip_landmask.npy',LAND); print('land frac',LAND.mean())
dw=(nd.distance_transform_edt(LAND)*RES).astype(np.float32)          # metres inland from the water
# ---- OSM shapes
O=json.load(open('osmland/land.json',encoding='utf-8'))['elements']
def ways(e):
    if e['type']=='way': return [e['geometry']]
    return [mm['geometry'] for mm in e.get('members',[]) if mm.get('role')=='outer' and 'geometry' in mm]
def poly(sel):
    mk=np.zeros((Hp,Wp),np.uint8)
    for e in O:
        if sel(e.get('tags',{})):
            for g in ways(e):
                pts=np.array([px(p['lon'],p['lat']) for p in g],np.float32)
                if len(pts)>2: cv2.fillPoly(mk,[np.round(pts).astype(np.int32)],1)
    return mk>0
def lines(sel,width_m):
    mk=np.zeros((Hp,Wp),np.uint8)
    for e in O:
        t=e.get('tags',{})
        if sel(t):
            w=width_m(t) if callable(width_m) else width_m
            for g in ways(e):
                pts=np.round(np.array([px(p['lon'],p['lat']) for p in g])).astype(np.int32)
                cv2.polylines(mk,[pts],False,1,max(1,int(w/RES)),cv2.LINE_AA)
    return mk>0
O_bld=poly(lambda t:'building' in t)
O_pool=poly(lambda t:t.get('leisure')=='swimming_pool')
O_wood=poly(lambda t:t.get('natural') in ('wood','scrub','heath'))
O_rock=poly(lambda t:t.get('natural') in ('bare_rock',))
O_sand=poly(lambda t:t.get('natural')=='beach' or t.get('surface')=='sand' and 'highway' not in t)
O_grass=poly(lambda t:t.get('landuse')=='grass' or t.get('leisure') in ('park','pitch','garden'))
O_park=poly(lambda t:t.get('amenity')=='parking')
RW={'residential':7.5,'service':4.5,'tertiary':9,'secondary':10,'unclassified':6}
O_road=lines(lambda t:t.get('highway') in RW,lambda t:RW[t['highway']])
O_foot=lines(lambda t:t.get('highway') in ('footway','path','pedestrian','cycleway'),1.8)
O_step=lines(lambda t:t.get('highway')=='steps',1.8)
# ---- aerial colour classes where OSM is silent
R,Gc,Bc=A[...,0],A[...,1],A[...,2]; L=A.mean(2)
sm=lambda x,s=1.0:cv2.GaussianBlur(x.astype(np.float32),(0,0),s/RES)
exg=sm(2*Gc-R-Bc,0.6); Ls=sm(L,0.6); sat=sm(A.max(2)-A.min(2),0.6)
ssum=sm(R+Gc+Bc,0.6)+1; gch=sm(Gc,0.6)/ssum; rch=sm(R,0.6)/ssum
veg=((gch>0.355)&(Ls<175))|((Ls<60)&(sm((gch>0.35).astype(np.float32),2)>0.4))
wet=(sm(Bc-R,0.6)>18)&(gch<0.37)                       # water or surf inside the drawn land edge
sandc=(Ls>165)&(sm(R-Bc,0.6)>25)&(exg<15)
rockc=(~veg)&(~sandc)&(~wet)&(sm(R-Bc,0.6)>8)&(Ls>60)&(Ls<185)&(dw<45)
built=(~veg)&(~sandc)&(~rockc)&(~wet)
near=nd.distance_transform_edt(~O_road)*RES<35         # houses sit near streets or mapped buildings
built&=near
# priority: OSM first
K=np.zeros((Hp,Wp),np.uint8)       # 1 bush 2 grass 3 sand 4 rock 5 roof 6 pavement 7 road 8 path 9 pool 10 garden
K[LAND]=10
K[LAND&(dw<15)]=4
K[LAND&veg]=1
K[LAND&rockc]=4
K[LAND&sandc]=3
nearpav=nd.distance_transform_edt(~(O_road|O_bld))*RES<5      # hard surface only right beside a street or a mapped building
K[LAND&built&(dw>8)&nearpav&~O_sand]=6
K[LAND&wet&(dw<12)]=11
K[O_wood&LAND]=1; K[O_grass&LAND]=2; K[O_rock&LAND]=4; K[O_sand&LAND]=3; K[O_park&LAND]=6
K[O_road&LAND]=7; K[O_foot&LAND]=8; K[O_step&LAND]=8; K[O_pool&LAND]=9
# roofs: OSM outlines plus built patches from the aerial that look like roofs (compact, > 25 m2)
rf=nd.binary_opening(LAND&built&(dw>8)&~O_road&~O_foot&~O_wood&~O_grass,iterations=3)
rf&=~O_sand&~sandc
lab,k=nd.label(rf); keep=[]
for i,sl in enumerate(nd.find_objects(lab),1):
    mk=(lab[sl]==i); ar=mk.sum()*RES*RES
    if ar<25 or ar>900: continue
    cs,_=cv2.findContours(mk.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    (w_,h_)=cv2.minAreaRect(max(cs,key=cv2.contourArea))[1]
    if mk.sum()/max(w_*h_,1)>0.72: keep.append(i)      # roofs are boxy; shade and shadows are not
rf=np.isin(lab,keep)
ROOF=(O_bld|rf)&LAND; K[ROOF&(K!=7)]=5
# tidy the class map: majority in 1 m
out=np.zeros_like(K); best=np.zeros(K.shape,np.float32)
for c in range(1,12):
    s_=cv2.blur((K==c).astype(np.float32),(5,5)); mm=s_>best; out[mm]=c; best[mm]=s_[mm]
out[O_road&LAND]=7; out[(O_foot|O_step)&LAND]=8; out[O_pool&LAND]=9; out[O_bld&LAND]=5; out[O_sand&LAND&~O_road&~O_foot]=3; out[~LAND]=0
K=out
# rock only where it joins the shore ledge or mapped rock: stray tan patches inland are gardens
rk=K==4; lab,_=nd.label(rk)
seed=np.unique(lab[rk&((dw<15)|O_rock)]); seed=seed[seed>0]
conn=np.isin(lab,seed)
# within a joined patch, keep rock only within 20 m (walking over rock) of the ledge
reach=(rk&((dw<15)|O_rock)).astype(np.uint8); k3=np.ones((3,3),np.uint8)
for _ in range(int(20/RES)): reach=cv2.dilate(reach,k3)&rk.astype(np.uint8)
stray=rk&~(conn&(reach>0)|O_rock); K[stray]=10
print('stray rock px to garden',int(stray.sum()))
np.save('land_classes_v2.npy',K); np.save('land_aerial.npy',A.astype(np.uint8))
pal=np.array([[0,0,0],[40,90,40],[150,200,110],[235,220,170],[190,150,100],[200,90,70],[180,180,180],[90,90,95],[240,235,220],[80,200,220],[170,190,140],[0,60,120]],np.uint8)
Image.fromarray(pal[K]).resize((Wp//3,Hp//3),Image.NEAREST).save('land_cls.png')
print('classes', {c:int((K==c).sum()*RES*RES) for c in range(1,12)})
