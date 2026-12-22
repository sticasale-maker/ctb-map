# seabed (sand tinted by depth, as westext/s3b_sea.py) and the Underwater tint (as build/uwtint.py) on a box grid.
# east: land = landward of the OSM coastline (e4_land.py); south: land = everything but the harbour water in the SW corner,
# read from the aerial (OSM maps Port Jackson as water polygons, not coastline). No reef from the aerial here: see e6.
# The tint is pulled onto the old map's tint along the shared edge (tex.E for east, tex.S for south), fading over 30 m.
# usage: python e5_sea.py east|south -> <box>_seabed.png, <box>_tint.png, <box>_landA.npy
import json,math as m,numpy as np,cv2,sys,os
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb east ext")
Image.MAX_IMAGE_PIXELS=None
NAME=sys.argv[1]; REPO='C:/Users/stica/repos/ctb-map/'; TL=REPO+'tiles/'
B=json.load(open(NAME+'_bounds.json')); RES=B['res']; KX,KY=92505.2,110574.0
T=json.load(open('tex_bounds.json'))
Wp=round((B['E']-B['W'])*KX/RES); Hp=round((B['N']-B['S'])*KY/RES)
LON=B['W']+(np.arange(Wp)+0.5)*RES/KX; LAT=B['N']-(np.arange(Hp)+0.5)*RES/KY
if NAME in ('east','fix'):
    LAND=np.load(NAME+'_land.npy')     # round 4: 'fix' = the old box's east headland, coast from the aerial (r4_water.py)
else:
    A=np.load('south_aerial.npy').astype(np.float32); s=cv2.GaussianBlur(A,(0,0),2.5)
    wat=((s[...,2]-s[...,0])>12)&(s[...,2]>0.8*s[...,1])&(s[...,1]>55); del A,s
    wat=cv2.morphologyEx(wat.astype(np.uint8),cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
    lab,_=nd.label(wat); sid=lab[Hp-20,20]; wat=nd.binary_fill_holes(lab==sid) if sid else np.zeros((Hp,Wp),bool)
    wat=cv2.morphologyEx(wat.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))>0
    LAND=~wat&np.load('south_land.npy')       # round 3: plus the OSM-coastline sea in the NE corner, continuous with the east box
    print('south water m2 %.0f'%((~LAND).sum()*RES*RES))
landA=cv2.GaussianBlur(LAND.astype(np.float32),(0,0),1.0/RES); np.save(NAME+'_landA.npy',landA.astype(np.float16))
# depths (m below zero tide) from the union grid, smoothed as uwtint.py does
DJ=json.load(open(REPO+'data/depth_seed2018.json')); DP=cv2.imread(REPO+'data/depth_seed2018.png',0)
bad=DP==255; idx=nd.distance_transform_edt(bad,return_distances=False,return_indices=True); Df=DP[idx[0],idx[1]].astype(np.float32)*0.1
Dsm=cv2.GaussianBlur(Df,(0,0),4)
def depth_on(lon,lat):
    mx=((lon-DJ['W'])/(DJ['E']-DJ['W'])*DJ['w']-0.5).astype(np.float32); my=((DJ['N']-lat)/(DJ['N']-DJ['S'])*DJ['h']-0.5).astype(np.float32)
    MX,MY=np.meshgrid(mx,my); D=cv2.remap(Dsm,MX,MY,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    return cv2.GaussianBlur(D,(0,0),15)
Dm=depth_on(LON,LAT)
# seabed sand tint: depthfield (0..1, old seabed) = a*m+b, fitted on the old map's last 60 m at its east edge
DF=np.load(r'C:/Users/stica/AppData/Local/Temp/claude/s/232770291421/scratchpad/westext/depthfield.npy',mmap_mode='r')
nc=300; oLON=T['E']-(np.arange(nc)[::-1]+0.5)*RES/KX; oLAT=T['N']-(np.arange(DF.shape[0])+0.5)*RES/KY
oD=np.array(DF[:,-nc:],np.float32); oM=depth_on(oLON,oLAT); ok=(oM>0.3)&(oD>0)
a,b=np.polyfit(oM[ok],oD[ok],1); print('depthfield = %.4f * m + %.4f  (n %d, %.1f-%.1f m)'%(a,b,ok.sum(),oM[ok].min(),oM[ok].max()))
del oD,oM
D=np.clip(a*Dm+b,0,1)
def noise(scale_m,oct=4,seed=0):
    r=np.random.default_rng(seed); out=np.zeros((Hp,Wp),np.float32); amp=1; tot=0; s=scale_m/RES
    for o in range(oct):
        ss=max(2,int(s/(2**o))); h,w=Hp//ss+3,Wp//ss+3
        out+=amp*cv2.resize(r.random((h,w)).astype(np.float32),(w*ss,h*ss),interpolation=cv2.INTER_CUBIC)[:Hp,:Wp]; tot+=amp; amp*=0.5
    return out/tot
dl=nd.distance_transform_edt(~LAND).astype(np.float32)*RES
shorefade=np.clip((dl-1.0)/6.0,0,1)**1.3; del dl
n8=noise(8,2,2); n25=noise(25,3,3)
seab=np.zeros((Hp,Wp,4),np.uint8); ang=m.radians(30)
for y0 in range(0,Hp,1024):                                   # stripes: keeps memory down
    y1=min(Hp,y0+1024); yy,xx=np.mgrid[y0:y1,0:Wp].astype(np.float32)
    u=(xx*m.cos(ang)+yy*m.sin(ang))*RES+n8[y0:y1]*3; rip=np.sin(2*m.pi*u/0.6)
    sand=np.array([226,212,172],np.float32)*(1+0.035*rip+0.06*(n25[y0:y1]-0.5))[...,None]
    k=(0.10+0.55*D[y0:y1]+0.05)[...,None]; sb=sand*(1-k)+np.array([24,96,128],np.float32)*k
    seab[y0:y1,:,:3]=np.clip(sb,0,255); seab[y0:y1,:,3]=np.clip(shorefade[y0:y1]*255,0,255)
Image.fromarray(seab).save(NAME+'_seabed.png'); del seab,n8,n25
R=[(0,(150,235,225),0.10),(2,(80,200,205),0.22),(4,(40,160,190),0.36),(6,(22,120,170),0.50),(8,(20,100,155),0.56),(11,(16,78,132),0.64),(16,(12,58,108),0.70)]
d=[r[0] for r in R]
tint=np.zeros((Hp,Wp,4),np.float32)
for c in range(3): tint[...,c]=np.interp(Dm,d,[r[1][c] for r in R])
tint[...,3]=255*np.interp(Dm,d,[r[2] for r in R])*np.clip((0.85-landA)/0.5,0,1)
# ---- pull onto the old tint along the shared edge (old z20 uwtint pixels 3 px inside the old box)
z=20; n=2**z
def old_px(lon,lat):
    gx=(lon+180)/360*n*256; gy=(1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2*n*256
    out=np.full((len(gx),4),np.nan,np.float32); cache={}
    for i,(x,y) in enumerate(zip(gx,gy)):
        X,Y=int(x//256),int(y//256)
        if (X,Y) not in cache:
            p=TL+'uwtint/%d/%d/%d.webp'%(z,X,Y); cache[(X,Y)]=np.asarray(Image.open(p).convert('RGBA'),np.float32) if os.path.exists(p) else None
        t=cache[(X,Y)]
        if t is not None: out[i]=t[int(y-Y*256),int(x-X*256)]
    return out
mpp=0.124
if NAME=='east':
    rows=np.where(LAT>T['S'])[0]; ce=int(np.ceil((T['E']-B['W'])*KX/RES-0.5))       # first column centred east of tex.E
    ref=old_px(np.full(len(rows),T['E']-3*mpp/KX*1.0),LAT[rows]); new=tint[rows,ce:ce+3].mean(1)
    okp=(ref[:,3]>25)&(new[:,3]>25)&np.isfinite(ref[:,0]); dlt=np.where(okp[:,None],ref-new,0)
    from scipy.ndimage import gaussian_filter1d as gf
    s=3.0/RES; den=gf(okp.astype(np.float32),s); dd=gf(dlt,s,axis=0); delta=np.where(den[:,None]>0.05,dd/np.maximum(den,1e-6)[:,None],0)
    print('east edge: tint delta at the old edge, median |d| rgb %s alpha %.1f (rows with sea %d)'%(np.round(np.median(np.abs(dlt[okp,:3]),0),1),np.median(np.abs(dlt[okp,3])),okp.sum()))
    wgt=np.clip(1-(LON-T['E'])*KX/30.0,0,1)*(LON>=T['E']-0.5*RES/KX)
    sea=(tint[rows,:,3]>10).astype(np.float32)
    tint[rows]+=delta[:,None,:]*(wgt[None,:,None]*sea[...,None])
elif NAME=='south':
    cols=np.where(LON<T['E'])[0]; ce=int(np.ceil((B['N']-T['S'])*KY/RES-0.5))
    ref=old_px(LON[cols],np.full(len(cols),T['S']+3*mpp/KY)); new=tint[ce:ce+3,cols].mean(0)
    okp=(ref[:,3]>25)&(new[:,3]>25)&np.isfinite(ref[:,0]); print('south edge: sea pairs along tex.S',okp.sum(),'(no correction if 0)')
tint=np.clip(tint,0,255).astype(np.uint8)
Image.fromarray(tint,'RGBA').save(NAME+'_tint.png'); print(NAME,'sea done, depth %.1f-%.1f m'%(Dm.min(),Dm.max()))
