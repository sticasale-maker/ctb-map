import json,math,numpy as np,cv2
from PIL import Image
from scipy import ndimage as nd
Image.MAX_IMAGE_PIXELS=None
rng=np.random.default_rng(7)
G=json.load(open('georef_gps.json'))
def ll(x,y):
    e=G['a']*x+G['b']*y+G['tx']; n=G['b']*x-G['a']*y+G['ty']; return G['lon0']+e/G['kx'], G['lat0']+n/G['ky']
lons,lats=zip(*[ll(x,y) for x in (0,2528) for y in (0,1744)])
W_,E_,S_,N_=min(lons),max(lons),min(lats),max(lats)
RES=0.2; KX,KY=92505.2,110574.0
Wp=int((E_-W_)*KX/RES); Hp=int((N_-S_)*KY/RES); print('canvas',Wp,Hp)
def px(lon,lat): return ((lon-W_)*KX/RES, (N_-lat)*KY/RES)
def raster(features,val=255):
    m=np.zeros((Hp,Wp),np.uint8)
    for f in features:
        g=f['geometry']; polys=[g['coordinates']] if g['type']=='Polygon' else g['coordinates']
        for poly in polys:
            rings=[np.array([px(*p) for p in r],np.int32) for r in poly]
            cv2.fillPoly(m,[rings[0]],val)
            for h in rings[1:]: cv2.fillPoly(m,[h],0)
    return m>0
Z=json.load(open('ctb_zones.geojson'))['features']
lay=lambda name:[f for f in Z if f['properties']['layer']==name]
# ---------- helpers
def noise(scale,oct=4,seed=0):
    r=np.random.default_rng(seed); out=np.zeros((Hp,Wp),np.float32); amp=1; tot=0
    for o in range(oct):
        s=max(2,int(scale/(2**o))); h,w=Hp//s+3,Wp//s+3
        n=cv2.resize(r.random((h,w)).astype(np.float32),(w*s,h*s),interpolation=cv2.INTER_CUBIC)[:Hp,:Wp]
        out+=amp*n; tot+=amp; amp*=0.5
    return out/tot
def shade(h,az=315,alt=45,z=3.0):
    gy,gx=np.gradient(h*z); sl=np.pi/2-np.arctan(np.hypot(gx,gy)); asp=np.arctan2(-gx,gy)
    a=math.radians(az); al=math.radians(alt)
    return np.clip(np.sin(al)*np.sin(sl)+np.cos(al)*np.cos(sl)*np.cos(a-asp),0,1)
def feather(m,r): return cv2.GaussianBlur(m.astype(np.float32),(0,0),r)
def save(name,rgb,alpha):
    a=np.clip(alpha*255,0,255).astype(np.uint8)
    Image.fromarray(np.dstack([np.clip(rgb,0,255).astype(np.uint8),a])).save('L_%s.png'%name,optimize=True); print('saved',name)
# ---------- depth field from the nested shading bands (0 shallow .. 11 deep)
D=np.zeros((Hp,Wp),np.float32)
for f in lay('depthshade'): D+=raster([f]).astype(np.float32)
D=cv2.GaussianBlur(D,(0,0),25)/11.0
np.save('depthfield.npy',D)
# ---------- 1. seabed: sand ripples under water, darkening with depth
n1=noise(120,4,1); warp=noise(300,3,2)
yy,xx=np.mgrid[0:Hp,0:Wp].astype(np.float32)
ang=math.radians(35); u=(xx*math.cos(ang)+yy*math.sin(ang))*RES
rip=0.5+0.5*np.sin(2*math.pi*(u/0.55)+warp*9)            # ripples ~55 cm apart
rip=rip*(0.6+0.4*n1)
sand=np.array([222,208,170],np.float32)[None,None,:]*(0.86+0.18*rip[...,None])-12*noise(8,2,3)[...,None]
deep=np.array([28,92,128],np.float32); mid=np.array([60,150,170],np.float32)
t=np.clip(D,0,1)[...,None]; att=np.exp(-2.6*t)
water=mid*(1-t)+deep*t
caust=(np.clip(noise(18,2,4)-0.55,0,1)*2.2)[...,None]*(1-t)           # light caustics in the shallows
seabed=sand*att*0.75+water*(1-att*0.75)+caust*40
land=raster(lay('_none_')) if False else None
np.save('seabed_rgb.npy',seabed.astype(np.uint8))
# ---------- land mask in this grid (from the map), shoreline merge
import sys; sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb map textures")
LM=np.load('landmask.npy')
def inv(lon,lat):
    e=(lon-G['lon0'])*G['kx']-G['tx']; n=(lat-G['lat0'])*G['ky']-G['ty']; a,b=G['a'],G['b']; d=a*a+b*b; return (a*e+b*n)/d,(b*e-a*n)/d
LON=W_+(np.arange(Wp)+0.5)*RES/KX; LAT=N_-(np.arange(Hp)+0.5)*RES/KY
PXg,PYg=inv(*np.meshgrid(LON,LAT)); I=(PYg*1.5).astype(int); J=(PXg*1.5).astype(int)
ok=(I>=0)&(I<LM.shape[0])&(J>=0)&(J<LM.shape[1]); land=np.zeros((Hp,Wp),bool); land[ok]=LM[I[ok],J[ok]]
dl=nd.distance_transform_edt(~land)*RES                        # metres from shore
np.save('dist_shore.npy',dl.astype(np.float32))
shore_alpha=np.clip((dl-0.5)/7.0,0,1)**0.8*0.95+0.05*(dl>0.5)   # real surf/rocks show through the first ~7 m
save('seabed',seabed,np.where(land,0,shore_alpha))
water_ok=~land
def clip_zone(m): return m&water_ok
# ---------- 2. barren boulders: shaded cobbles with coralline pink
def boulders(mask,density=0.8,rmin=0.4,rmax=1.6,seed=11,alpha=1.0):
    r=np.random.default_rng(seed); ys,xs=np.nonzero(mask)
    if len(xs)==0: return
    y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; h,w=y1-y0,x1-x0
    npts=int(h*w*RES*RES*density); P=np.c_[r.integers(0,w,npts),r.integers(0,h,npts)]
    seeds=np.ones((h,w),np.uint8); seeds[P[:,1],P[:,0]]=0
    dist,labels=cv2.distanceTransformWithLabels(seeds,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    rad=(rmin+(rmax-rmin)*r.random(npts+2)**2)/RES
    R_=rad[labels]; hgt=np.sqrt(np.clip(1-(dist/R_)**2,0,1))
    # crevices where neighbouring cells meet
    edge=cv2.morphologyEx(labels.astype(np.float32),cv2.MORPH_GRADIENT,np.ones((3,3)))>0
    hgt[edge]*=0.3
    sh=shade(cv2.GaussianBlur(hgt.astype(np.float32),(0,0),1.2),z=6)
    pal=np.array([[118,122,112],[132,128,118],[104,112,104],[140,136,124],[120,116,104],[150,120,128]],np.float32)
    ci=r.integers(0,len(pal),npts+2); base=pal[ci][labels]
    pink=(cv2.resize(r.random((h//6+2,w//6+2)).astype(np.float32),(w,h))>0.78)&(hgt>0.4)
    base[pink]=base[pink]*0.5+np.array([196,120,140])*0.5
    rgb=base*(0.45+0.75*sh[...,None]); rgb[hgt<0.05]*=0.45
    out=np.zeros((Hp,Wp,3),np.float32); out[y0:y1,x0:x1]=rgb
    return out
Bm=clip_zone(raster(lay('boulders')))
bo=boulders(Bm); D0=1-np.exp(-2.0*np.clip(D,0,1))[...,None]
bo=bo*(1-0.35*D0)+np.array([40,110,140])*0.35*D0                 # water tint
save('boulders',bo,feather(Bm,1.5)*0.97)
# ---------- 3. rock relief for reefs
relief=noise(40,5,21); rsh=shade(relief,z=60)
def rock(base_col,var=0.25):
    return np.array(base_col,np.float32)[None,None,:]*(0.55+0.7*rsh[...,None])*(1-var/2+var*noise(10,3,22)[...,None])
# split reef: east = kelp-covered reef (incl. Yeet reef), west = deep reef fingers
kx_lon=ll(1450,800)[0]
reef_f=lay('reef'); east=[f for f in reef_f if np.mean([p[0] for p in f['geometry']['coordinates'][0]])>kx_lon]; west=[f for f in reef_f if f not in east]
def kelp(mask,density=2.2,seed=31,lmin=0.6,lmax=1.5,dark=False):
    r=np.random.default_rng(seed); base=rock([86,84,62] if not dark else [70,78,66])
    img=np.ascontiguousarray(base.astype(np.uint8)); ys,xs=np.nonzero(mask[::3,::3]); ys*=3; xs*=3
    n=int(mask.sum()*RES*RES*density); idx=r.integers(0,len(xs),n)
    flow=noise(200,2,33)*math.pi*2
    cols=np.array([[150,116,46],[176,138,58],[128,98,40],[196,160,76],[110,90,44]])
    for k in idx:
        x,y=int(xs[k]),int(ys[k]); a=flow[y,x]+r.normal(0,0.7); L=(lmin+(lmax-lmin)*r.random())/RES
        bend=r.normal(0,0.5); pts=[]
        for t in np.linspace(0,1,6):
            aa=a+bend*t; pts.append((x+math.cos(aa)*L*t, y+math.sin(aa)*L*t))
        c=cols[r.integers(0,len(cols))]*(0.8+0.4*r.random())
        p=np.array(pts,np.int32)
        cv2.polylines(img,[p],False,(int(c[0]*0.55),int(c[1]*0.55),int(c[2]*0.55)),int(r.integers(4,7)),cv2.LINE_AA)
        cv2.polylines(img,[p],False,tuple(int(v) for v in c),int(r.integers(2,4)),cv2.LINE_AA)
    return img.astype(np.float32)
Ke=clip_zone(raster(east)); kimg=kelp(Ke)
kimg=kimg*(1-0.45*D0)+np.array([30,90,110])*0.45*D0
save('kelp',kimg,feather(Ke,1.5)*0.97)
Sh=clip_zone(raster(lay('shore'))); simg=kelp(Sh,density=1.4,seed=41,lmin=0.4,lmax=1.0)
simg=simg*(1-0.25*D0)+np.array([40,110,120])*0.25*D0
save('shore',simg,feather(Sh,1.5)*np.clip(0.55+0.45*np.clip((dl-1)/6,0,1),0,0.95))
# deep reef: rock with sponges and a little kelp
Wr=clip_zone(raster(west)); dimg=rock([92,100,96])
r=np.random.default_rng(51); ys,xs=np.nonzero(Wr[::4,::4]); ys*=4; xs*=4
dimg=np.ascontiguousarray(dimg.astype(np.uint8))
for k in r.integers(0,len(xs),int(Wr.sum()*RES*RES*1.5)):
    c=[(222,130,50),(230,190,60),(150,80,150),(200,80,70),(240,220,180)][r.integers(0,5)]
    cv2.circle(dimg,(int(xs[k]),int(ys[k])),int(r.integers(2,6)),c,-1,cv2.LINE_AA)
dimg=kelp(Wr,density=0.5,seed=52)*0.5+dimg.astype(np.float32)*0.5
dimg=dimg*(1-0.5*D0)+np.array([28,88,118])*0.5*D0
save('deepreef',dimg,feather(Wr,1.5)*0.97)
# ---------- 4. reef fringe: sand with scattered rocks
Fm=clip_zone(raster(lay('fringe'))); fr=boulders(Fm,density=0.35,rmin=0.2,rmax=0.8,seed=61)
rocks=(fr.sum(2)>0); fimg=np.where(rocks[...,None],fr,seabed)
save('fringe',fimg,feather(Fm,2)*np.where(rocks,0.95,0.5))
print('done')
