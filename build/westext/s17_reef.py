# Owner, 20 Dec 2026: the satellite reef continues past the top of the loop. One dense reef (house texture, reeftex.py)
# for the loop and a zone north/north-east of it: dark mass on the aligned satellite (lb < 56), holes < 4 m2 filled,
# reached from the loop within 45 m through the mass itself, edge faded over 4 m (w13) and broken into whole stones, never
# within 6 m of a map marker, never over seagrass, land or the walk. Drawn UNDER the existing shore layer so no
# existing reef is cut. Run after s15_loop3.py.
import sys,os,re,json,math as m,numpy as np,cv2
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
import tilebk
from reeftex import tex,_noise
from s15_cls import classes
TL=tilebk.TL; REPO='C:/Users/stica/repos/ctb-map/'; KX,KY=92505.2,110574.0
W,E,N,S,w,h=[float(v) for v in open('boxx.txt').read().split()]; w,h=int(w),int(h); R=0.1
Wb,Eb,Nb,Sb,wb,hb=[float(v) for v in open('box52.txt').read().split()]; wb,hb=int(wb),int(hb)
s=cv2.imread('satx.png').astype(np.float32); val=np.load('satx_valid.npy')>0
sm=cv2.GaussianBlur(s,(0,0),10); lb=0.3*sm[...,2]+0.59*sm[...,1]+0.11*sm[...,0]
lay=np.load('boxx_layers.npz')
# loop interior + loop reef classes, moved from the box52 grid onto this grid
LON,LAT=np.meshgrid(W+(np.arange(w)+0.5)*(E-W)/w,N-(np.arange(h)+0.5)*(N-S)/h)
mx=((LON-Wb)/(Eb-Wb)*wb-0.5).astype(np.float32); my=((Nb-LAT)/(Nb-Sb)*hb-0.5).astype(np.float32)
cls,ins,sea=classes()
insx=cv2.remap(ins.astype(np.float32),mx,my,cv2.INTER_LINEAR,borderValue=0)>0.5
reefL=cv2.remap((cls==1).astype(np.float32),mx,my,cv2.INTER_LINEAR,borderValue=0)>0.5
seaL=cv2.remap(sea.astype(np.float32),mx,my,cv2.INTER_LINEAR,borderValue=1)>0.5     # outside box52: open sea side
water=(lay['sb']>0.5)&seaL&val
dlo=nd.distance_transform_edt(~insx)*R
thr=56+26*np.exp(-dlo/15)          # the loop's own threshold (82) at its line, easing to a conservative 56 offshore: no step at the line
core=(lb<thr)&water
core=cv2.morphologyEx(core.astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))>0
core[insx]=reefL[insx]                                              # inside the loop: the loop's own reef
lab,nl=nd.label(~core); sz=nd.sum(~core,lab,range(1,nl+1)); small=np.isin(lab,1+np.where(sz<400)[0]); core|=small&water   # holes < 4 m2
# geodesic reach from the loop through the mass (0.5 m steps on a 5x coarser grid)
cs=cv2.resize(core.astype(np.uint8),(w//5,h//5),interpolation=cv2.INTER_NEAREST)>0
seed=cv2.resize((insx&core).astype(np.uint8),(w//5,h//5),interpolation=cv2.INTER_NEAREST)>0
gd=np.full(cs.shape,np.inf,np.float32); cur=seed.copy(); gd[cur]=0; st=nd.generate_binary_structure(2,2)
for i in range(1,120):
    nx=nd.binary_dilation(cur,st)&cs&~np.isfinite(gd); 
    if not nx.any(): break
    gd[nx]=i*0.5; cur=cur|nx
gd=cv2.resize(gd,(w,h),interpolation=cv2.INTER_NEAREST)
reach=np.clip((45-gd)/10,0,1); reach[~np.isfinite(gd)]=0
reach=cv2.GaussianBlur(reach.astype(np.float32),(0,0),20)              # the reach limit is soft (2 m) and follows the mass
# 4 m fade along the mass's own edge (2 m each side), only outside the loop; inside the loop the 1.5 m edge stands
dc=np.where(core,nd.distance_transform_edt(core),-nd.distance_transform_edt(~core))*R
edge_out=np.clip(0.5+dc/4,0,1); edge_in=np.clip(0.5+dc/1.5,0,1)   # w13: outer fade 4 m, was 9 (read as a blurry halo)
A=np.where(insx,np.maximum(edge_in,edge_out*reach),edge_out*reach).astype(np.float32)
A=cv2.GaussianBlur(A,(0,0),3)
# protections: markers (6 m + 2 m soft), seagrass, land/walk, image edge (4 m inside the valid frame)
pts=[]
g=json.load(open(REPO+'data/points.geojson'))
for f in g['features']:
    if f['geometry'] and f['geometry']['type']=='Point': pts.append(f['geometry']['coordinates'][:2])
for la_,lo_ in re.findall(r"ll:\s*\[\s*(-?\d+\.\d+)\s*,\s*(\d+\.\d+)\s*\]",open(REPO+'index.html',encoding='utf-8').read()): pts.append([float(lo_),float(la_)])
mk=np.zeros((h,w),np.uint8); nin=0
for lo_,la_ in pts:
    x=(lo_-W)/(E-W)*w; y=(N-la_)/(N-S)*h
    if -100<x<w+100 and -100<y<h+100: cv2.circle(mk,(int(x),int(y)),1,1,-1); nin+=1
dm=nd.distance_transform_edt(1-mk)*R; prot_m=np.clip((dm-6)/2,0,1)
print('markers in zone box',nin)
sg=cv2.GaussianBlur((lay['seagrass']>0.05).astype(np.float32),(0,0),10); prot_s=1-np.clip(sg*3,0,1)
prot_w=np.clip(nd.distance_transform_edt(water|insx&seaL)*R/0.3,0,1)*(water|insx&seaL)
prot_v=np.clip(nd.distance_transform_edt(val)*R/4-0.5,0,1)
A=A*prot_m*prot_s*prot_w*prot_v
A[insx&~seaL]=0
np.save('reefA_x.npy',A)
v=s.astype(np.uint8).copy(); o=v.copy(); o[...,2]=np.maximum(o[...,2],(A*255).astype(np.uint8))
cv2.imwrite('reefA_x.jpg',cv2.resize(cv2.addWeighted(v,.4,o,.6,0),None,fx=0.22,fy=0.22))
# tiles: shore = existing shore OVER the new reef
cnt=0
ys,xs=np.where(A>0.004); LO=W+xs.min()/w*(E-W); HI=W+xs.max()/w*(E-W); NA=N-ys.min()/h*(N-S); SA=N-ys.max()/h*(N-S)
for z in range(16,21):
    n=2**z; sc=2**(20-z)
    tx=lambda lon:(lon+180)/360*n*256; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n*256
    for X in range(int(tx(LO))//256,int(tx(HI))//256+1):
        for Y in range(int(ty(NA))//256,int(ty(SA))//256+1):
            gx=X*256+np.arange(256)+0.5; gy=Y*256+np.arange(256)+0.5
            lon=gx/(n*256)*360-180; lat=np.degrees(np.arctan(np.sinh(np.pi*(1-2*gy/(n*256)))))
            MX,MY=np.meshgrid(((lon-W)/(E-W)*w-0.5).astype(np.float32),((N-lat)/(N-S)*h-0.5).astype(np.float32))
            a=cv2.remap(A,MX,MY,cv2.INTER_LINEAR,borderValue=0)
            if a.max()<=0.004: continue
            t=tex(X*256,Y*256,256,256,sc)
            # w13: no semi-transparent smear at the edge: the fade picks WHICH stones stand (threshold on a 3 m clump noise
            # on the global z20 lattice), each one drawn at full strength, like the old reef's own ragged edge
            GX,GY=np.meshgrid((X*256+np.arange(256)+0.5)*sc,(Y*256+np.arange(256)+0.5)*sc)
            nz=0.7*_noise(GX,GY,77,24.0)+0.3*_noise(GX,GY,78,8.0)
            a=np.clip((a-(0.1+0.8*nz))/0.08+0.5,0,1)
            # w13: the old reef next door reads lighter and more open (composite reef L +8..13, cover 0.6 vs 0.78):
            # match its tone per zoom and open sand gaps between the clumps (5 m + 2 m clump noise, ~15 % of the mass)
            dL={16:9,17:8,18:7,19:6,20:6}[z]; mc=np.array([97,92,77],np.float32)
            t=t.copy(); t[...,:3]=np.clip(mc+(t[...,:3]-mc)*1.15+dL,0,255)
            ng=0.65*_noise(GX,GY,79,40.0)+0.35*_noise(GX,GY,80,16.0)
            a=a*np.clip((0.66-ng)/0.04+0.5,0,1)
            na=t[...,3]/255*a
            p='shore/%d/%d/%d.webp'%(z,X,Y)
            old=np.asarray(Image.open(TL+p).convert('RGBA')).astype(np.float32) if os.path.exists(TL+p) else np.zeros((256,256,4),np.float32)
            oa=old[...,3]/255; al=oa+na*(1-oa)
            rgb=(old[...,:3]*oa[...,None]+t[...,:3]*(na*(1-oa))[...,None])/np.maximum(al,1e-4)[...,None]
            tilebk.touch(p); os.makedirs(os.path.dirname(TL+p),exist_ok=True)
            Image.fromarray(np.dstack([rgb,al*255]).clip(0,255).astype(np.uint8),'RGBA').save(TL+p,quality=80,method=4); cnt+=1
print('reef tiles written',cnt)
