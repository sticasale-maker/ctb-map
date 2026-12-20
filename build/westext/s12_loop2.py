# Owner review of w9 (20 Dec 2026): keep the hand-drawn rock shelf exactly; the satellite only adds reef seaward of it,
# in the house style of the reef beside it (the old 'shore' layer: grey boulders with kelp tones), its alpha taken from
# the satellite's darkness, feathered 4 m each side of the loop. Sand, base and the Underwater tint stay the old tiles.
import sys,os,json,math as m,shutil,numpy as np,cv2
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
REPO='C:/Users/stica/repos/ctb-map/'; TL=REPO+'tiles/'; BK=REPO+'build/westext/backup_old_tiles/'
KX,KY=92505.2,110574.0
# 1. put every old tile back as it was
for r_,_,fs in os.walk(BK):
    for f_ in fs:
        if f_.endswith('.webp'): shutil.copy2(os.path.join(r_,f_),TL+os.path.relpath(os.path.join(r_,f_),BK).replace('\\','/'))
if os.path.exists(BK+'NEW_FILES.txt'):
    for p_ in open(BK+'NEW_FILES.txt').read().split():
        if os.path.exists(TL+p_): os.remove(TL+p_)
    os.remove(BK+'NEW_FILES.txt')
# 2. loop, signed distance, satellite reef alpha on the loop box grid
W,E,N,S,w,h=[float(v) for v in open('lbox.txt').read().split()]; w,h=int(w),int(h); mx_=(E-W)/w; my_=(N-S)/h
loop=json.load(open('loop_ll.json')); P=np.array([[(a-W)/mx_,(N-b)/my_] for a,b in loop],np.float32)
ins=np.zeros((h,w),np.uint8); cv2.fillPoly(ins,[np.round(P*4).astype(np.int32)],1,shift=2)
pxm=mx_*KX; sd=np.where(ins>0,nd.distance_transform_edt(ins),-nd.distance_transform_edt(1-ins))*pxm
F=np.clip((sd+4.0)/8.0,0,1).astype(np.float32)                       # 0 at 4 m outside, 1 at 4 m inside
G=cv2.bilateralFilter(cv2.imread('g49_lbox.png').astype(np.float32),7,30,3)
lum=0.3*G[...,2]+0.59*G[...,1]+0.11*G[...,0]; wat=(G[...,0]>G[...,2]*1.0)
lw=np.where(wat,lum,0); bg=cv2.GaussianBlur(lw,(0,0),45)/np.maximum(cv2.GaussianBlur(wat.astype(np.float32),(0,0),45),1e-3)
RA=np.clip((bg-lum-3)/9,0,1); RA=cv2.GaussianBlur(RA,(0,0),2.0).astype(np.float32)   # reef where darker than the water around it
A_=(RA*F).astype(np.float32)
# 3. house-style swatch: the old shore layer, colour-matched to the shore reef just east of the loop
def rd(p):
    f=TL+p; return np.asarray(Image.open(f).convert('RGBA')).astype(np.float32) if os.path.exists(f) else None
sw=rd('shore/20/964964/629002.webp'); sw=np.vstack([np.hstack([sw,sw[:,::-1]]),np.hstack([sw[::-1],sw[::-1,::-1]])])
z=20;n=2**z; tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n
loc=[]
for lon in np.arange(151.2919,151.2927,0.0001):
    for lat in np.arange(-33.7989,-33.7983,0.0001):
        t=rd('shore/20/%d/%d.webp'%(int(tx(lon)),int(ty(lat))))
        if t is not None: loc.append(t[t[...,3]>200][:,:3])
loc=np.vstack(loc); ref=sw[sw[...,3]>200][:,:3]
mu_l,sd_l=loc.mean(0),loc.std(0); mu_r,sd_r=ref.mean(0),ref.std(0); print('local',mu_l.round(),sd_l.round(),'swatch',mu_r.round(),sd_r.round())
sw[...,:3]=((sw[...,:3]-mu_r)/np.maximum(sd_r,1)*sd_l+mu_l).clip(0,255)
cov=(sw[...,3]>128).mean(); print('swatch cover',round(cov,2))
PY={s_:(sw if s_==1 else cv2.resize(sw,(512//s_,512//s_),interpolation=cv2.INTER_AREA)) for s_ in (1,2,4,8,16)}
lo=[p[0] for p in loop]; la=[p[1] for p in loop]
LW,LE,LN,LS=min(lo)-4/KX,max(lo)+4/KX,max(la)+4/KY,min(la)-4/KY
def samp(img,LON,LAT): return cv2.remap(img,((LON-W)/mx_-0.5).astype(np.float32),((N-LAT)/my_-0.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
CLEAR=['kelp','boulders','fringe','deepreef','seagrass']
cnt=0; newf=[]
for z in range(16,21):
    n=2**z; s=2**(20-z)
    tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n
    for X in range(int(tx(LW)),int(tx(LE))+1):
        for Y in range(int(ty(LN)),int(ty(LS))+1):
            if X*256/n*360-180 < 151.29096-1e-6 and (X+1)*256/n*360-180 <= 151.29096: continue   # wholly in the west strip: old layers do not reach it
            gx=X*256+np.arange(256)+0.5; gy=Y*256+np.arange(256)+0.5
            LON,LAT=np.meshgrid(gx/(n*256)*360-180,np.degrees(np.arctan(np.sinh(np.pi*(1-2*gy/(n*256))))))
            f=samp(F,LON,LAT); a=samp(A_,LON,LAT)
            if f.max()<=0.002: continue
            sb=rd('seabed/%d/%d/%d.webp'%(z,X,Y))
            water=(sb[...,3]/255 if sb is not None else np.zeros((256,256),np.float32))
            land=(water<0.5).astype(np.uint8)                                  # the hand-drawn shelf and all land
            prot=cv2.dilate(land,np.ones((2*max(1,int(round(1.0/(0.15*s))))+1,)*2,np.uint8))>0   # ~1 m
            keep=(1-prot.astype(np.float32))*np.clip(water,0,1)
            fa=f*keep; aa=a*keep
            q=PY[s].shape[0]; tex=PY[s][np.ix_((Y*256+np.arange(256))%q,(X*256+np.arange(256))%q)]
            for L in ['shore']+CLEAR:
                p='%s/%d/%d/%d.webp'%(L,z,X,Y); old=rd(p)
                if L=='shore':
                    tgt=np.dstack([tex[...,:3],tex[...,3]*aa/np.maximum(fa,1e-3)*(fa>0)])
                    wgt=fa
                    if aa.max()<0.02 and old is None: continue
                else:
                    if old is None: continue
                    tgt=np.zeros_like(old); wgt=fa
                if wgt.max()<=0.002: continue
                if old is None: old=np.zeros((256,256,4),np.float32); newf.append(p)
                elif not os.path.exists(BK+p): os.makedirs(os.path.dirname(BK+p),exist_ok=True); shutil.copy2(TL+p,BK+p)
                oa=old[...,3:]/255; ta=tgt[...,3:]/255; fw=wgt[...,None]
                Aa=oa*(1-fw)+ta*fw; RGB=(old[...,:3]*oa*(1-fw)+tgt[...,:3]*ta*fw)/np.maximum(Aa,1e-4)
                os.makedirs(os.path.dirname(TL+p),exist_ok=True)
                Image.fromarray(np.dstack([RGB,Aa*255]).clip(0,255).astype(np.uint8)).save(TL+p,quality=80,method=4); cnt+=1
if newf: open(BK+'NEW_FILES.txt','w').write('\n'.join(newf)+'\n')
print('tiles written',cnt,'new',len(newf))
