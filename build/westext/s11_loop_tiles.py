# Owner 20 Dec 2026: inside the red loop (ramp foot to the shelf west of the point) the bottom is rendered from the
# satellite picture only (49.jpg, tracing only), in the map's own styles; the loop edge is feathered 1.5 m each side.
# Old tiles that get rewritten are backed up first to build/westext/backup_old_tiles/.
import sys,os,json,math as m,shutil,numpy as np,cv2
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
REPO='C:/Users/stica/repos/ctb-map/'; TL=REPO+'tiles/'; BK=REPO+'build/westext/backup_old_tiles/'
KX,KY=92505.2,110574.0
if os.path.isdir(BK):
    for r_,_,fs in os.walk(BK):
        for f_ in fs:
            if f_.endswith('.webp'): p_=os.path.relpath(os.path.join(r_,f_),BK); shutil.copy2(os.path.join(r_,f_),TL+p_)
    if os.path.exists(BK+'NEW_FILES.txt'):
        for p_ in open(BK+'NEW_FILES.txt').read().split():
            if os.path.exists(TL+p_): os.remove(TL+p_)
        os.remove(BK+'NEW_FILES.txt')
W,E,N,S,w,h=[float(v) for v in open('lbox.txt').read().split()]; w,h=int(w),int(h)
mx_=(E-W)/w; my_=(N-S)/h
C=np.load('loop_cls.npy')
loop=json.load(open('loop_ll.json'))
P=np.array([[(a-W)/mx_,(N-b)/my_] for a,b in loop],np.float32)
inside=np.zeros((h,w),np.uint8); cv2.fillPoly(inside,[np.round(P*4).astype(np.int32)],1,shift=2)
pxm=mx_*KX                                                    # metres per lbox pixel (x); y similar
din=nd.distance_transform_edt(inside)*pxm; dout=nd.distance_transform_edt(1-inside)*pxm
sd=np.where(inside>0,din,-dout).astype(np.float32)            # signed distance, + inside
F=np.clip((sd+4.0)/4.5,0,1).astype(np.float32)          # 1 from 0.5 m inside, fading to 0 at 4 m outside
Fin=np.clip((sd+0.5)/1.0,0,1).astype(np.float32)
oh=np.stack([(C==k).astype(np.float32) for k in range(3)],-1); oh=cv2.GaussianBlur(oh,(0,0),1.2)
# strip land (ramp, boulders, path) stays as drawn
B=json.load(open('strip_bounds.json')); K=np.load('land_classes_v2.npy'); SL=((K>0)&(K!=11)).astype(np.uint8)
# 2018 depth
DJ=json.load(open(REPO+'data/depth_seed2018.json')); DP=cv2.imread(REPO+'data/depth_seed2018.png',0)
bad=DP==255; idx=nd.distance_transform_edt(bad,return_distances=False,return_indices=True); Df=cv2.GaussianBlur(DP[idx[0],idx[1]].astype(np.float32)*0.1,(0,0),4)
a_,b_=0.0705,-0.2489                                          # depthfield fit printed by s3b_sea.py
def samp(img,LON,LAT,W0,N0,dx,dy,interp=cv2.INTER_LINEAR,border=0):
    return cv2.remap(img,((LON-W0)/dx-0.5).astype(np.float32),((N0-LAT)/dy-0.5).astype(np.float32),interp,borderMode=cv2.BORDER_CONSTANT,borderValue=border)
def sw(layer,X,Y):
    a=np.asarray(Image.open(TL+'%s/20/%d/%d.webp'%(layer,X,Y)).convert('RGBA')).astype(np.float32)
    t=np.vstack([np.hstack([a,a[:,::-1]]),np.hstack([a[::-1],a[::-1,::-1]])]); return t   # 512 mirrored, seamless
SW={'kelp':sw('kelp',964973,628990),'boulders':sw('boulders',964970,628997),'seabed':sw('seabed',964955,628985)}
PY={k:{s_:(v if s_==1 else cv2.resize(v,(512//s_,512//s_),interpolation=cv2.INTER_AREA)) for s_ in (1,2,4,8,16)} for k,v in SW.items()}
R=[(0,(150,235,225),0.10),(2,(80,200,205),0.22),(4,(40,160,190),0.36),(6,(22,120,170),0.50),(8,(20,100,155),0.56),(11,(16,78,132),0.64),(16,(12,58,108),0.70)]
dd=[r[0] for r in R]
lo=[p[0] for p in loop]; la=[p[1] for p in loop]; pad=3/KX
LW,LE,LN,LS=min(lo)-pad,max(lo)+pad,max(la)+3/KY,min(la)-3/KY
OLD=['painted','seabed','deepreef','kelp','shore','fringe','boulders','seagrass','uwtint']
NEW=['west_painted','west_seabed','west_uwtint']
cnt=0
for z in range(16,21):
    n=2**z; tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n
    s=2**(20-z)
    for X in range(int(tx(LW)),int(tx(LE))+1):
        for Y in range(int(ty(LN)),int(ty(LS))+1):
            gx=X*256+np.arange(256)+0.5; gy=Y*256+np.arange(256)+0.5
            lon=gx/(n*256)*360-180; lat=np.degrees(np.arctan(np.sinh(np.pi*(1-2*gy/(n*256)))))
            LON,LAT=np.meshgrid(lon,lat)
            f=samp(F,LON,LAT,W,N,mx_,my_); fin=samp(Fin,LON,LAT,W,N,mx_,my_)
            sbp=TL+'seabed/%d/%d/%d.webp'%(z,X,Y)
            wat=(np.asarray(Image.open(sbp).convert('RGBA'))[...,3].astype(np.float32)/255) if os.path.exists(sbp) else np.zeros((256,256),np.float32)
            f=np.maximum(fin,f*wat)                     # outside the loop, feather only into the old map's water
            if f.max()<=0: continue
            o=samp(oh,LON,LAT,W,N,mx_,my_); o=o/np.maximum(o.sum(-1,keepdims=True),1e-3)
            Dm=samp(Df,LON,LAT,DJ['W'],DJ['N'],(DJ['E']-DJ['W'])/DJ['w'],(DJ['N']-DJ['S'])/DJ['h'],border=0)
            Dn=np.clip(a_*Dm+b_,0,1)
            sl=samp(SL.astype(np.float32),LON,LAT,B['W'],B['N'],B['res']/KX,B['res']/KY)
            # swatch lookup at this zoom: global z20 pixel -> mirrored 512 swatch, averaged over s
            ix=((X*256+np.arange(256))*s)%512; iy=((Y*256+np.arange(256))*s)%512
            def look(name):
                t=PY[name][s]; q=t.shape[0]
                return t[np.ix_((Y*256+np.arange(256))%q,(X*256+np.arange(256))%q)]
            sl_=look('seabed')[...,:3].mean(-1); sl_=sl_/max(sl_.mean(),1)          # keep the swatch's ripples, recolour by depth
            k=(0.10+0.55*Dn+0.05)[...,None]
            sandc=np.array([226,212,172],np.float32)*sl_[...,None]*(1-k)+np.array([24,96,128],np.float32)*k
            tgt={}
            tgt['seabed']=np.dstack([sandc,np.full(Dm.shape,255,np.float32)])
            tgt['painted']=tgt['seabed'].copy()
            kl=look('kelp'); tgt['kelp']=np.dstack([kl[...,:3],kl[...,3]*o[...,1]])
            bo=look('boulders'); tgt['boulders']=np.dstack([bo[...,:3],bo[...,3]*o[...,2]])
            rgb=np.stack([np.interp(Dm,dd,[r[1][c] for r in R]) for c in range(3)],-1); al=np.interp(Dm,dd,[r[2] for r in R])*(1-0.6*o[...,2])
            tgt['uwtint']=np.dstack([rgb,al*255])
            for L in OLD+NEW:
                base=L.replace('west_','')
                ff=f*(1-sl) if L.startswith('west_') else f
                if ff.max()<=0.002: continue
                T_=tgt.get(base,np.zeros((256,256,4),np.float32))
                if L.startswith('west_') and not os.path.isdir(TL+L): continue
                p='%s/%d/%d/%d.webp'%(L,z,X,Y)
                if os.path.exists(TL+p):
                    if not L.startswith('west_') and not os.path.exists(BK+p) and not (os.path.exists(BK+'NEW_FILES.txt') and p in open(BK+'NEW_FILES.txt').read().split()):
                        os.makedirs(os.path.dirname(BK+p),exist_ok=True); shutil.copy2(TL+p,BK+p)
                    old=np.asarray(Image.open(TL+p).convert('RGBA')).astype(np.float32)
                else:
                    if L.startswith('west_') : 
                        old=np.zeros((256,256,4),np.float32)
                    else:
                        # a tile the old layer never had: only write it if this layer has content here
                        old=np.zeros((256,256,4),np.float32)
                        if T_[...,3].max()<1: continue
                        open(BK+'NEW_FILES.txt','a').write(p+'\n')
                # premultiplied blend old -> target by ff
                fa=ff[...,None]; oa=old[...,3:]/255; ta=T_[...,3:]/255
                A=oa*(1-fa)+ta*fa
                RGB=(old[...,:3]*oa*(1-fa)+T_[...,:3]*ta*fa)/np.maximum(A,1e-4)
                outp=np.dstack([RGB,A*255]).clip(0,255).astype(np.uint8)
                if A.max()<=0.002 and not os.path.exists(TL+p): continue
                os.makedirs(os.path.dirname(TL+p),exist_ok=True)
                if base=='painted' and not L.startswith('west_'):
                    Image.fromarray(outp[...,:3]).save(TL+p,quality=80,method=4)
                else:
                    Image.fromarray(outp).save(TL+p,quality=80,method=4)
                cnt+=1
print('tiles written',cnt)
