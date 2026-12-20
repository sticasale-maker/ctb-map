# w14, 20 Dec 2026 (coordinator: Underwater patchwork at z19 by the old west edge, 151.29096): the two tint layers must
# partition space with no overlap, no gap and no step in value.
#  - uwtint (old) OWNS every tile column that contains the old edge (the straddle column) at every zoom: its pixels west
#    of the edge (pixel centre < oldW) take the strip's tint, its own part-transparent edge pixels take the solid value
#    beside them.
#  - west_uwtint owns only tile columns wholly west of the edge (index.html never asks it for the straddle column), and
#    its straddle/east tiles are deleted.
#  - the strip tint is pulled onto the old tint at the edge, row by row (smoothed 3 m along the edge), the correction
#    fading out over 30 m westward, so the colour is continuous across 151.29096.
# Needs s4_tile.py to write west_uwtint WITHOUT the old top-up (plain strip tint to the strip's east end). Run LAST.
import sys,os,json,math as m,numpy as np,cv2
from PIL import Image
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
import tilebk
TL=tilebk.TL; B=json.load(open('strip_bounds.json')); oldW=B['oldW']
FADE_M=30.0
def rd(p):
    return np.asarray(Image.open(TL+p).convert('RGBA'),np.float32) if os.path.exists(TL+p) else None
def wr(p,t):
    tilebk.touch(p); os.makedirs(os.path.dirname(TL+p),exist_ok=True)
    Image.fromarray(np.clip(np.round(t),0,255).astype(np.uint8),'RGBA').save(TL+p,quality=80,method=4)
def rm(p):
    if os.path.exists(TL+p): tilebk.touch(p); os.remove(TL+p)
cnt=dict(own=0,west=0,deleted=0)
for z in range(16,21):
    n=2**z; mpp=156543.03392*m.cos(m.radians((B['N']+B['S'])/2))/n
    tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n
    g=tx(oldW)*256; Xs=int(g//256); Xw0=int(tx(B['W'])); Y0,Y1=int(ty(B['N'])),int(ty(B['S']))
    ce=int(np.ceil(g-0.5))-Xs*256          # first pixel (in the straddle tile) whose centre is at or east of oldW
    ncol=Xs-Xw0+1; H=(Y1-Y0+1)*256
    Wm=np.zeros((H,ncol*256,4),np.float32); Om=np.zeros((H,256,4),np.float32); haveW=np.zeros(Y1-Y0+1,bool); haveO=np.zeros(Y1-Y0+1,bool)
    for j,Y in enumerate(range(Y0,Y1+1)):
        for i,X in enumerate(range(Xw0,Xs+1)):
            t=rd('west_uwtint/%d/%d/%d.webp'%(z,X,Y))
            if t is not None: Wm[j*256:(j+1)*256,i*256:(i+1)*256]=t; haveW[j]|=(X==Xs)
        t=rd('uwtint/%d/%d/%d.webp'%(z,Xs,Y))
        if t is not None: Om[j*256:(j+1)*256]=t; haveO[j]=True
    E=(ncol-1)*256+ce                       # the edge column in mosaic coordinates
    # old edge pixels: the solid value beside them (they were resampled against nothing and run light/dark)
    ref=Om[:,min(255,ce+3)].copy()
    for k in range(0,3):
        c=ce+k
        if c<256:
            lo=Om[:,c,3]<ref[:,3]; Om[lo,c]=ref[lo]
    Om[:,:ce]=0
    # continuity: strip tint matched to the old tint at the edge
    wref=Wm[:,max(0,E-3):E].mean(1); ok=((ref[:,3]>25)&(wref[:,3]>25)).astype(np.float32)
    d=(ref-wref)*ok[:,None]
    from scipy.ndimage import gaussian_filter1d as gf
    s=max(3.0/mpp,1.0)
    den=gf(ok,s,mode='nearest'); dd=gf(d,s,axis=0,mode='nearest')
    for _ in range(4):                       # rows without a sea pair borrow from further along the edge
        miss=den<1e-3
        if not miss.any(): break
        s*=4; den2=gf(ok,s,mode='nearest'); dd2=gf(d,s,axis=0,mode='nearest')
        den=np.where(miss,den2,den); dd=np.where(miss[:,None],dd2,dd)
    delta=dd/np.maximum(den,1e-6)[:,None]; delta[den<1e-6]=0
    cols=np.arange(ncol*256); wgt=np.clip(1-(E-cols)*mpp/FADE_M,0,1)*(cols<E)
    sea=(Wm[...,3]>10).astype(np.float32)
    Wm+=delta[:,None,:]*(wgt[None,:,None]*sea[...,None])
    Wm[:,E:]=0
    # straddle column: one layer, the old one, west part from the strip
    for j,Y in enumerate(range(Y0,Y1+1)):
        sl=slice(j*256,(j+1)*256)
        st=Om[sl].copy(); st[:,:ce]=Wm[sl,(ncol-1)*256:(ncol-1)*256+ce]
        if haveO[j] or st[...,3].max()>=1: wr('uwtint/%d/%d/%d.webp'%(z,Xs,Y),st); cnt['own']+=1
        for i,X in enumerate(range(Xw0,Xs)):
            p='west_uwtint/%d/%d/%d.webp'%(z,X,Y); t=Wm[sl,i*256:(i+1)*256]
            if os.path.exists(TL+p) or t[...,3].max()>=1: wr(p,t); cnt['west']+=1
        X=Xs
        while os.path.isdir(TL+'west_uwtint/%d/%d'%(z,X)) or X==Xs:
            p='west_uwtint/%d/%d/%d.webp'%(z,X,Y)
            if os.path.exists(TL+p): rm(p); cnt['deleted']+=1
            X+=1
            if X>Xs+3: break
print('uw seam: straddle tiles owned by uwtint',cnt['own'],'west tiles matched',cnt['west'],'west straddle/east tiles deleted',cnt['deleted'])
