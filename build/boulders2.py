# Barren-boulder field drawn from the owner's 16 Dec 2026 photos: packed rounded granite boulders,
# mixed sizes (mostly 0.5-1.5 m, a few 2-3 m), some oval and some flat slabs, grey-green algal turf
# with fine speckle, a few dark-brown and a few pink-red (coralline) ones, dark gaps between.
# At the edge they thin out onto sand, with small kelp tufts on the outer boulders.
import numpy as np,cv2
from scipy import ndimage as nd

PAL=[  # colour, weight
 ([124,134,116],22),([110,122,104],18),([136,140,122],14),([116,128,122],12),   # turf grey-green
 ([150,150,140],8),                                                             # pale granite
 ([62,56,48],7),                                                                # dark brown/black
 ([140,108,106],3),                                                             # coralline pink-red
 ([110,118,72],7),([96,108,80],6)]                                              # olive turf
def _fbm(shape,px,seed,oct=3):
    r=np.random.default_rng(seed); H,W=shape; out=np.zeros(shape,np.float32); a=1; t=0
    for o in range(oct):
        s=max(1,int(px/2**o)); h,w=H//s+3,W//s+3
        out+=a*cv2.resize(r.random((h,w)).astype(np.float32),(w*s,h*s),interpolation=cv2.INTER_CUBIC)[:H,:W]; t+=a; a*=0.5
    return out/t
def hill(h,az=315,alt=40):
    gy,gx=np.gradient(h); sl=np.pi/2-np.arctan(np.hypot(gx,gy)); asp=np.arctan2(-gx,gy); a=np.radians(az); al=np.radians(alt)
    return np.clip(np.sin(al)*np.sin(sl)+np.cos(al)*np.cos(sl)*np.cos(a-asp),0,1).astype(np.float32)

def field(mask,res,seed=5,sand=None,edge_m=6.0,stray_m=2.5):
    """mask: bool grid of the boulder zone. res: m/px. sand: HxWx3 sand colour under the gaps at the edge.
    returns rgb (float), alpha (0..1: boulders 1, sand between edge boulders 1, outside 0), height"""
    H,W=mask.shape; r=np.random.default_rng(seed)
    din=nd.distance_transform_edt(mask)*res              # metres inside the zone
    dout=nd.distance_transform_edt(~mask)*res            # metres outside
    # where boulders may sit, and how densely: full inside, thinning over edge_m, a few strays outside
    dens=np.where(mask,np.clip(0.25+0.75*(din/edge_m)**0.7,0,1),np.clip(1-dout/stray_m,0,1)*0.12)
    cand=np.argwhere(dens>0)
    area=(dens>0).sum()*res*res
    n=int(area*3.2)                                      # oversample, then thin by density
    pick=cand[r.integers(0,len(cand),n)]
    keep=r.random(n)<dens[pick[:,0],pick[:,1]]; pick=pick[keep]; n=len(pick)
    edge=din[pick[:,0],pick[:,1]]<edge_m
    d=np.exp(r.normal(np.log(0.95),0.4,n)).clip(0.4,2.4)            # diameter, m
    big=r.random(n)<0.015; d[big]=r.uniform(2.2,3.2,big.sum())
    asp=r.uniform(1.0,1.4,n); ang=r.uniform(0,np.pi,n)
    slab=r.random(n)<0.10
    w=np.array([p[1] for p in PAL],float); w/=w.sum(); ci=r.choice(len(PAL),n,p=w)
    hgt=d*np.where(slab,0.25,0.55)
    order=np.argsort(hgt)                                # draw low ones first
    Hm=np.zeros((H,W),np.float32); ID=np.full((H,W),-1,np.int32)
    for k in order:
        y,x=pick[k]; a=d[k]*asp[k]/2/res; b=d[k]/asp[k]/2/res; R=int(np.ceil(max(a,b)))+1
        y0,y1,x0,x1=max(0,y-R),min(H,y+R+1),max(0,x-R),min(W,x+R+1)
        yy,xx=np.mgrid[y0:y1,x0:x1]; u=(xx-x)*np.cos(ang[k])+(yy-y)*np.sin(ang[k]); v=-(xx-x)*np.sin(ang[k])+(yy-y)*np.cos(ang[k])
        q=1-(u/a)**2-(v/b)**2
        hh=np.where(q>0,hgt[k]*(np.clip(q*3,0,1)**0.35 if slab[k] else np.sqrt(np.clip(q,0,1))),0).astype(np.float32)
        upd=hh>Hm[y0:y1,x0:x1]; Hm[y0:y1,x0:x1][upd]=hh[upd]; ID[y0:y1,x0:x1][upd]=k
    rock=ID>=0
    base=np.array([p[0] for p in PAL],np.float32)[ci]
    col=np.zeros((H,W,3),np.float32); col[rock]=base[ID[rock]]
    # fine speckle and turf mottling
    sp=_fbm((H,W),1,seed+1,2); mo=_fbm((H,W),3,seed+2,3)
    col*= (0.82+0.36*sp)[...,None]
    olive=np.array([108,116,74],np.float32); t=np.clip((mo-0.5)*1.6,0,0.45)[...,None]*rock[...,None]
    col=col*(1-t)+olive*t
    pinkk=(ci[ID.clip(0)]==6)&rock; spk=(sp>0.62)&pinkk; col[spk]=col[spk]*0.6+np.array([220,200,190],np.float32)*0.4
    # shading: sun from the NW, crevices and cast shadows to the SE
    hs=hill(cv2.GaussianBlur(Hm/res,(0,0),0.7))
    ao=np.clip(cv2.GaussianBlur(Hm,(0,0),0.6/res)-Hm,0,1)
    cast=np.clip(np.roll(np.roll(Hm,2,0),2,1)-Hm-0.05,0,1)
    shade=(0.45+0.75*hs)*(1-1.6*ao)*(1-0.9*np.clip(cast*3,0,1))
    col*=shade.clip(0.15,1.3)[...,None]
    # gaps: dark crevice deep in the field, sand where the boulders thin out
    gap=~rock
    crev=np.array([46,54,52],np.float32)
    if sand is None: sand=np.full((H,W,3),[196,190,166],np.float32)
    sandshade=sand*(1-0.45*np.clip(cast*3,0,1))[...,None]*(1-0.3*np.clip(ao*2,0,1))[...,None]
    ed=np.clip((din-edge_m*0.4)/(edge_m*0.6),0,1)[...,None]          # 0 at the edge -> sand, 1 inside -> crevice
    col[gap]=(sandshade*(1-ed)+crev*ed)[gap]
    # kelp tufts on outer boulders
    tuftk=np.flatnonzero(edge&(r.random(n)<0.12))
    tm=np.isin(ID,tuftk)&(_fbm((H,W),1,seed+3,1)>0.55)
    col[tm]=col[tm]*0.35+np.array([60,58,30],np.float32)*0.65
    alpha=np.where(mask,1.0,rock*1.0).astype(np.float32)
    return col,alpha,Hm

if __name__=='__main__':
    res=0.2; H,W=300,400                                   # 60 x 80 m test patch
    yy,xx=np.mgrid[0:H,0:W]
    mask=xx<200+30*np.sin(yy/23.0)+12*np.sin(yy/7.0)
    sand=np.full((H,W,3),[196,190,166],np.float32)*(0.92+0.1*_fbm((H,W),8,9))[...,None]
    col,a,_=field(mask,res,sand=sand)
    out=np.where(a[...,None]>0,col,sand)
    k=0.18; out=out*(1-k)+np.array([24,96,128],np.float32)*k          # same water tint as the map
    big=cv2.resize(np.clip(out,0,255).astype(np.uint8),(W*3,H*3),interpolation=cv2.INTER_CUBIC)
    cv2.imwrite('boulders2_test.png',big[...,::-1]); print('ok')
