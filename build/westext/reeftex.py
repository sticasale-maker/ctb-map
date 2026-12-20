# House-style dense reef texture without visible repeats: K mirrored copies of the dense shore swatch at fixed random
# offsets/rotations, blended by smooth random weights defined on the global z20 pixel lattice (same in every tile/zoom).
import numpy as np,cv2,os
from PIL import Image
TL='C:/Users/stica/repos/ctb-map/tiles/'
def _rt(p): return np.asarray(Image.open(TL+p).convert('RGBA')).astype(np.float32)
def _dense(sw):
    acc=np.zeros_like(sw)
    for d in ((0,0),(97,151),(173,41),(59,203),(211,113),(131,229)):   # translated copies of itself (rotations look kaleidoscopic)
        for t_ in (np.roll(sw,d,axis=(0,1)),):
            a=t_[...,3:]/255; acc[...,:3]=t_[...,:3]*a+acc[...,:3]*(1-a); acc[...,3:]=a*255+acc[...,3:]*(1-a)
    acc[...,:3]=acc[...,:3]/np.maximum(acc[...,3:]/255,1e-3); return acc
def _periodic(t):
    # seamless wrap without mirror symmetry: blend the tile with itself rolled by half, weighted away from its own borders
    n=t.shape[0]; r=np.minimum(np.arange(n),n-1-np.arange(n))/(n/2); w=np.minimum.outer(r,r)[...,None].astype(np.float32)
    w=np.clip(w*2.2,0,1)
    a=t; b=np.roll(t,(n//2,n//2),axis=(0,1))
    pa=np.dstack([a[...,:3]*a[...,3:]/255,a[...,3:]]); pb=np.dstack([b[...,:3]*b[...,3:]/255,b[...,3:]])
    p=pa*w+pb*(1-w); al=p[...,3:]; return np.dstack([p[...,:3]/np.maximum(al/255,1e-3),al])
GAIN=1.45   # owner 20 Dec 2026 (w13): stacking copies flattens the stones; restore the old reef's contrast (sd 17 at z20, 13 at z18)
def _contrast(t,g=GAIN):
    a=t[...,3]>150; mcol=t[a,:3].mean(0); t=t.copy(); t[...,:3]=np.clip(mcol+(t[...,:3]-mcol)*g,0,255); return t
SRC=['shore/20/964960/628998.webp','shore/20/964959/628998.webp','shore/20/964958/628997.webp','shore/20/964959/628997.webp']
_S=None
def _swatches():
    global _S
    if _S is None:
        base=[_contrast(_dense(_periodic(_rt(p)))) for p in SRC]      # 256 each, seamless when wrapped
        rng=np.random.default_rng(20261220)
        _S=[]
        for k in range(6):
            t=np.rot90(base[k%4],int(rng.integers(4))).copy()
            off=rng.integers(0,256,2)
            pyr={s_:(t if s_==1 else cv2.resize(t,(256//s_,256//s_),interpolation=cv2.INTER_AREA)) for s_ in (1,2,4,8,16)}
            _S.append((pyr,off))
    return _S
def _hash(ix,iy,k):
    h=(ix*374761393+iy*668265263+k*2147483647)&0xffffffff
    h=((h^(h>>13))*1274126177)&0xffffffff
    return (h&0xffff)/65535.0
def _noise(gx,gy,k,cell=96.0):
    fx=gx/cell; fy=gy/cell; ix=np.floor(fx).astype(np.int64); iy=np.floor(fy).astype(np.int64); tx=fx-ix; ty=fy-iy
    tx=tx*tx*(3-2*tx); ty=ty*ty*(3-2*ty)
    a=_hash(ix,iy,k); b=_hash(ix+1,iy,k); c=_hash(ix,iy+1,k); d=_hash(ix+1,iy+1,k)
    return (a*(1-tx)+b*tx)*(1-ty)+(c*(1-tx)+d*tx)*ty
def tex(X0px,Y0px,Wd,Hd,s):
    """texture for the zoom-(20-log2 s) pixel block starting at global pixel (X0px,Y0px), size Wd x Hd"""
    S=_swatches(); xs=X0px+np.arange(Wd); ys=Y0px+np.arange(Hd)
    GX,GY=np.meshgrid((xs+0.5)*s,(ys+0.5)*s)
    ws=[np.exp(22*_noise(GX,GY,k)) for k in range(len(S))]; tot=sum(ws)
    col=np.zeros((Hd,Wd,3),np.float32); al=np.zeros((Hd,Wd),np.float32); wa=np.zeros((Hd,Wd),np.float32)
    for (pyr,off),w in zip(S,ws):
        t=pyr[s]; q=t.shape[0]
        sub=t[np.ix_((ys+off[1]//s)%q,(xs+off[0]//s)%q)]; a=sub[...,3]/255; w=w/tot
        col+=sub[...,:3]*(a*w)[...,None]; wa+=a*w; al=1-(1-al)*(1-a*w*1.5).clip(0,1)
    col/=np.maximum(wa,1e-4)[...,None]
    return np.dstack([col,np.clip(np.maximum(al,wa*1.2),0,1)*255])
