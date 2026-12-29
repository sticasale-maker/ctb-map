"""30 Dec 2026: the old map's coast moved to the aerial waterline in the stretches still off it: Shelly Beach (rock and
trees were drawn between the sand and the water), the headland's tip and west side, the rocks between the pool and
Shelly, and the Fairy Bower corner. The east side of the headland was done on 22 Dec (build/eastext/r4_*).

The lines in coast_trace.json were traced by hand on the NSW aerial (z19 pixels of the mosaic starting at tile X0,Y0)
and checked against a second aerial (Esri World Imagery). Works straight on the tiles, no big intermediates needed:
edits the z20 tiles, then blends the same change into z16-19. Always starts from the tiles of BASE (git), so it can be
run again. Then bakes only the squares it touched. Bump TV in index.html after it.
Run from the repo root: python build/coast2026-12/coast_fix.py
"""
import os,io,sys,json,subprocess,numpy as np,cv2
from PIL import Image
from scipy import ndimage as nd
from concurrent.futures import ThreadPoolExecutor
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(os.path.dirname(HERE)); TL=os.path.join(ROOT,'tiles')
T=json.load(open(os.path.join(HERE,'coast_trace.json'))); BASE=T['base']; TX0,TY0=T['X0'],T['Y0']   # z19 tile origin
M20=0.124061                                       # metres per z20 pixel here
# work window in z20 tiles, wide enough for the texture sources
WX0,WY0,WX1,WY1=[int(v) for v in T['window20']]; W,H=(WX1-WX0+1)*256,(WY1-WY0+1)*256
def rd(L,z,x,y,mode):
    r=subprocess.run(['git','show','%s:tiles/%s/%d/%d/%d.webp'%(BASE,L,z,x,y)],cwd=ROOT,capture_output=True)
    if r.returncode: return None
    im=Image.open(io.BytesIO(r.stdout)).convert(mode); return np.asarray(im if im.size==(256,256) else im.resize((256,256)),np.float32)
def mos(L,mode='RGBA'):
    a=np.zeros((H,W,len(mode)),np.float32)
    XY=[(x,y) for x in range(WX0,WX1+1) for y in range(WY0,WY1+1)]
    with ThreadPoolExecutor(8) as ex: TT=list(ex.map(lambda q:rd(L,20,q[0],q[1],mode),XY))
    for (x,y),t in zip(XY,TT):
        if t is not None: a[(y-WY0)*256:(y-WY0+1)*256,(x-WX0)*256:(x-WX0+1)*256]=t
    return a
P=lambda pts:(np.array(pts,np.float32)*2+np.array([(TX0*2-WX0)*256,(TY0*2-WY0)*256],np.float32))   # z19 mosaic px -> window px
def fill(pts):
    m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.round(P(pts)*8).astype(np.int32)],1,shift=3); return m>0
rng=np.random.default_rng(7)
def noise(s): n=cv2.GaussianBlur(rng.standard_normal((H,W)).astype(np.float32),(0,0),s); return n/n.std()
L0={k:mos(k) for k in('seabed','uwtint','boulders','shore')}; P0=mos('painted','RGB')
seabed,uw,boul,shore=[L0[k].copy() for k in('seabed','uwtint','boulders','shore')]; paint=P0.copy()
# ---- the freed area: seaward of the traced line, where the map drew land
oldland=seabed[...,3]<128; seaside=np.zeros((H,W),bool); beach=np.zeros((H,W),bool)
ragged=np.zeros((H,W),np.float32)
for s in T['stretches']:
    m=fill(s['line']+s['offshore']); seaside|=m
nx,ny=noise(14)*5+noise(45)*7,noise(14)*5+noise(45)*7                                   # a natural 0.5 m wobble on the rock edge, none on the beach
bz=cv2.GaussianBlur(fill(T['beachzone']).astype(np.float32),(0,0),12)
gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
seaside=cv2.remap(cv2.GaussianBlur(seaside.astype(np.float32),(0,0),9),gx+nx*(1-bz),gy+ny*(1-bz),cv2.INTER_LINEAR)>0.5
freed=seaside&oldland
freed=nd.binary_opening(freed,iterations=3)
sea=(~oldland)|freed
hol=nd.binary_fill_holes(sea)&~sea; hl,n=nd.label(hol); sz=nd.sum(hol,hl,range(1,n+1)); sea|=np.isin(hl,np.nonzero(sz<2500)[0]+1); freed=sea&oldland
near=nd.distance_transform_edt(~freed)*M20                      # metres from the freed area
zone=np.clip(1-(near-5)/2,0,1)*sea                              # recompute within 5 m of it, fading out by 7 m
dc=nd.distance_transform_edt(sea)*M20                           # metres off the new coast
# ---- seabed and depth tint: carry the nearest open-water colour in
def carry(a,ok,blur):
    iy,ix=nd.distance_transform_edt(~ok,return_distances=False,return_indices=True); f=a[iy,ix]
    g=np.dstack([cv2.GaussianBlur(f[...,c],(0,0),blur) for c in range(f.shape[2])]); w=np.clip(nd.distance_transform_edt(~ok)/20,0,1)[...,None]
    return f*(1-w)+g*w
ok=L0['seabed'][...,3]>250
s2=carry(seabed,ok,18); grain=noise(1.2)*1.6+noise(5)*1.4
s2[...,:3]+=grain[...,None]*np.clip(near<0.1,0,1)[...,None]
w_edge=np.where(bz>0.5,2.0,2.6); al=np.clip((dc-0.15)/w_edge,0,1); al=al*al*(3-2*al)*255
z3=zone[...,None]
new=np.dstack([s2[...,:3],np.maximum(al,seabed[...,3]*(near>0))])
seabed=np.where(z3>0,seabed*(1-z3)+new*z3,seabed); seabed[...,:3]=np.where((z3>0),s2[...,:3],seabed[...,:3])
okt=ok&(nd.distance_transform_edt(ok)*M20>1.0); u2=carry(uw,okt,14)
uwn=np.dstack([u2[...,:3],u2[...,3]*np.clip(dc/0.6,0,1)]); uw=np.where(z3>0,uwn*z3+uw*(1-z3),uw)
# ---- the illustrated base: shallow water under the freed area, so the seabed's fade gives a thin pale waterline
foam=(np.clip(0.5+0.5*noise(4),0,1)*(1-bz)+0.75*bz)[...,None]
wat=np.array([150,165,166],np.float32)*(1-foam*0.6)+np.array([226,230,224],np.float32)*foam*0.6
fr=cv2.GaussianBlur((sea&(near<4)).astype(np.float32),(0,0),1.6)[...,None]
paint=paint*(1-fr)+wat*fr
# ---- reef over the freed area: boulders round the tip, shallow rocky reef along the rocks, bare sand at the beach
def tex_shift(a,dx,dy): return np.roll(np.roll(a,-int(dy*2),0),-int(dx*2),1)      # sample at +(dx,dy) z19 px
rag=noise(9)*0.5+noise(3)*0.35
bz2=np.clip((cv2.GaussianBlur(fill(T['boulderzone']).astype(np.float32),(0,0),14)-0.5+rag*0.35)/0.08,0,1); bsrc=tex_shift(L0['boulders'],*T['boulder_shift'])
db=np.clip((dc-1.0+rag*0.7)/0.5,0,1)
bd=np.clip(1-near/3.5,0,1)*sea*bz2*db; bd=np.clip(bd*3,0,1)
seam=np.clip((cv2.GaussianBlur(fill(T['seam']).astype(np.float32),(0,0),7)-0.5+rag*0.4)/0.08,0,1)*sea*db*nd.binary_dilation(fill(T['seam']),iterations=16); bd=np.maximum(bd,seam)   # the straight join of the 22 Dec patch at the tip, made ragged
old=boul[...,3]/255; add=bd*bsrc[...,3]/255*(1-old)
a=old+add; boul=np.dstack([np.where(a[...,None]>0,(boul[...,:3]*old[...,None]+bsrc[...,:3]*add[...,None])/np.maximum(a,1e-3)[...,None],boul[...,:3]),a*255])
x0,y0,x1,y1=[int(v) for v in np.ravel(P([T['shoresrc'][:2],T['shoresrc'][2:]]))]
src=L0['shore'][y0:y1,x0:x1]; print('shore source opaque %.3f'%(src[...,3]>200).mean(),src.shape)
iy=np.abs((np.arange(H)+src.shape[0])%(2*src.shape[0])-src.shape[0]).clip(0,src.shape[0]-1); ix=np.abs((np.arange(W)+src.shape[1])%(2*src.shape[1])-src.shape[1]).clip(0,src.shape[1]-1)
stex=src[iy][:,ix]
for r in T['reefzones']:
    z=cv2.GaussianBlur(fill(r['poly']).astype(np.float32),(0,0),6)
    cov=np.clip(1-near/2.5,0,1)*sea*z*np.clip((dc-0.9+rag*0.8)/0.4,0,1)
    cov=np.clip((cov-0.5+(r['cover']-0.5)*1.0+rag*r['rag'])/0.12,0,1)*(cov>0.05)
    old=shore[...,3]/255; add=cov*stex[...,3]/255*(1-old); a=old+add
    shore=np.dstack([np.where(a[...,None]>0,(shore[...,:3]*old[...,None]+stex[...,:3]*add[...,None])/np.maximum(a,1e-3)[...,None],shore[...,:3]),a*255])
# ---- drawn land: sand down to the waterline at Shelly Beach, and rock where trees and pools were drawn on the bare tip
sz=np.any([fill(q) for q in T['sandzones']],0)&~sea; x0,y0,x1,y1=[int(v) for v in np.ravel(P([T['sandsrc'][:2],T['sandsrc'][2:]]))]
def tile(a): h,w=a.shape[:2]; j=np.abs((np.arange(H)+h)%(2*h)-h).clip(0,h-1); i=np.abs((np.arange(W)+w)%(2*w)-w).clip(0,w-1); return a[j][:,i]
sand=tile(P0[y0:y1,x0:x1]); dl=nd.distance_transform_edt(~sea)*M20
wet=np.clip(1-dl/3.5,0,1)[...,None]**1.3; sand=sand*(1-wet*np.array([0.16,0.21,0.28]))
sw=cv2.GaussianBlur(sz.astype(np.float32),(0,0),3)[...,None]*(~sea)[...,None]; paint=paint*(1-sw)+sand*sw
rz=np.any([fill(q) for q in T['rockzones']],0)&~sea; R,G,B=P0[...,0],P0[...,1],P0[...,2]
bad=rz&~((R>G+18)&(R>B+45)&(R>105)); bad=nd.binary_dilation(nd.binary_opening(bad,iterations=3),iterations=9)&rz
x0,y0,x1,y1=[int(v) for v in np.ravel(P([T['rocksrc'][:2],T['rocksrc'][2:]]))]; rock=tile(P0[y0:y1,x0:x1])
rw=cv2.GaussianBlur(bad.astype(np.float32),(0,0),2.5)[...,None]*(~sea)[...,None]; paint=paint*(1-rw)+rock*rw
x0,y0,x1,y1=[int(v) for v in np.ravel(P([T['treesrc'][:2],T['treesrc'][2:]]))]; tree=tile(P0[y0:y1,x0:x1])   # the shade of trees by the car park had become a dark pool
bx=fill(T['shadebox']); dk=bx&(B>R+4)&(P0.mean(2)<85); dk=nd.binary_dilation(nd.binary_opening(dk,iterations=2),iterations=6)&bx
tw=cv2.GaussianBlur((fill(T['treezone'])|dk).astype(np.float32),(0,0),2.0)[...,None]; paint=paint*(1-tw)+tree*tw
print('freed %.0f m2, rock redrawn %.0f m2, sand redrawn %.0f m2'%(freed.sum()*M20**2,bad.sum()*M20**2,sz.sum()*M20**2))
np.save(os.environ.get('OUT','/tmp')+'/freed.npy',np.packbits(freed)); np.save(os.environ.get('OUT','/tmp')+'/shape.npy',np.array([H,W,WX0,WY0]))
np.save(os.environ.get('OUT','/tmp')+'/seanew.npy',np.packbits(sea))
# ---- write z20, then the same change into the smaller zooms
out={'painted':(P0,paint,'RGB'),'seabed':(L0['seabed'],seabed,'RGBA'),'uwtint':(L0['uwtint'],uw,'RGBA'),'boulders':(L0['boulders'],boul,'RGBA'),'shore':(L0['shore'],shore,'RGBA')}
touched=set()
for L,(o,nw,mode) in out.items():
    nw=np.clip(nw,0,255); ch=np.abs(nw-o).max(2)>1.5
    if mode=='RGBA': ch&=(np.maximum(o[...,3],nw[...,3])>2)
    ch=cv2.GaussianBlur(nd.binary_dilation(ch,iterations=2).astype(np.float32),(0,0),1.0)
    pm=np.concatenate([nw[...,:3]*nw[...,3:]/255,nw[...,3:]],2) if mode=='RGBA' else nw
    cnt=0
    for z in range(20,15,-1):
        f=2**(20-z); X0,Y0=WX0//f,WY0//f
        pw=((X0*f)-WX0)*256,((Y0*f)-WY0)*256                    # window may start inside a tile of the smaller zoom
        px,py=-pw[0],-pw[1]; hh=-(-(H+py)//(256*f))*256*f; ww=-(-(W+px)//(256*f))*256*f
        padd=lambda a:np.pad(a,((py,hh-H-py),(px,ww-W-px))+((0,0),)*(a.ndim-2))
        c=cv2.resize(padd(ch),(ww//f,hh//f),interpolation=cv2.INTER_AREA); n=cv2.resize(padd(pm),(ww//f,hh//f),interpolation=cv2.INTER_AREA)
        c=np.clip(c*1.0,0,1)
        for j in range(hh//f//256):
            for i in range(ww//f//256):
                w=c[j*256:j*256+256,i*256:i*256+256]
                if w.max()<0.02: continue
                x,y=X0+i,Y0+j; t=rd(L,z,x,y,mode); t=np.zeros((256,256,len(mode)),np.float32) if t is None else t
                q=n[j*256:j*256+256,i*256:i*256+256]; w=w[...,None]
                if mode=='RGBA':
                    p=np.concatenate([t[...,:3]*t[...,3:]/255,t[...,3:]],2)*(1-w)+q*w; r=np.concatenate([p[...,:3]/np.maximum(p[...,3:]/255,1e-3),p[...,3:]],2)
                    r[...,:3]=np.where(p[...,3:]<1,t[...,:3],r[...,:3])
                else: r=t*(1-w)+q*w
                if mode=='RGBA' and r[...,3].max()<1: continue
                d=os.path.join(TL,L,str(z),str(x)); os.makedirs(d,exist_ok=True)
                Image.fromarray(np.clip(np.round(r),0,255).astype(np.uint8),mode).save(os.path.join(d,'%d.webp'%y),quality=86,method=4); touched.add((z,x,y)); cnt+=1
    print(L,cnt,'tiles',flush=True)
# ---- bake only the squares touched (build/bake.py's own rules), and z15 from them
sys.path.insert(0,os.path.join(ROOT,'build')); import bake
with ThreadPoolExecutor(4) as ex: print(sum(ex.map(bake.bake,sorted(touched))),'flat tiles')
for kind in('flat_nat','flat_uw'):
    for x,y in {(a//2,b//2) for z,a,b in touched if z==16}:
        big=Image.new('RGB',(512,512),(0,0,0))
        for dx in(0,1):
            for dy in(0,1):
                p=os.path.join(TL,kind,'16',str(2*x+dx),'%d.webp'%(2*y+dy))
                if os.path.exists(p): big.paste(Image.open(p).convert('RGB'),(256*dx,256*dy))
        big.resize((256,256),Image.LANCZOS).save(os.path.join(TL,kind,'15',str(x),'%d.webp'%y),'WEBP',quality=82,method=6)
