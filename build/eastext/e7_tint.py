# Underwater tint partition for the extension (like westext/s21_uwseam.py): no spot tinted twice or not at all.
#  uwtint (old) owns every tile that touches the old box BOUNDS.tex: its pixels whose centre lies east of tex.E or south of
#    tex.S take the extension tint, and its own part-transparent edge pixels take the solid value beside them.
#  east_uwtint owns tiles that do not touch tex and reach east of tex.E; south_uwtint owns tiles wholly south of tex.S and
#    not east of tex.E. west_uwtint keeps tiles wholly west of tex.W (index.html's westOnly rule); its tiles straddling
#    tex.S lose nothing, as the south band is land there (checked below).
# The extension tint was pulled onto the old tint along tex.E in e5_sea.py. Run after e5 (and after any old uwtint change).
import json,math as m,numpy as np,cv2,os,sys
from PIL import Image
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb east ext")
Image.MAX_IMAGE_PIXELS=None
KX,KY=92505.2,110574.0; OUT=r'C:/Users/stica/repos/ctb-map/tiles/'
T=json.load(open('tex_bounds.json')); EB=json.load(open('east_bounds.json')); SB=json.load(open('south_bounds.json'))
WB=json.load(open('west_bounds.json'))
IM={'east':np.asarray(Image.open('east_tint.png').convert('RGBA')),'south':np.asarray(Image.open('south_tint.png').convert('RGBA'))}
BX={'east':EB,'south':SB}
def tx(lon,n): return (lon+180)/360*n
def ty(lat,n): return (1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n
_ds={}
def src(name,z):
    B=BX[name]; n=2**z; mpp=156543.03*m.cos(m.radians((B['N']+B['S'])/2))/n; f=max(1.0,mpp/B['res'])
    if (name,z) not in _ds:
        img=IM[name]; Hp,Wp=img.shape[:2]
        _ds[(name,z)]=(img if f<1.5 else cv2.resize(img,(int(Wp/f),int(Hp/f)),interpolation=cv2.INTER_AREA),(1 if f<1.5 else f))
    return _ds[(name,z)]
def ext(z,lon,lat):
    out=np.zeros((256,256,4),np.float32)
    for name in ('south','east'):
        B=BX[name]; s,g=src(name,z)
        mx=((lon-B['W'])*KX/B['res']/g-0.5).astype(np.float32); my=((B['N']-lat)*KY/B['res']/g-0.5).astype(np.float32)
        MX,MY=np.meshgrid(mx,my); t=cv2.remap(s,MX,MY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0).astype(np.float32)
        sel=(lon[None,:]>=EB['W']) if name=='east' else (lon[None,:]<EB['W'])&(lat[:,None]<=SB['N'])
        sel=sel&(lon[None,:]>=SB['W'])&(lon[None,:]<=EB['E'])&(lat[:,None]>=EB['S'])&(lat[:,None]<=EB['N'])
        out[sel]=t[sel]
    return out
def wr(p,t):
    os.makedirs(os.path.dirname(OUT+p),exist_ok=True); Image.fromarray(np.clip(np.round(t),0,255).astype(np.uint8),'RGBA').save(OUT+p,quality=80,method=4)
cnt=dict(old=0,east=0,south=0,lost=0.0)
for z in range(15,21):
    n=2**z
    for X in range(int(tx(SB['W'],n)),int(tx(EB['E'],n))+1):
        for Y in range(int(ty(EB['N'],n)),int(ty(EB['S'],n))+1):
            W_=X/n*360-180; E_=(X+1)/n*360-180; N_=m.degrees(m.atan(m.sinh(m.pi*(1-2*Y/n)))); S_=m.degrees(m.atan(m.sinh(m.pi*(1-2*(Y+1)/n))))
            lon=W_+(np.arange(256)+0.5)/256*(E_-W_); py=Y+(np.arange(256)+0.5)/256; lat=np.degrees(np.arctan(np.sinh(np.pi*(1-2*py/n))))
            touches=W_<T['E'] and E_>T['W'] and S_<T['N'] and N_>T['S']
            if touches:
                if E_<=T['E'] and S_>=T['S']: continue                     # wholly inside the old box (or its west straddle): untouched
                p='uwtint/%d/%d/%d.webp'%(z,X,Y)
                t=np.asarray(Image.open(OUT+p).convert('RGBA'),np.float32).copy() if os.path.exists(OUT+p) else np.zeros((256,256,4),np.float32)
                ce=int(np.searchsorted(lon,T['E'])); re_=int(np.searchsorted(-lat,-T['S']))   # first col east of tex.E / first row south of tex.S
                for k in range(1,4):                                                         # edge pixels inside: solid value beside
                    c=ce-k
                    if 0<=c and ce-6>=0 and ce<=256:
                        ref=t[:,ce-6]; lo=t[:,c,3]<ref[:,3]; t[lo,c]=ref[lo]
                    r=re_-k
                    if 0<=r and re_-6>=0 and re_<=256:
                        ref=t[re_-6]; lo=t[r,:,3]<ref[:,3]; t[r,lo]=ref[lo]
                out=(lon[None,:]>T['E'])|(lat[:,None]<T['S'])
                e=ext(z,lon,lat); t[out]=e[out]
                wr(p,t); cnt['old']+=1
            elif E_<=T['W'] and N_>WB['S']:
                e=ext(z,lon,lat); cnt['lost']=max(cnt['lost'],float(e[...,3].max()))      # west_uwtint's tile: south part should be land
            else:
                own='east' if E_>T['E'] else 'south'
                e=ext(z,lon,lat)
                if e[...,3].max()>=1: wr('%s_uwtint/%d/%d/%d.webp'%(own,z,X,Y),e); cnt[own]+=1
print('tint partition: old straddle tiles rewritten %d, east_uwtint %d, south_uwtint %d; max tint alpha left out under west_uwtint tiles %.0f/255'%(cnt['old'],cnt['east'],cnt['south'],cnt['lost']))
