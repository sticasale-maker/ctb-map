# round 4 (22 Dec 2026): move the old map's coast on the east side of the Shelly headland to the aerial waterline.
# The old map drew land 30-40 m into the surf there. On the 'fix' grid (old grid, r4_setup.py):
#   freed = aerial sea (r4_water.py) where the old map drew land; Z = the old seabed's shore fade next to it.
#   seabed, uwtint: crossfade to the fix box's sand-by-depth + SEED reef (e5/e9/e6 'fix'), smooth 4 m feather;
#   kelp/shore/boulders/fringe/deepreef/seagrass: cut over the same area with a ragged stone-picked edge;
#   painted: stylised aerial (T_painted.jpg) seaward of the new coast, so the seabed's 1-7 m shore fade shows a thin
#   whitewater line as along the rest of the drawn coast; a 1.5-3.5 m tan rock edge on the land side.
# Old tiles are backed up once to r4/backup and always patched from there (rerunnable).
import sys,json,math as m,numpy as np,cv2,os,shutil
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb east ext")
from reeftex import _noise
Image.MAX_IMAGE_PIXELS=None
import importlib.util
spec=importlib.util.spec_from_file_location('e6',os.path.join(os.path.dirname(os.path.abspath(__file__)),'e6_tile.py'))
src=open('e6_tile.py').read().split("for nm in sys.argv[1:]: run(nm)")[0]; E6={}; exec(compile(src,'e6_tile.py','exec'),E6)
tiles_of=E6['tiles_of']
REPO='C:/Users/stica/repos/ctb-map/tiles/'; BK='r4/backup/'; FT='r4/tiles/'
C='C:/Users/stica/AppData/Local/Temp/claude/s/229255366949/scratchpad/ctbmap/'
FB=json.load(open('fix_bounds.json')); RES=0.2; KX,KY=92505.2,110574.0; x0,y0=FB['x0'],FB['y0']
sea=~np.load('fix_land.npy'); Hp,Wp=sea.shape; y1,x1=y0+Hp,x0+Wp
crop=lambda f:np.asarray(Image.open(C+f))[y0:y1,x0:x1]
oland=crop('T_land2.png')[...,3].astype(np.float32)/255
osa=crop('T_seabed.png')[...,3].astype(np.float32)/255
freed=sea&(oland>0.25)
freed=nd.binary_opening(freed,iterations=2)
dfr=nd.distance_transform_edt(~freed)*RES
Z=sea&(osa<0.98)&(dfr<12)
W0=freed|Z
dW=nd.distance_transform_edt(~W0)*RES
Ws=np.clip(1-dW/4.0,0,1)*sea
# taper at the fix box's west and north edges (10 m), so nothing stops on a straight line there
tx_=np.clip(np.arange(Wp)/50.0,0,1); ty_=np.clip(np.arange(Hp)/50.0,0,1)
Ws=(Ws*tx_[None,:]*ty_[:,None]).astype(np.float32)
Wsh=(np.clip(1-dW/14.0,0,1)*sea*tx_[None,:]*ty_[:,None]).astype(np.float32)     # shore strip: cut 14 m further out, ragged
# painted: seaward of the new coast near the change -> stylised aerial; land side rock edge
near=(nd.distance_transform_edt(~(Ws>0))*RES)<15
dl=nd.distance_transform_edt(~sea)*RES          # land px: distance to the sea
gy,gx=np.mgrid[0:Hp,0:Wp]; LONg=FB['W']+(gx+0.5)*RES/KX; LATg=FB['N']-(gy+0.5)*RES/KY
n20=2**20*256; GX=(LONg+180)/360*n20; GY=(1-np.arcsinh(np.tan(np.radians(LATg)))/np.pi)/2*n20
nzr=0.6*_noise(GX,GY,201,30.0)+0.4*_noise(GX,GY,202,8.0)
rockw=1.5+2.0*nzr
rock=(~sea)&(dl<=rockw)&near
rockA=cv2.GaussianBlur((rock).astype(np.float32),(0,0),1.5)*near*(~sea)
P0=crop('T_paintedA2.png')[...,:3].astype(np.float32); PA=crop('T_painted.jpg').astype(np.float32)
L2=crop('T_land2.png').astype(np.float32)
tanm=(L2[...,3]>250)&(L2[...,0]>L2[...,2]+50)&(L2[...,0]>150)&(L2[...,1]>110)
tan=np.median(L2[...,:3][tanm],0); print('tan rock colour',tan,'from px',tanm.sum())
A=np.load('r4/tex_aerial.npy')[y0:y1,x0:x1].astype(np.float32); lum=A.mean(2); hp=lum-cv2.GaussianBlur(lum,(0,0),6)
rockc=np.clip(tan[None,None,:]*(1+np.clip(hp,-60,60)[...,None]/160.0),0,255)
fw=cv2.GaussianBlur((sea&near).astype(np.float32),(0,0),0.6/RES)*(sea|(dl<1.0))     # 0.6 m soft coast in the base
fw=np.clip(fw*2,0,1)*tx_[None,:]*ty_[:,None]
Pn=P0*(1-fw[...,None])+PA*fw[...,None]
ra=(rockA*tx_[None,:]*ty_[:,None])[...,None]*0.9
Pn=Pn*(1-ra)+rockc*ra
Wp_=np.clip(np.maximum(fw,ra[...,0]/0.9),0,1)        # painted weight: where Pn differs from P0
Pn=Pn.astype(np.uint8)
Image.fromarray(Pn).save('r4/fix_painted_new.png'); np.save('r4/Ws.npy',Ws); np.save('r4/Wp.npy',Wp_.astype(np.float32))
print('freed m2 %.0f, seabed-patch m2 %.0f, painted-patch m2 %.0f'%(freed.sum()*0.04,(Ws>0).sum()*0.04,(Wp_>0.01).sum()*0.04))
def rd(base,L,z,X,Y,mode):
    for b in (BK,REPO):
        p=b+'%s/%d/%d/%d.webp'%(L,z,X,Y)
        if os.path.exists(p): return np.asarray(Image.open(p).convert(mode),np.float32)
    return None
def backup(L,z,X,Y):
    p=REPO+'%s/%d/%d/%d.webp'%(L,z,X,Y); b=BK+'%s/%d/%d/%d.webp'%(L,z,X,Y)
    if os.path.exists(p) and not os.path.exists(b): os.makedirs(os.path.dirname(b),exist_ok=True); shutil.copy2(p,b)
def save(L,z,X,Y,t,mode):
    backup(L,z,X,Y); d=REPO+'%s/%d/%d'%(L,z,X); os.makedirs(d,exist_ok=True)
    Image.fromarray(np.clip(np.round(t),0,255).astype(np.uint8),mode).save('%s/%d.webp'%(d,Y),quality=80,method=4)
def over(a,b,w):
    """crossfade premultiplied RGBA a->b by w (HxW)"""
    w=w[...,None]; aa=a[...,3:]/255; ba=b[...,3:]/255
    al=aa*(1-w)+ba*w; rgb=(a[...,:3]*aa*(1-w)+b[...,:3]*ba*w)/np.maximum(al,1e-4)
    return np.concatenate([rgb,al*255],-1)
TINT=np.asarray(Image.open('fix_tint.png').convert('RGBA'))
OLDREEF=['kelp','shore','deepreef','boulders','fringe','seagrass']
cnt={}
for z in range(16,21):
    sc=2**(20-z)
    for (X,Y,w,lon,lat),(_,_,wsh,_,_),(_,_,wp,_,_),(_,_,tint,_,_),(_,_,pn,_,_) in zip(tiles_of(FB,Ws,z),tiles_of(FB,Wsh,z),tiles_of(FB,Wp_.astype(np.float32),z),tiles_of(FB,TINT,z),tiles_of(FB,Pn,z)):
        inb=((lon>=FB['W'])&(lon<=FB['E']))[None,:]&((lat<=FB['N'])&(lat>=FB['S']))[:,None]
        w=w*inb; wp=wp*inb; wsh=wsh*inb
        if max(w.max(),wsh.max())>0.002:
            GXt,GYt=np.meshgrid((X*256+np.arange(256)+0.5)*sc,(Y*256+np.arange(256)+0.5)*sc)
            nz=0.6*_noise(GXt,GYt,211,24.0)+0.4*_noise(GXt,GYt,212,8.0)
            wr=np.clip((w-0.15-0.7*nz)/0.15,0,1)*(w>0)          # ragged: whole stones of the old reef go or stay
            wr=np.maximum(wr,(w>0.98).astype(np.float32))
            fp=FT+'fix_seabed/%d/%d/%d.webp'%(z,X,Y); fx=np.asarray(Image.open(fp).convert('RGBA'),np.float32) if os.path.exists(fp) else None
            if fx is not None:
                old=rd(None,'seabed',z,X,Y,'RGBA'); old=np.zeros((256,256,4),np.float32) if old is None else old
                save('seabed',z,X,Y,over(old,fx,np.maximum(w,wsh)),'RGBA')   # under the cut shore strip too; cnt['seabed']=cnt.get('seabed',0)+1
            old=rd(None,'uwtint',z,X,Y,'RGBA'); old=np.zeros((256,256,4),np.float32) if old is None else old
            save('uwtint',z,X,Y,over(old,tint.astype(np.float32),w),'RGBA'); cnt['uwtint']=cnt.get('uwtint',0)+1
            for L in OLDREEF:
                old=rd(None,L,z,X,Y,'RGBA')
                if L=='shore' and old is not None:      # the old shore strip ran along the old coast: its landward edge (a dark rim) is now mid-water
                    ww=wsh; wq=np.clip((ww-0.15-0.7*nz)/0.15,0,1)*(ww>0); old[...,3]*=(1-np.maximum(wq,wr)); save(L,z,X,Y,old,'RGBA'); cnt[L]=cnt.get(L,0)+1; continue
                if old is None or old[...,3].max()==0: continue
                old[...,3]*=(1-wr); save(L,z,X,Y,old,'RGBA'); cnt[L]=cnt.get(L,0)+1
        if wp.max()>0.002:
            old=rd(None,'painted',z,X,Y,'RGB')
            if old is None: continue
            cnt['painted']=cnt.get('painted',0)+1; pn=pn.astype(np.float32)
            save('painted',z,X,Y,old*(1-wp[...,None])+pn*wp[...,None],'RGB')
    print('z',z,cnt,flush=True)
