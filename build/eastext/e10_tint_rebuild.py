# Round 2 (owner, 22 Dec 2026): rebuild every LiDAR-driven layer on the corrected depth grid.
#  - tiles/uwtint: build/uwtint.py (T_uwtint.png, in the ctbmap scratch that holds T_land2.png) re-tiled z16-20 as tiler.py did
#  - west_uwtint: westext/s3b_sea.py's tint re-tiled as s4_tile.py does, then s21_uwseam.py (west partition)
#  - west_seabed: its tiles were reworked by later passes (loop reef), so it is NOT re-tiled: the change in s3b's sand colour
#    (new grid minus old grid) is added to the existing tiles instead
#  - tiles/seabed (old map) is tinted by depthfield.npy, the hand-drawn map's depth bands, not by the LiDAR: unchanged
# Then e5_sea.py east and e7_tint.py redo the east/south edges against the new old tint.
import os,sys,json,math as m,shutil,subprocess,numpy as np,cv2
from PIL import Image
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb east ext round2")
Image.MAX_IMAGE_PIXELS=None
REPO='C:/Users/stica/repos/ctb-map/'; TL=REPO+'tiles/'
CT='C:/Users/stica/AppData/Local/Temp/claude/s/229255366949/scratchpad/ctbmap/'
WX='C:/Users/stica/AppData/Local/Temp/claude/s/232770291421/scratchpad/westext/'
KX,KY=92505.2,110574.0
SAMPLES=[]   # z18 tiles across the old bay for the before/after measure
B=json.load(open(CT+'tex_bounds.json')); n=2**18
for lo,la in [(151.2925,-33.7965),(151.2950,-33.7975),(151.2965,-33.7990),(151.2985,-33.7965),(151.3000,-33.7985),(151.2940,-33.7995)]:
    SAMPLES.append((18,int((lo+180)/360*n),int((1-m.asinh(m.tan(m.radians(la)))/m.pi)/2*n)))
before={s:np.asarray(Image.open(TL+'uwtint/%d/%d/%d.webp'%s).convert('RGBA'),np.float32) for s in SAMPLES if os.path.exists(TL+'uwtint/%d/%d/%d.webp'%s)}
def run(cmd,cwd):
    r=subprocess.run(cmd,cwd=cwd,capture_output=True,text=True,env=dict(os.environ,OMO_LOCK_HELD='1')); print(r.stdout[-600:],r.stderr[-1500:],flush=True)
    if r.returncode: sys.exit('failed: %s'%cmd)
# ---- 1 old uwtint
if not os.path.exists(CT+'T_uwtint_oldgrid.png'): shutil.copy(CT+'T_uwtint.png',CT+'T_uwtint_oldgrid.png')
run(['python',REPO+'build/uwtint.py'],CT)
im=np.asarray(Image.open(CT+'T_uwtint.png').convert('RGBA')); Hp,Wp=im.shape[:2]; RES=B['res']
for z in range(16,21): shutil.rmtree(TL+'uwtint/%d'%z,ignore_errors=True)
cnt=0
for z in range(16,21):
    n=2**z; mpp=156543.03*m.cos(m.radians((B['N']+B['S'])/2))/n; f=max(1.0,mpp/RES)
    src=im if f<1.5 else cv2.resize(im,(int(Wp/f),int(Hp/f)),interpolation=cv2.INTER_AREA); g=(1 if f<1.5 else f)
    tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n
    for X in range(int(tx(B['W'])),int(tx(B['E']))+1):
        for Y in range(int(ty(B['N'])),int(ty(B['S']))+1):
            px=(X+(np.arange(256)+0.5)/256); py=(Y+(np.arange(256)+0.5)/256)
            lon=px/n*360-180; lat=np.degrees(np.arctan(np.sinh(np.pi*(1-2*py/n))))
            MX,MY=np.meshgrid(((lon-B['W'])*KX/RES/g-0.5).astype(np.float32),((B['N']-lat)*KY/RES/g-0.5).astype(np.float32))
            t=cv2.remap(src,MX,MY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            if t[...,3].max()==0: continue
            d=TL+'uwtint/%d/%d'%(z,X); os.makedirs(d,exist_ok=True); Image.fromarray(t).save('%s/%d.webp'%(d,Y),quality=80,method=4); cnt+=1
print('uwtint re-tiled',cnt,flush=True)
for s in SAMPLES:
    if s in before:
        a=before[s]; b=np.asarray(Image.open(TL+'uwtint/%d/%d/%d.webp'%s).convert('RGBA'),np.float32)
        # change as seen: tint composited over a mid seabed colour
        mid=np.array([110,150,150],np.float32)
        ca=mid*(1-a[...,3:]/255)+a[...,:3]*a[...,3:]/255; cb=mid*(1-b[...,3:]/255)+b[...,:3]*b[...,3:]/255
        print('tint change z%d/%d/%d: mean |d| %.1f, p95 %.1f grey levels; alpha mean |d| %.1f'%(*s,np.abs(ca-cb).mean(),np.percentile(np.abs(ca-cb).mean(2),95),np.abs(a[...,3]-b[...,3]).mean()))
# ---- 2 west strip
for f in ('T_seabed.png','T_uwtint.png'):
    if not os.path.exists(WX+f.replace('.png','_oldgrid.png')): shutil.copy(WX+f,WX+f.replace('.png','_oldgrid.png'))
run(['python','s3b_sea.py'],WX)
WB=json.load(open(WX+'strip_bounds.json')); RES=WB['res']
so=np.asarray(Image.open(WX+'T_seabed_oldgrid.png').convert('RGBA'),np.float32); sn=np.asarray(Image.open(WX+'T_seabed.png').convert('RGBA'),np.float32)
D=(sn[...,:3]-so[...,:3]); print('west seabed colour change: mean |d| %.1f max %.1f'%(np.abs(D).mean(),np.abs(D).max()),flush=True)
Hp,Wp=D.shape[:2]; cnt=0
DONE=WX+'west_seabed_regridded.done'      # the delta is added once only: a rerun would add it twice
for z in (range(16,21) if not os.path.exists(DONE) else []):
    zd=TL+'west_seabed/%d'%z
    if not os.path.isdir(zd): continue
    n=2**z; mpp=156543.03*m.cos(m.radians((WB['N']+WB['S'])/2))/n; f=max(1.0,mpp/RES)
    src=D if f<1.5 else cv2.resize(D,(int(Wp/f),int(Hp/f)),interpolation=cv2.INTER_AREA); g=(1 if f<1.5 else f)
    for xs in os.listdir(zd):
        X=int(xs)
        for fn in os.listdir(zd+'/'+xs):
            Y=int(fn[:-5]); p=zd+'/%s/%s'%(xs,fn)
            px=(X+(np.arange(256)+0.5)/256); py=(Y+(np.arange(256)+0.5)/256)
            lon=px/n*360-180; lat=np.degrees(np.arctan(np.sinh(np.pi*(1-2*py/n))))
            MX,MY=np.meshgrid(((lon-WB['W'])*KX/RES/g-0.5).astype(np.float32),((WB['N']-lat)*KY/RES/g-0.5).astype(np.float32))
            d=cv2.remap(src,MX,MY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            t=np.asarray(Image.open(p).convert('RGBA'),np.float32).copy(); t[...,:3]=np.clip(t[...,:3]+d,0,255)
            Image.fromarray(np.round(t).astype(np.uint8)).save(p,quality=80,method=4); cnt+=1
open(DONE,'w').write('22 Dec 2026'); print('west_seabed tiles adjusted',cnt,flush=True)
shutil.rmtree(TL+'west_uwtint',ignore_errors=True)
src=open(WX+'s4_tile.py').read()
src=src.replace("if not _o.environ.get('SKIP_PAINTED'): tile_layer(P,'painted')","pass")
src=src.replace("A=np.asarray(Image.open('T_seabed.png').convert('RGBA')).copy(); A[...,3]=(A[...,3]*fadeS[None,:]).astype(np.uint8); tile_layer(A,'seabed')","pass")
assert src.count('pass')>=2
cwd=os.getcwd(); os.chdir(WX); exec(compile(src,'s4_tile_uwonly','exec'),{'__name__':'s4'}); os.chdir(cwd)
run(['python','s21_uwseam.py'],WX)
print('ROUND2 TINT DONE')
