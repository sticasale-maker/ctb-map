# Owner, 20 Dec 2026 (55.png, "remove the reef"): the old map's grey-brown boulder wedge between the ramp and the start of
# the walk, east of its old west edge (151.29096, the hard vertical seam), goes from every layer at every zoom, refilled from
# the clean sandy seabed around it (smooth fill + texture borrowed from clean water to the north), sea side of the walk
# only: the walk band, the ramp and the forecourt are never touched. The strip's own half is reclassified in s18.
# Run after s19_walkpaint.py, before s21_uwedge.py (order: build/westext/rerun.sh).
import sys,os,math as m,shutil,numpy as np,cv2
from PIL import Image
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
import tilebk
from walkline import masks,WIDTH
REPO='C:/Users/stica/repos/ctb-map/'; TL=REPO+'tiles/'; BK=REPO+'build/westext/backup_old_tiles/'
# sea-side wedge, from the old edge (the old layers are black west of it, under the strip's opaque paint) to where the walk's sea side meets open water
LL=[(151.29093,-33.79912),(151.29112,-33.79912),(151.29122,-33.79925),(151.29124,-33.79945),(151.29093,-33.79965)]
FEATH=1.2   # m, soft edge
SHIFT=20.0  # m north: clean water to borrow ripples from
FILL=['painted','seabed','uwtint']   # the strip's own west_* tiles are rebuilt from s18's classes; only the old layers are refilled
CLEAR=['shore','fringe','kelp','boulders','deepreef','seagrass']
lo=[p[0] for p in LL]; la=[p[1] for p in LL]
cnt=0
for z in range(16,21):
    n=2**z; tx=lambda lon:(lon+180)/360*n*256; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n*256
    mpp=156543.03392*m.cos(m.radians(-33.799))/2**z
    mg=(SHIFT+8)/mpp
    gx0,gx1=int(min(map(tx,lo))-mg),int(max(map(tx,lo))+mg); gy0,gy1=int(ty(max(la))-mg-SHIFT/mpp),int(ty(min(la))+mg)
    X0,X1,Y0,Y1=gx0//256,gx1//256,gy0//256,gy1//256
    Wd,Hd=(X1-X0+1)*256,(Y1-Y0+1)*256
    P=np.array([[tx(a)-X0*256,ty(b)-Y0*256] for a,b in LL],np.float32)
    M=np.zeros((Hd,Wd),np.uint8); cv2.fillPoly(M,[np.round(P*8).astype(np.int32)],255,shift=3)
    lon2px=lambda lon:(np.asarray(lon)+180)/360*n*256-X0*256
    lat2px=lambda lat:(1-np.arcsinh(np.tan(np.radians(np.asarray(lat))))/np.pi)/2*n*256-Y0*256
    band,rim,dw,side=masks(lon2px,lat2px,(Hd,Wd),mpp)
    seaside=(side&(dw>WIDTH/2)).astype(np.float32)
    M[seaside<0.5]=0
    sh=int(round(SHIFT/mpp))
    MOS={}; HAVE={}
    for L in FILL+CLEAR+['west_seabed','west_painted']:   # west_* read only: clean-water weight, and the strip's look to match
        mos=np.zeros((Hd,Wd,4),np.float32); have=np.zeros((Y1-Y0+1,X1-X0+1),bool)
        for X in range(X0,X1+1):
            for Y in range(Y0,Y1+1):
                f=TL+'%s/%d/%d/%d.webp'%(L,z,X,Y)
                if os.path.exists(f): mos[(Y-Y0)*256:(Y-Y0+1)*256,(X-X0)*256:(X-X0+1)*256]=np.asarray(Image.open(f).convert('RGBA'),np.float32); have[Y-Y0,X-X0]=True
        MOS[L]=mos; HAVE[L]=have
    # clean-water weight: seabed water, no reef/shore drawn, well outside the spur
    wat=np.maximum(MOS['seabed'][...,3],MOS['west_seabed'][...,3])/255
    reef=np.max([MOS[c][...,3] for c in CLEAR],axis=0)/255
    dout=cv2.distanceTransform((M==0).astype(np.uint8),cv2.DIST_L2,5)*mpp
    Wt=((wat>0.85)&(reef<0.1)&(dout>1.5)).astype(np.float32)
    xo=tx(151.29096139088202+2.0/92505.2)-X0*256; Wt[:,:max(0,int(np.ceil(xo)))]=0   # old layers are black west of their edge: sample east of it only
    din=cv2.distanceTransform((M>0).astype(np.uint8),cv2.DIST_L2,5)*mpp
    Ms=np.clip((din+0.5)/2.0,0,1)*(M>0)   # 2 m ramp inside the polygon
    Ms=cv2.GaussianBlur(Ms,(0,0),max(0.6,0.5/mpp))*seaside   # never over the walk band
    sx,sy=max(1.0/mpp,1.0),max(12.0/mpp,1.5)   # E-W fades stay put: smooth mostly north-south
    for L in FILL+CLEAR:
        mos=MOS[L]; have=HAVE[L]
        if not have.any(): continue
        if L in CLEAR:
            if (mos[...,3]*(Ms>0.004)).max()<1: continue
            out=mos.copy(); out[...,3]=mos[...,3]*(1-Ms)
        else:
            A=mos[...,3:]/255; pm=np.dstack([mos[...,:3]*A,A*255])
            bx,by=sx,sy
            Wl=Wt
            if L=='painted':   # the paint under the shallows: sample it along the wall east of the wedge, not offshore
                Wl=((Ms<0.004)&(seaside>0.5)&(dw<WIDTH/2+6)&(dw>WIDTH/2+0.6)).astype(np.float32); Wl[:,:max(0,int(np.ceil(xo)))]=0
            for k in range(10):   # widen until the hole is covered
                den=cv2.GaussianBlur(Wl,(0,0),sigmaX=bx,sigmaY=by)
                low=cv2.GaussianBlur(pm*Wl[...,None],(0,0),sigmaX=bx,sigmaY=by)/np.maximum(den,1e-4)[...,None]
                if (den[M>0]>1e-3).all(): break
                bx*=1.6; by*=1.3
            hp=pm-cv2.GaussianBlur(pm,(0,0),max(1.5/mpp,1.0))
            hps=np.zeros_like(hp); okw=np.zeros((Hd,Wd),np.float32)
            if sh>0 and L!='painted': hps[sh:]=hp[:-sh]; okw[sh:]=Wt[:-sh]
            fill=low+hps*okw[...,None]
            w_=Ms[...,None]; pmo=pm*(1-w_)+fill*w_
            a=np.clip(pmo[...,3:],0,255); out=np.dstack([pmo[...,:3]/np.maximum(a/255,1e-3),a])
            if L=='painted':
                # under the strip's fading paint, carry the strip's own (sand/shallows) colour on, so the old edge cannot show
                wp=MOS['west_painted']; wa=wp[...,3:]/255; ww=np.clip(wa*4,0,1)*Ms[...,None]
                out[...,:3]=out[...,:3]*(1-ww)+wp[...,:3]*ww; out[...,3]=255
            if L=='seabed':
                # the old seabed's own short fade at the wall (~2 m), topped up against the strip's own seabed so the two never stack
                tgt=np.clip((dw-WIDTH/2-0.3)/2.0,0,1)
                aw=MOS['west_seabed'][...,3]/255
                top=np.clip((tgt-aw)/np.maximum(1-aw,0.05),0,1)
                out[...,3]=out[...,3]*(1-Ms)+255*top*Ms
        for X in range(X0,X1+1):
            for Y in range(Y0,Y1+1):
                sl=(slice((Y-Y0)*256,(Y-Y0+1)*256),slice((X-X0)*256,(X-X0+1)*256))
                if Ms[sl].max()<=0.004: continue
                t=out[sl]; p='%s/%d/%d/%d.webp'%(L,z,X,Y)
                if not have[Y-Y0,X-X0] and t[...,3].max()<1: continue
                tilebk.touch(p)
                os.makedirs(os.path.dirname(TL+p),exist_ok=True)
                img=Image.fromarray(np.clip(t,0,255).astype(np.uint8),'RGBA')
                (img.convert('RGB') if L=='painted' else img).save(TL+p,quality=80,method=4); cnt+=1
print('corner tiles written',cnt)
