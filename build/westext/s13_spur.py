# Owner, 20 Dec 2026: the small tan rock spur NW of the shelf, west end of the red loop, is an artifact.
# Remove the finger, its pale halo and its blue-green glow from every layer at every zoom, refilling with the
# surrounding seabed (smooth fill + texture borrowed from clean water to the north). Run AFTER s4_tile.py and s12_loop2.py.
import sys,os,math as m,shutil,numpy as np,cv2
from PIL import Image
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
import tilebk
print('restored',tilebk.restore())
REPO='C:/Users/stica/repos/ctb-map/'; TL=REPO+'tiles/'; BK=REPO+'build/westext/backup_old_tiles/'
# polygon drawn on the z20 close-up frame W,E,N,S = 151.2909,151.2916,-33.79875,-33.79915 (640x450)
FW,FE,FN,FS=151.2909,151.2916,-33.79875,-33.79915
POLY=[(95,215),(150,160),(290,128),(405,135),(455,175),(492,212),(514,228),(514,292),(488,318),(470,372),(410,410),(300,425),(180,415),(110,370),(85,290)]
LL=[(FW+x/640*(FE-FW),FN-y/450*(FN-FS)) for x,y in POLY]
FEATH=1.2   # m, soft edge
SHIFT=34.0  # m north: clean water to borrow ripples from
FILL=['painted','west_painted','seabed','west_seabed','uwtint','west_uwtint']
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
    sh=int(round(SHIFT/mpp))
    MOS={}; HAVE={}
    for L in FILL+CLEAR:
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
    din=cv2.distanceTransform((M>0).astype(np.uint8),cv2.DIST_L2,5)*mpp
    Ms=np.clip((din+0.5)/2.0,0,1)*(M>0)   # 2 m ramp inside the polygon
    Ms=cv2.GaussianBlur(Ms,(0,0),max(0.6,0.5/mpp))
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
            for k in range(6):   # widen until the hole is covered
                den=cv2.GaussianBlur(Wt,(0,0),sigmaX=bx,sigmaY=by)
                low=cv2.GaussianBlur(pm*Wt[...,None],(0,0),sigmaX=bx,sigmaY=by)/np.maximum(den,1e-4)[...,None]
                if (den[M>0]>1e-3).all(): break
                bx*=1.6; by*=1.3
            hp=pm-cv2.GaussianBlur(pm,(0,0),max(1.5/mpp,1.0))
            hps=np.zeros_like(hp); okw=np.zeros((Hd,Wd),np.float32)
            if sh>0: hps[sh:]=hp[:-sh]; okw[sh:]=Wt[:-sh]
            fill=low+hps*okw[...,None]
            w_=Ms[...,None]; pmo=pm*(1-w_)+fill*w_
            a=np.clip(pmo[...,3:],0,255); out=np.dstack([pmo[...,:3]/np.maximum(a/255,1e-3),a])
            if L=='painted': out[...,3]=255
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
print('spur tiles written',cnt)
