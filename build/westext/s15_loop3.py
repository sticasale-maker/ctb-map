# Loop pass 3 (owner, 20 Dec 2026): inside the owner's loop (52.webp, aligned to the NSW aerial) the bottom comes from the
# satellite only: dense reef (house-style shore texture), sand, boulders along the wall and isolated rocks. The coastline is
# the sea edge of the Marine Parade walk (walk + 0.5 m is never written); the walk's missing middle in the old tiles is
# repainted at the same width. Fade only at the loop line (4 m). Run after s13_spur.py (which restores the tiles first).
import sys,os,json,math as m,numpy as np,cv2
from PIL import Image
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
import tilebk
from walkgeom import walk
from s15_cls import classes
TL=tilebk.TL; KX,KY=92505.2,110574.0
Wb,Eb,Nb,Sb,wb,hb=[float(v) for v in open('box52.txt').read().split()]; wb,hb=int(wb),int(hb)
cls,ins,sea=classes(); full,gap,_=walk(hb,wb)
R=0.1  # m per box px
L=np.load('loop52_px.npy')
sd=np.where(ins>0,cv2.distanceTransform(ins,cv2.DIST_L2,5),-cv2.distanceTransform(1-ins,cv2.DIST_L2,5))*R
F=np.clip(sd/4.0,0,1).astype(np.float32)
Fl=np.clip((F-0.4)/0.2,0,1).astype(np.float32)                      # land/water switch: one clean line mid-feather
seaS=np.clip(cv2.distanceTransform(sea.astype(np.uint8),cv2.DIST_L2,5)*R/0.3,0,1).astype(np.float32)   # 0.3 m coast edge
reef=(cls==1).astype(np.uint8)
rd=np.where(reef>0,cv2.distanceTransform(reef,cv2.DIST_L2,5),-cv2.distanceTransform(1-reef,cv2.DIST_L2,5))*R
reefA=np.clip(0.5+rd/1.5,0,1).astype(np.float32)                    # 1.5 m soft edge, solid inside
bo=(cls==2).astype(np.uint8)
bd=np.where(bo>0,cv2.distanceTransform(bo,cv2.DIST_L2,5),-cv2.distanceTransform(1-bo,cv2.DIST_L2,5))*R
bouA=np.clip(0.5+bd/0.3,0,1).astype(np.float32)*(1-reefA)
gapA=gap.astype(np.float32)
# walk colours from the old band (core and edge)
P=np.load('box52_painted.npy').astype(np.float32); band=np.load('walk_band.npy')
core=cv2.erode(band,np.ones((7,7),np.uint8))>0; edge=(band>0)&~cv2.erode(band,np.ones((3,3),np.uint8)).astype(bool)
xs=np.arange(wb)[None,:]; ends=((xs>=430)&(xs<=508))|((xs>=797)&(xs<=880))
WCORE=np.median(P[core&ends],0); WEDGE=WCORE*0.8; print('walk core',WCORE,'edge',WEDGE)   # grey band beside the gap
gcore=cv2.erode(gap,np.ones((5,5),np.uint8)).astype(np.float32)
# swatches: dense reef = the densest existing shore tile east of the loop, stacked on itself to close its sand holes
def rt(p): return np.asarray(Image.open(TL+p).convert('RGBA')).astype(np.float32)
def dense(sw):
    acc=np.zeros_like(sw)
    for t_ in (np.rot90(sw,2),np.rot90(sw,1),sw[::-1],sw):
        a=t_[...,3:]/255; acc[...,:3]=t_[...,:3]*a+acc[...,:3]*(1-a); acc[...,3:]=a*255+acc[...,3:]*(1-a)
    acc[...,:3]=acc[...,:3]/np.maximum(acc[...,3:]/255,1e-3); return acc
def mirror(t): return np.vstack([np.hstack([t,t[:,::-1]]),np.hstack([t[::-1],t[::-1,::-1]])])
T4=[dense(rt('shore/20/%s.webp'%q)) for q in ('964960/628998','964959/628998','964958/628997','964959/628997')]
SW={'shore':mirror(np.vstack([np.hstack(T4[:2]),np.hstack(T4[2:])]))}
b=rt('boulders/20/964970/628997.webp'); mu=b[...,:3].reshape(-1,3).mean(0); sdv=b[...,:3].reshape(-1,3).std(0)
b[...,:3]=((b[...,:3]-mu)/sdv*np.array([22,20,18])+np.array([132,120,104])).clip(0,255)   # grey-brown, as the corner boulders
SW['boulders']=mirror(b)
PY={k:{s_:(v if s_==1 else cv2.resize(v,(v.shape[1]//s_,v.shape[0]//s_),interpolation=cv2.INTER_AREA)) for s_ in (1,2,4,8,16)} for k,v in SW.items()}
print('shore swatch cover',(SW['shore'][...,3]>200).mean().round(2))
FILL=['painted','west_painted','seabed','west_seabed','uwtint','west_uwtint']
CLEAR=['shore','fringe','kelp','boulders','deepreef','seagrass']
LL=[(Wb+x/wb*(Eb-Wb),Nb-y/hb*(Nb-Sb)) for x,y in L]
lo=[p[0] for p in LL]; la=[p[1] for p in LL]
H_LOOP=(max(la)-min(la))*KY
cnt=0
for z in range(16,21):
    n=2**z; tx=lambda lon:(lon+180)/360*n*256; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n*256
    mpp=156543.03392*m.cos(m.radians(-33.799))/2**z; s=2**(20-z)
    SH=H_LOOP+10; mg=8/mpp
    gx0,gx1=int(tx(min(lo))-mg),int(tx(max(lo))+mg); gy0,gy1=int(ty(max(la))-mg-SH/mpp),int(ty(min(la))+mg)
    X0,X1,Y0,Y1=gx0//256,gx1//256,gy0//256,gy1//256; Wd,Hd=(X1-X0+1)*256,(Y1-Y0+1)*256
    gx=(X0*256+np.arange(Wd)+0.5); gy=(Y0*256+np.arange(Hd)+0.5)
    LON=gx/(n*256)*360-180; LAT=np.degrees(np.arctan(np.sinh(np.pi*(1-2*gy/(n*256)))))
    mx_=((LON-Wb)/(Eb-Wb)*wb-0.5).astype(np.float32); my_=((Nb-LAT)/(Nb-Sb)*hb-0.5).astype(np.float32)
    MX,MY=np.meshgrid(mx_,my_)
    def smp(a,bv=0): return cv2.remap(a,MX,MY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=bv)
    f=smp(F); fl=smp(Fl); bandm=smp(band.astype(np.float32)); ss=smp(seaS); rA=smp(reefA); bA=smp(bouA); gA=smp(gapA); gC=smp(gcore)
    insm=smp(ins.astype(np.float32))
    MOS={}; HAVE={}
    for Lr in FILL+CLEAR:
        mos=np.zeros((Hd,Wd,4),np.float32); have=np.zeros((Y1-Y0+1,X1-X0+1),bool)
        for X in range(X0,X1+1):
            for Y in range(Y0,Y1+1):
                fp=TL+'%s/%d/%d/%d.webp'%(Lr,z,X,Y)
                if os.path.exists(fp): mos[(Y-Y0)*256:(Y-Y0+1)*256,(X-X0)*256:(X-X0+1)*256]=np.asarray(Image.open(fp).convert('RGBA'),np.float32); have[Y-Y0,X-X0]=True
        MOS[Lr]=mos; HAVE[Lr]=have
    wat=np.maximum(MOS['seabed'][...,3],MOS['west_seabed'][...,3])/255
    rf=np.max([MOS[c][...,3] for c in CLEAR],axis=0)/255
    # clean water outside the loop (box grid says outside; beyond the box counts as outside)
    outside=(insm<0.01)
    dl=cv2.distanceTransform(outside.astype(np.uint8),cv2.DIST_L2,5)*mpp
    Wt=((wat>0.85)&(rf<0.1)&(dl>1.0)).astype(np.float32)
    sh=int(round(SH/mpp))
    for Lr in FILL+CLEAR:
        mos=MOS[Lr]; have=HAVE[Lr]
        hard=Lr in ('painted','west_painted','seabed','west_seabed')
        Fw=(fl if hard else f)*ss
        fR=np.where(wat<0.5,fl,f)   # fade 4 m where the old map is water outside the loop; a clean line where it is land (platform)
        if Lr in CLEAR:
            out=mos.copy(); out[...,3]=mos[...,3]*(1-fR*ss)
            if Lr in SW:
                q=PY[Lr][s].shape[0]; tex=PY[Lr][s][np.ix_((Y0*256+np.arange(Hd))%q,(X0*256+np.arange(Wd))%q)]
                na=(tex[...,3]/255)*(0*rA if Lr=='shore' else bA)*fR*ss   # reef itself is drawn by s17_reef.py (loop + zone, one texture)
                oa=out[...,3:]/255; a=na[...,None]+oa*(1-na[...,None])
                out[...,:3]=(tex[...,:3]*na[...,None]+out[...,:3]*oa*(1-na[...,None]))/np.maximum(a,1e-4); out[...,3:]=a*255
        else:
            A=mos[...,3:]/255; pm=np.dstack([mos[...,:3]*A,A*255])
            bx,by=max(1.5/mpp,1.0),max(25.0/mpp,1.5)
            for k in range(6):
                den=cv2.GaussianBlur(Wt,(0,0),sigmaX=bx,sigmaY=by)
                low=cv2.GaussianBlur(pm*Wt[...,None],(0,0),sigmaX=bx,sigmaY=by)/np.maximum(den,1e-4)[...,None]
                if (den[insm>0.5]>1e-3).all(): break
                bx*=1.8; by*=1.3
            fill=low
            if Lr in ('seabed','west_seabed','painted','west_painted'):
                hp=pm-cv2.GaussianBlur(pm,(0,0),max(1.5/mpp,1.0)); hps=np.zeros_like(hp); okw=np.zeros((Hd,Wd),np.float32)
                if 0<sh<Hd: hps[sh:]=hp[:-sh]; okw[sh:]=Wt[:-sh]
                fill=low+hps*okw[...,None]
            w_=Fw[...,None]; pmo=pm*(1-w_)+fill*w_
            a=np.clip(pmo[...,3:],0,255); out=np.dstack([pmo[...,:3]/np.maximum(a/255,1e-3),a])
            if Lr=='painted':
                out[...,3]=255
                wc=np.where(((gC>0.5)|(bandm>0.5))[...,None],WCORE,WEDGE)   # 1 px darker rim, like the band's own edge
                out[...,:3]=out[...,:3]*(1-gA[...,None])+wc*gA[...,None]
        for X in range(X0,X1+1):
            for Y in range(Y0,Y1+1):
                sl=(slice((Y-Y0)*256,(Y-Y0+1)*256),slice((X-X0)*256,(X-X0+1)*256))
                touched=max(Fw[sl].max(), fR[sl].max()*ss[sl].max() if Lr in CLEAR else 0, gA[sl].max() if Lr=='painted' else 0)
                if touched<=0.004: continue
                t=out[sl]; p='%s/%d/%d/%d.webp'%(Lr,z,X,Y)
                if not have[Y-Y0,X-X0] and t[...,3].max()<1: continue
                if have[Y-Y0,X-X0] and np.abs(t-mos[sl]).max()<1: continue
                tilebk.touch(p); os.makedirs(os.path.dirname(TL+p),exist_ok=True)
                img=Image.fromarray(np.clip(t,0,255).astype(np.uint8),'RGBA')
                (img.convert('RGB') if Lr=='painted' else img).save(TL+p,quality=80,method=4); cnt+=1
    print('z',z,'done')
print('loop3 tiles written',cnt)
