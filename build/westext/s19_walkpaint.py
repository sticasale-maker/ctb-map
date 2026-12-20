# Owner, 20 Dec 2026: paint Marine Parade's walk at ONE width along walkline.centreline() in the base layers
# (painted, west_painted), every zoom: grey fill + a darker wall line on the sea side, anti-aliased. Leftover pieces
# of the old grey band outside the new band are refilled from the land around them. Run last.
import sys,os,math as m,numpy as np,cv2
from PIL import Image
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
import tilebk
from walkline import centreline,WIDTH,RIM
TL=tilebk.TL; KX,KY=92505.2,110574.0
FILL=np.array([123,120,110],np.float32); WALL=np.array([96,93,85],np.float32)
C,_=centreline()
Wb,Eb,Nb,Sb,wb,hb=[float(v) for v in open('box52.txt').read().split()]; wb,hb=int(wb),int(hb)
old=np.load('walk_band_old.npy').astype(np.uint8)
LO,HI=C[:,0].min()-4/KX,C[:,0].max()+4/KX; NA,SA=C[:,1].max()+4/KY,C[:,1].min()-4/KY
cnt=0
for z in range(16,21):
    n=2**z; mpp=156543.03392*m.cos(m.radians(-33.799))/2**z
    tx=lambda lon:(lon+180)/360*n*256; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n*256
    X0,X1,Y0,Y1=int(tx(LO))//256,int(tx(HI))//256,int(ty(NA))//256,int(ty(SA))//256
    Wd,Hd=(X1-X0+1)*256,(Y1-Y0+1)*256
    P=np.c_[np.array([tx(a) for a in C[:,0]])-X0*256,np.array([ty(b) for b in C[:,1]])-Y0*256].astype(np.float32)
    ss=4   # supersampled distance for anti-aliasing
    line=np.zeros((Hd*ss,Wd*ss),np.uint8); cv2.polylines(line,[np.round(P*ss*8).astype(np.int32)],False,1,1,shift=3)
    d=cv2.distanceTransform(1-line,cv2.DIST_L2,5)*(mpp/ss)
    sidep=np.zeros_like(line); poly=np.vstack([P*ss,[P[-1][0]*ss,-1e5],[P[0][0]*ss,-1e5]]).astype(np.int32); cv2.fillPoly(sidep,[poly],1)
    from walkline import APRON_LON,APRON_LAT
    gxs=(X0*256+(np.arange(Wd*ss)+0.5)/ss); gys=(Y0*256+(np.arange(Hd*ss)+0.5)/ss)
    lons=gxs/(n*256)*360-180; lats=np.degrees(np.arctan(np.sinh(np.pi*(1-2*gys/(n*256)))))
    apr=(lons[None,:]<APRON_LON)&(lats[:,None]<APRON_LAT)
    d=np.where(apr,1e3,d)
    bandA=cv2.resize((d<=WIDTH/2).astype(np.float32),(Wd,Hd),interpolation=cv2.INTER_AREA)
    rimA=cv2.resize(((d<=WIDTH/2)&(d>=WIDTH/2-RIM)&(sidep>0)).astype(np.float32),(Wd,Hd),interpolation=cv2.INTER_AREA)
    # old grey band leftovers (box52 grid) on this mosaic
    gx=X0*256+np.arange(Wd)+0.5; gy=Y0*256+np.arange(Hd)+0.5
    LON=gx/(n*256)*360-180; LAT=np.degrees(np.arctan(np.sinh(np.pi*(1-2*gy/(n*256)))))
    MX,MY=np.meshgrid(((LON-Wb)/(Eb-Wb)*wb-0.5).astype(np.float32),((Nb-LAT)/(Nb-Sb)*hb-0.5).astype(np.float32))
    oldm=cv2.remap(old.astype(np.float32),MX,MY,cv2.INTER_LINEAR,borderValue=0)
    oldm=oldm*(MX<1085)   # the old band east of the rebuilt stretch (the bend round the point) stays as it is
    left=cv2.dilate(((oldm>0.3)&(bandA<0.5)).astype(np.uint8),np.ones((5,5),np.uint8))|cv2.dilate((bandA>0.02).astype(np.uint8),np.ones((5,5),np.uint8))&cv2.dilate((oldm>0.3).astype(np.uint8),np.ones((9,9),np.uint8))   # old band + rim leftovers, and the new band, so the fill only borrows from land around
    for Lr in ('painted','west_painted'):
        mos=np.zeros((Hd,Wd,4),np.float32); have=np.zeros((Y1-Y0+1,X1-X0+1),bool)
        for X in range(X0,X1+1):
            for Y in range(Y0,Y1+1):
                f=TL+'%s/%d/%d/%d.webp'%(Lr,z,X,Y)
                if os.path.exists(f): mos[(Y-Y0)*256:(Y-Y0+1)*256,(X-X0)*256:(X-X0+1)*256]=np.asarray(Image.open(f).convert('RGBA'),np.float32); have[Y-Y0,X-X0]=True
        if not have.any(): continue
        out=mos.copy()
        if Lr=='painted' and left.any():
            rgb=np.clip(out[...,:3],0,255).astype(np.uint8)
            out[...,:3]=cv2.inpaint(rgb,left*255,max(2,int(1.0/mpp)),cv2.INAPINT_TELEA if False else cv2.INPAINT_TELEA).astype(np.float32)
        col=FILL[None,None,:]*(1-rimA[...,None])+WALL[None,None,:]*rimA[...,None]
        a=bandA[...,None]
        if Lr=='painted':
            out[...,:3]=out[...,:3]*(1-a)+col*a; out[...,3]=255
        else:
            oa=out[...,3:]/255; na=a+oa*(1-a)
            out[...,:3]=(col*a+out[...,:3]*oa*(1-a))/np.maximum(na,1e-4); out[...,3:]=na*255
        for X in range(X0,X1+1):
            for Y in range(Y0,Y1+1):
                sl=(slice((Y-Y0)*256,(Y-Y0+1)*256),slice((X-X0)*256,(X-X0+1)*256))
                if not have[Y-Y0,X-X0]: continue
                if np.abs(out[sl]-mos[sl]).max()<1: continue
                p='%s/%d/%d/%d.webp'%(Lr,z,X,Y); tilebk.touch(p)
                img=Image.fromarray(np.clip(out[sl],0,255).astype(np.uint8),'RGBA')
                (img.convert('RGB') if Lr=='painted' else img).save(TL+p,quality=80,method=4); cnt+=1
    print('z',z)
print('walk tiles written',cnt)
