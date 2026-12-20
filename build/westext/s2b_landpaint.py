import json,math as m,numpy as np,cv2,sys
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
Image.MAX_IMAGE_PIXELS=None
B=json.load(open('strip_bounds.json')); RES=B['res']
K=np.load('land_classes_v2.npy'); A=np.load('land_aerial.npy').astype(np.float32); Hp,Wp=K.shape
LAND=(K>0)&(K!=11)
dw=(nd.distance_transform_edt(K>0)*RES).astype(np.float32)
def noise(scale_m,oct=4,seed=0):
    r=np.random.default_rng(seed); out=np.zeros((Hp,Wp),np.float32); amp=1; tot=0; s=scale_m/RES
    for o in range(oct):
        ss=max(2,int(s/(2**o))); h,w=Hp//ss+3,Wp//ss+3
        out+=amp*cv2.resize(r.random((h,w)).astype(np.float32),(w*ss,h*ss),interpolation=cv2.INTER_CUBIC)[:Hp,:Wp]; tot+=amp; amp*=0.5
    return out/tot
def hill(h,z=1.0):
    gy,gx=np.gradient(h*z); sl=np.pi/2-np.arctan(np.hypot(gx,gy)); asp=np.arctan2(-gx,gy); a=m.radians(315); al=m.radians(40)
    return np.clip(np.sin(al)*np.sin(sl)+np.cos(al)*np.cos(sl)*np.cos(a-asp),0,1).astype(np.float32)
def cells(mask,density,rmin,rmax,seed):
    r=np.random.default_rng(seed); seeds=np.ones((Hp,Wp),np.uint8); ys,xs=np.nonzero(mask[::2,::2]); ys*=2; xs*=2
    k=max(1,int(mask.sum()*RES*RES*density)); pick=r.integers(0,len(xs),k); seeds[ys[pick],xs[pick]]=0
    dist,lab=cv2.distanceTransformWithLabels(seeds,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    N=k+1; Rr=(rmin+(rmax-rmin)*r.random(N+1)).astype(np.float32); cv_=r.random(N+1).astype(np.float32)
    return dist*RES,Rr[lab-1],cv_[lab-1]
out=np.zeros((Hp,Wp,3),np.float32); H=np.zeros((Hp,Wp),np.float32)
n1=noise(2,3,1); n2=noise(0.6,2,2); n3=noise(12,3,3)
# 10 garden / 2 grass
lawn=np.array([138,168,96],np.float32)*(0.9+0.15*n1+0.08*n2)[...,None]
out[(K==10)|(K==2)]=lawn[(K==10)|(K==2)]
stripes=(np.sin(np.arange(Wp)[None,:]*RES*m.pi/1.5)*0.03+1)
g2=K==2; out[g2]=(np.array([150,184,102],np.float32)*(0.95+0.1*n2)[...,None]*stripes[...,None])[g2]
# 3 sand with a wet edge
sand=np.array([238,224,186],np.float32)*(0.95+0.06*n2+0.05*n3)[...,None]
wet=np.clip(1-dw/4.0,0,1)[...,None]; sand=sand*(1-0.18*wet)
out[K==3]=sand[K==3]
# 4 sandstone platforms: ledges, the aerial's own cracks and pools, darker wet rock at the water
La=cv2.GaussianBlur(A.mean(2),(0,0),1.0); Lm=cv2.GaussianBlur(A.mean(2),(0,0),15)+1
struct=np.clip(La/Lm,0.55,1.5)**0.7
ledge=(dw+noise(5,3,4)*4+noise(1.2,2,11)*1.2)/1.1; step=np.floor(ledge); frac=ledge-step
terr=step*0.35+np.clip(frac*4,0,1)*0.12
rk=K==4; H[rk]=terr[rk]
tone=(np.sin(step*2.1)*0.06+1)[...,None]
rock=np.array([206,170,120],np.float32)*tone*(0.85+0.25*noise(3,4,6))[...,None]*struct[...,None]
rim=np.clip(1-frac*5,0,1)[...,None]; rock*=1-0.18*rim                   # dark lip on each ledge
wetr=np.clip(1-(dw-0.5)/3.0,0,1)[...,None]
rock=rock*(1-0.42*wetr)+np.array([60,62,46],np.float32)*0.42*wetr*np.clip(1-(dw-0.5)/1.5,0,1)[...,None]
out[rk]=rock[rk]
# 6 pavement 7 road 8 path 9 pool
out[K==6]=(np.array([206,201,191],np.float32)*(0.95+0.06*n2)[...,None])[K==6]
road=K==7; out[road]=(np.array([102,104,110],np.float32)*(0.96+0.06*n2)[...,None])[road]
kerb=road&(nd.binary_dilation(~road,iterations=2)); out[kerb]=np.array([190,188,182])
out[K==8]=(np.array([234,226,206],np.float32)*(0.97+0.04*n2)[...,None])[K==8]
pool=K==9; out[pool]=np.array([96,200,214]); rim=pool&nd.binary_dilation(~pool,iterations=2); out[rim]=np.array([240,240,236])
# 1 bush: tree crowns
bu=(K==1)|((K==10)&(noise(4,2,8)>0.62))
d,R,cv_=cells(bu,0.14,1.0,2.6,9)
h=np.clip(1-(d/R)**2,0,1)**0.6*(bu)
Ht=h*3.0; H=np.maximum(H,Ht)
pal=np.array([[56,92,46],[70,106,52],[46,80,40],[86,116,60],[62,98,58]],np.float32)
tree=pal[(cv_*5).astype(int)%5]*(0.9+0.2*n2)[...,None]
tree[h<0.05]=np.array([34,54,30])
out[bu]=tree[bu]
# 5 roofs: one flat colour per building from the aerial, bevel and height
rf=K==5; lab,nr=nd.label(rf)
if nr:
    mean=np.array([nd.median(A[...,c],lab,range(1,nr+1)) for c in range(3)]).T
    lum=mean.mean(1,keepdims=True); col=lum+(mean-lum)*1.8              # stronger colour than the hazy photo
    col=np.clip(col*1.08+8,40,240)
    rc=np.vstack([[0,0,0],col])[lab]
    din=nd.distance_transform_edt(rf)*RES; bev=np.clip(din/0.8,0,1)
    H=np.maximum(H,rf*(5+bev*1.0))
    out[rf]=rc[rf]*(0.92+0.06*n2[rf])[:,None]
    # Manly SLSC: white roof with three rows of solar panels (NSW aerial, z20 pixels -> grid)
    from geo import px2grid
    cx,cy=[int(round(float(v))) for v in px2grid(800,745)]
    if 0<=cy<Hp and 0<=cx<Wp and lab[cy,cx]>0:
        cl=lab==lab[cy,cx]; out[cl]=(np.array([236,236,232],np.float32)*(0.95+0.05*n2)[...,None])[cl]
        for y0,y1 in ((712,729),(735,752),(757,774)):
            q=np.array([px2grid(x,y) for x,y in ((852,y0),(972,y0),(972,y1),(852,y1))],np.float32)
            pm=np.zeros((Hp,Wp),np.uint8); cv2.fillPoly(pm,[np.round(q*4).astype(np.int32)],1,shift=2); pm=pm.astype(bool)&cl
            out[pm]=np.array([52,66,96],np.float32); 
# ---- South Steyne corner (s6_corner.py): hatched forecourt, the ramp, stairs, low wall, railing
CL=json.load(open('corner_lines.json')); yy,xx=np.mgrid[0:Hp,0:Wp].astype(np.float32)
fc=K==12
if fc.any():
    ph=np.radians(55); cc=(-xx*np.sin(ph)+yy*np.cos(ph))*RES          # across the stripes, metres
    st=(np.mod(cc,1.5)<0.22)
    base=np.array([208,196,184],np.float32)*(0.96+0.05*n2)[...,None]
    base[st]=np.array([244,242,236],np.float32)
    out[fc]=base[fc]
rp=K==13
if rp.any():
    (x0,y0),(x1,y1)=CL['ramp_axis']; d=np.array([x1-x0,y1-y0],np.float32); Ln=float(np.hypot(*d)); d/=Ln
    t=np.clip(((xx-x0)*d[0]+(yy-y0)*d[1])/Ln,0,1)                       # 0 at the promenade, 1 on the sand
    g=np.mod((xx-x0)*d[0]+(yy-y0)*d[1],0.35/RES)<1.0                    # cross-grooves every 35 cm
    rc=np.array([204,204,198],np.float32)*(0.97+0.04*n2)[...,None]
    rc=rc*(1-0.06*g)[...,None]
    wet=np.clip((t-0.55)/0.45,0,1)
    rc=rc*(1-0.32*wet)[...,None]+np.array([120,112,96],np.float32)*0.18*wet[...,None]
    out[rp]=rc[rp]; H[rp]=np.maximum(H[rp],0.4*(1-t[rp]))
stp=K==14
if stp.any():
    ys,xs=np.nonzero(stp); cov=np.cov(np.vstack([xs,ys])); w,v=np.linalg.eigh(cov); d=v[:,1]
    u=(xx*d[0]+yy*d[1])*RES
    sc=np.array([226,218,200],np.float32)*(0.97+0.03*n2)[...,None]
    sc=sc*(1-0.28*(np.mod(u,0.32)<0.07))[...,None]
    out[stp]=sc[stp]; H[stp]=np.maximum(H[stp],0.6)
# grey-brown boulders (class 15) between the ramp and the path, and loose ones at the ramp's foot
bd=K==15
if bd.any():
    dist,Rr,cv_=cells(bd,1.6,0.35,0.9,21)
    hb=np.clip(1-dist/np.maximum(Rr,0.1),0,1)
    bc=np.array([132,120,104],np.float32)*(0.8+0.35*cv_)[...,None]*(0.85+0.25*hb)[...,None]
    bc=np.where((hb<0.08)[...,None],np.array([62,58,50],np.float32),bc)
    out[bd]=bc[bd]; H[bd]=np.maximum(H[bd],0.9*hb[bd])
def line(name,col,wid_m,h=None):
    p=np.round(np.array(CL[name])*4).astype(np.int32); m=np.zeros((Hp,Wp),np.uint8)
    cv2.polylines(m,[p],False,1,max(1,int(round(wid_m/RES))),lineType=cv2.LINE_AA,shift=2); mm=m.astype(bool)
    # w13: past the boulders' removal the old rail/wall lines would stand in the sand and the shallows: not there
    LOg=B['W']+(np.arange(Wp)+0.5)*RES/92505.2; LAg=B['N']-(np.arange(Hp)+0.5)*RES/110574.0
    mm&=~(((LOg[None,:]>151.2906)&(LOg[None,:]<151.29125)&(LAg[:,None]>-33.79975)&(LAg[:,None]<-33.7990))&np.isin(K,[0,3]))
    out[mm]=np.array(col,np.float32)
    if h is not None: H[mm]=np.maximum(H[mm],h)
line('wall',(176,166,150),0.4,0.7); line('ramp_w',(176,166,150),0.3,0.6); line('ramp_e',(150,142,128),0.3,0.8)
line('rail',(70,72,74),0.2)
# light and shadows from the height field
hs=hill(cv2.GaussianBlur(H,(0,0),1.0),z=2.5)
lit=(0.62+0.55*hs)
sh=np.zeros_like(H)
for k in range(1,26):                                    # cast shadow toward the SE
    sh=np.maximum(sh,np.roll(np.roll(H,k,0),k,1)-k*RES*1.0)
shadow=np.clip(sh-H,0,3)/3
out=out*lit[...,None]*(1-0.45*shadow)[...,None]
out=cv2.GaussianBlur(out,(0,0),0.5)
soft=np.isin(K,[3,4])
alpha=LAND.astype(np.float32)
fade=np.clip((dw-0.1)/(0.5+0.4*noise(3,2,12)),0,1)**0.8   # owner 17 Dec 2026: crisper land/sea edge
alpha=np.where(soft,alpha*fade,alpha)
alpha=cv2.GaussianBlur(alpha,(0,0),0.8)
Image.fromarray(np.dstack([np.clip(out,0,255).astype(np.uint8),(alpha*255).astype(np.uint8)])).save('T_land2.png')
# new illustrated base: painted aerial (sea, surf) under the drawn land
base=Image.open('T_painted.jpg').convert('RGBA')
# Owner, 20 Dec 2026 (55.png, "remove the reef"): the painted aerial still carries the boulders and their shadow off the
# wall between the ramp and the walk; refill that strip of sea from the clean painted water around it (smooth, no rocks)
LONg=B['W']+(np.arange(Wp)+0.5)*RES/92505.2; LATg=B['N']-(np.arange(Hp)+0.5)*RES/110574.0
cbox=(LONg[None,:]>151.2906)&(LONg[None,:]<151.29125)&(LATg[:,None]>-33.79975)&(LATg[:,None]<-33.7990)
shoreK=np.isin(K,[1,2,4,5,6,7,8,10,12,13,14,15])
dsh=nd.distance_transform_edt(~shoreK)*RES
hole=cbox&~shoreK&(dsh<16)
bp=np.asarray(base,np.float32)[...,:3]; lum=bp@[0.3,0.59,0.11]
src=(~shoreK)&~hole&(dsh>=16)&(lum>150)&(np.abs(LONg[None,:]-151.2909)<0.0004)&(np.abs(LATg[:,None]+33.7993)<0.0006)
Wt=src.astype(np.float32); sg=4.0/RES
for k in range(6):
    den=cv2.GaussianBlur(Wt,(0,0),sg); 
    if (den[hole]>1e-3).all(): break
    sg*=1.6
fill=cv2.GaussianBlur(bp*Wt[...,None],(0,0),sg)/np.maximum(den,1e-4)[...,None]
hm=np.clip(cv2.GaussianBlur(hole.astype(np.float32),(0,0),0.8/RES)*1.6,0,1)*cbox   # soft edge
hm[shoreK]=0
bp=bp*(1-hm[...,None])+fill*hm[...,None]
base=Image.fromarray(np.dstack([np.clip(bp,0,255),np.full((Hp,Wp),255)]).astype(np.uint8),'RGBA')
base.alpha_composite(Image.open('T_land2.png')); base.save('T_paintedA2.png')
print('done')
