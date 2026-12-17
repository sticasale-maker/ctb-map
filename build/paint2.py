import json,math,numpy as np,cv2,sys
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb map paint2")
Image.MAX_IMAGE_PIXELS=None
G=json.load(open('georef_gps.json'))
def ll(x,y):
    e=G['a']*x+G['b']*y+G['tx']; n=G['b']*x-G['a']*y+G['ty']; return G['lon0']+e/G['kx'], G['lat0']+n/G['ky']
def inv(lon,lat):
    e=(lon-G['lon0'])*G['kx']-G['tx']; n=(lat-G['lat0'])*G['ky']-G['ty']; a,b=G['a'],G['b']; d=a*a+b*b; return (a*e+b*n)/d,(b*e-a*n)/d
lons,lats=zip(*[ll(x,y) for x in (0,2528) for y in (0,1744)])
W_,E_,S_,N_=min(lons),max(lons),min(lats),max(lats)
RES=0.2; KX,KY=92505.2,110574.0
Wp=int((E_-W_)*KX/RES); Hp=int((N_-S_)*KY/RES)
json.dump({'W':W_,'E':W_+Wp*RES/KX,'N':N_,'S':N_-Hp*RES/KY,'res':RES},open('tex_bounds.json','w'))
LON=W_+(np.arange(Wp)+0.5)*RES/KX; LAT=N_-(np.arange(Hp)+0.5)*RES/KY
LO,LA=np.meshgrid(LON,LAT)
# ---- zone grid from the cleaned class map
cls=np.load('cls_clean.npy'); PX,PY=inv(LO,LA)
I=np.clip((PY*1.5).astype(int),0,cls.shape[0]-1); J=np.clip((PX*1.5).astype(int),0,cls.shape[1]-1)
Z=cls[I,J]; del I,J
# owner 17 Dec 2026: south-shore reef traced at 0.1 m from the owner's Jul 2026 aerial (cracks and channels kept).
# Traced reef -> shallow rocky reef; traced sand that was shore -> sand, or reef fringe within 8 m of land.
_T=cv2.imread('shore_trace_2026-07.png',0); _TJ=json.load(open('shore_trace_2026-07.json'))
_tj=((LO-_TJ['W'])/(_TJ['E']-_TJ['W'])*_TJ['w']).astype(np.int32); _ti=((_TJ['N']-LA)/(_TJ['N']-_TJ['S'])*_TJ['h']).astype(np.int32)
_ok=(_tj>=0)&(_tj<_TJ['w'])&(_ti>=0)&(_ti<_TJ['h']); _tv=np.zeros(Z.shape,np.uint8); _tv[_ok]=_T[_ti[_ok],_tj[_ok]]; del _tj,_ti,_ok
_dl=nd.distance_transform_edt(Z!=6)*RES
_was=Z==4; Z[(_tv==2)&np.isin(Z,[1,3,4])]=4
Z[(_tv==1)&_was&(_dl>8)]=1; Z[(_tv==1)&_was&(_dl<=8)]=3
print('traced shore applied: reef px',int((_tv==2).sum()))
# owner 17 Dec 2026: barren boulders start at the line read from the Jul 2026 aerial; boulders west of it are kelp
_bl=np.array(json.load(open('boulder_edge_east_2026-07.json'))['line'])
_px=np.c_[(_bl[:,0]-W_)*KX/RES,(N_-_bl[:,1])*KY/RES]
_poly=np.vstack([_px,_px[::-1]-[100,0]]).astype(np.int32)          # the line plus a copy 20 m west of it
_pm=np.zeros(Z.shape,np.uint8); cv2.fillPoly(_pm,[_poly],1)
print('east boulders -> kelp px',int(((_pm>0)&(Z==5)).sum())); Z[(_pm>0)&(Z==5)]=2
# owner 17 Dec 2026: north boulder edge and deep-reef trim read from the Jul 2026 aerial
_AE=json.load(open('aerial_edits_2026-07.json'))
def _pp(a): a=np.array(a); return np.c_[(a[:,0]-W_)*KX/RES,(N_-a[:,1])*KY/RES]
_nb=_pp(_AE['north_boulder_edge']); _poly=np.vstack([_nb,_nb[::-1]-[0,200]]).astype(np.int32)   # line plus a copy 40 m north
_pm=np.zeros(Z.shape,np.uint8); cv2.fillPoly(_pm,[_poly],1)
print('north boulders -> kelp px',int(((_pm>0)&(Z==5)).sum())); Z[(_pm>0)&(Z==5)]=2
_pm=np.zeros(Z.shape,np.uint8); cv2.fillPoly(_pm,[_pp(_AE['deepreef_trim']).astype(np.int32)],1)
print('deep reef -> sand px',int(((_pm>0)&(Z==2)).sum())); Z[(_pm>0)&(Z==2)]=1
kelpx=ll(1450,800)[0]
lab,nl=nd.label(Z==2); cx=nd.mean(LO,lab,range(1,nl+1))
_l2=np.array(json.load(open('boulder_line2_lonlat.json'))); _B=json.load(open('tex_bounds.json'))
_lm=np.ones((Hp,Wp),np.uint8); cv2.polylines(_lm,[np.c_[(_l2[:,0]-_B['W'])/(_B['E']-_B['W'])*Wp,(_B['N']-_l2[:,1])/(_B['N']-_B['S'])*Hp].astype(np.int32)],False,0,1)
_near=cv2.distanceTransform(_lm,cv2.DIST_L2,5)*RES<15          # kelp strip cut by the 16 Dec boulder line stays kelp
_nk=set(np.unique(lab[_near&(lab>0)]))
for _lo,_la in [(151.296037,-33.799013)]:                # owner 17 Dec 2026: reef SE of The Arch is the same kelp reef as above it
    _j=int((_lo-_B['W'])/(_B['E']-_B['W'])*Wp); _i=int((_B['N']-_la)/(_B['N']-_B['S'])*Hp); _r=int(8/RES)
    _sub=lab[_i-_r:_i+_r,_j-_r:_j+_r]; _yy,_xx=np.ogrid[-_r:_r,-_r:_r]; _nk|=set(np.unique(_sub[(_yy**2+_xx**2<=_r*_r)&(_sub>0)]))
print('kelp comps added near The Arch',len(_nk))
REEF=np.isin(lab,[i for i in range(1,nl+1) if cx[i-1]>kelpx or i in _nk])
# owner 17 Dec 2026: kelp patches round Motorbike 1 traced from the owner's drone photo (placed by hand in Google Earth)
_BP=json.load(open('bike_patches_drone.json'))['polys']; _pm=np.zeros(Z.shape,np.uint8)
for _q in _BP: cv2.fillPoly(_pm,[_pp(_q).astype(np.int32)],1)
_pm=(_pm>0)&np.isin(Z,[1,3]); print('drone patches -> kelp px',int(_pm.sum())); Z[_pm]=2; REEF|=_pm
# owner 18 Dec 2026: kelp east of the boulders and along the headland's east side, edge traced from the owner's Google Earth image (tracing only)
_pm=np.zeros(Z.shape,np.uint8)
for _q in json.load(open('kelp_ge_adds.json'))['polys']: cv2.fillPoly(_pm,[_pp(_q).astype(np.int32)],1)
_pm=(_pm>0)&np.isin(Z,[1,2,3,4,5]); print('GE kelp px',int(_pm.sum())); Z[_pm]=2; REEF|=_pm
_gs=np.zeros(Z.shape,np.uint8)
for _q in json.load(open('kelp_ge_adds.json')).get('sand',[]): cv2.fillPoly(_gs,[_pp(_q).astype(np.int32)],1)
_gs=(_gs>0)&_pm; print('GE kelp gaps -> sand px',int(_gs.sum())); Z[_gs]=1; REEF&=~_gs
DEEP=(Z==2)&~REEF; FR=Z==3; SH=Z==4; BO=Z==5; LAND=Z==6; SC=Z==7
dl=(nd.distance_transform_edt(~LAND)*RES).astype(np.float32)
_DJ=json.load(open(r'C:/Users/stica/repos/ctb-map/data/depth_seed2018.json')); _DP=cv2.imread(r'C:/Users/stica/repos/ctb-map/data/depth_seed2018.png',0)
_dj=((LO-_DJ['W'])/(_DJ['E']-_DJ['W'])*_DJ['w']).astype(np.int32).clip(0,_DJ['w']-1); _di=((_DJ['N']-LA)/(_DJ['N']-_DJ['S'])*_DJ['h']).astype(np.int32).clip(0,_DJ['h']-1)
DEP=_DP[_di,_dj].astype(np.float32)*0.1; DEP[_DP[_di,_dj]==255]=1.0; DEP=cv2.GaussianBlur(DEP,(0,0),5); del _dj,_di
D=np.load('depthfield.npy').astype(np.float32); D=np.clip(D,0,1)
# ---- aerial (raw + painted) into this grid
import math as m
ib=json.load(open('illustrated_bounds.json')); z=19; n=2**z
x0t=(ib['nw'][0]+180)/360*n; y0t=(1-m.asinh(m.tan(m.radians(ib['nw'][1])))/m.pi)/2*n
mx=((LO+180)/360*n-x0t)*256; my=((1-np.arcsinh(np.tan(np.radians(LA)))/np.pi)/2*n-y0t)*256
mx=mx.astype(np.float32); my=my.astype(np.float32)
painted=cv2.remap(np.asarray(Image.open('illustrated_full.jpg')),mx,my,cv2.INTER_LINEAR)
del mx,my,PX,PY
rng=np.random.default_rng(5)
def noise(scale_m,oct=4,seed=0):
    r=np.random.default_rng(seed); out=np.zeros((Hp,Wp),np.float32); amp=1; tot=0; s=scale_m/RES
    for o in range(oct):
        ss=max(2,int(s/(2**o))); h,w=Hp//ss+3,Wp//ss+3
        out+=amp*cv2.resize(r.random((h,w)).astype(np.float32),(w*ss,h*ss),interpolation=cv2.INTER_CUBIC)[:Hp,:Wp]; tot+=amp; amp*=0.5
    return out/tot
def hill(h,z=1.0,az=315,alt=40):
    gy,gx=np.gradient(h*z); sl=np.pi/2-np.arctan(np.hypot(gx,gy)); asp=np.arctan2(-gx,gy); a=m.radians(az); al=m.radians(alt)
    return np.clip(np.sin(al)*np.sin(sl)+np.cos(al)*np.cos(sl)*np.cos(a-asp),0,1).astype(np.float32)
def cells(mask,density,rmin,rmax,seed):
    """nearest seed per pixel: returns dist (m), dx, dy (m), radius (m), per-seed random"""
    r=np.random.default_rng(seed); seeds=np.ones((Hp,Wp),np.uint8)
    pm=nd.binary_dilation(mask,iterations=int(rmax/RES)) ; ys,xs=np.nonzero(pm[::2,::2]); ys*=2; xs*=2
    k=int(pm.sum()*RES*RES*density); pick=r.integers(0,len(xs),k); seeds[ys[pick],xs[pick]]=0
    dist,lab=cv2.distanceTransformWithLabels(seeds,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    zy,zx=np.nonzero(seeds==0); N=len(zx)
    Rr=(rmin+(rmax-rmin)*r.random(N+1)**1.5).astype(np.float32); ph=(r.random(N+1)*6.283).astype(np.float32); cv_=r.random(N+1).astype(np.float32)
    li=lab-1; dx=(np.arange(Wp)[None,:]-zx[li])*RES; dy=(np.arange(Hp)[:,None]-zy[li])*RES
    return dist*RES,dx.astype(np.float32),dy.astype(np.float32),Rr[li],ph[li],cv_[li]
def tint(rgb,extra=0.0):
    k=(0.10+0.55*D+extra)[...,None]; wc=np.array([24,96,128],np.float32)
    return rgb*(1-k)+wc*k
def save(name,rgb,alpha):
    Image.fromarray(np.dstack([np.clip(rgb,0,255).astype(np.uint8),np.clip(alpha*255,0,255).astype(np.uint8)])).save('T_%s.png'%name); print('saved',name,flush=True)
def soft(mask,sig_m=0.5): return cv2.GaussianBlur(mask.astype(np.float32),(0,0),sig_m/RES)
shorefade=np.clip((dl-1.0)/6.0,0,1)**1.3          # underwater art fades into the real shallows
# ---- relief: reefs stand above the sand
H=soft(REEF|DEEP,1.2)*1.0+soft(SH,1.2)*0.8+soft(BO,1.0)*0.5+soft(FR,1.5)*0.15
H+= (REEF|DEEP|SH)*noise(3,4,9)*0.5
Hs=hill(cv2.GaussianBlur(H,(0,0),3),z=6)          # owner 18 Dec 2026: softer relief, reef sits on the sand
sh=np.roll(np.roll(cv2.GaussianBlur(H,(0,0),4),2,0),2,1)            # shadow 0.4 m to the SE (was 1.6 m: reef looked to hover)
drop=np.clip(sh-H,0,1)
# ---- 1 sand seabed
yy,xx=np.mgrid[0:Hp,0:Wp].astype(np.float32); ang=m.radians(30)
u=(xx*m.cos(ang)+yy*m.sin(ang))*RES+noise(8,2,2)*3
rip=np.sin(2*m.pi*u/0.6); del yy,xx,u
sand=np.array([226,212,172],np.float32)*(1+0.035*rip+0.06*(noise(25,3,3)-0.5))[...,None]
sand=sand*(1-0.2*drop)[...,None]
seabed=tint(sand,0.05)
save('seabed',seabed,shorefade)
# ---- 2 kelp reef: Ecklonia rosettes on dark rock
def kelpbed(mask,dens,palette,rock,seed,rmin=0.5,rmax=0.85,cover=1.0,clump=None):
    # clump=(patch size m, kelp share): kelp in clumps with barren rock between (owner 17 Dec 2026, from dive photos)
    # kelp share follows the reserve's depth bands (NSW DPIRD habitat pages): 1-3 m low turf, coralline and small kelp;
    # 3-5 m Sargassum and golden kelp mixed; 5-11 m golden kelp forest. clump[1] is the share at 5 m and deeper.
    d,dx,dy,R,ph,cv_=cells(mask,dens,rmin,rmax,seed)
    if clump:
        cn=noise(clump[0],3,seed+7); qs=np.linspace(0,1,201); u=np.interp(cn,np.quantile(cn[mask],qs),qs)
        share=np.interp(DEP,[1.0,3.0,5.0],[0.2,0.4,clump[1]]); g=u-(1-share)
        cm=np.clip(g*25+0.5,0,1); cover=np.clip(g*80+0.5,0,1)>cv_*0.999
    th=np.arctan2(dy,dx)+ph; r=d/R
    k=7+np.floor(cv_*3)
    petal=(0.5+0.5*np.cos(k*th))**0.7
    frond=np.clip((petal*1.15-r)*5,0,1)*(r<1.15)*((cover) if clump else (cv_<cover))
    rib=np.clip(1-np.abs(np.sin(k*th/2))*6,0,1)*frond*(r<0.9)
    pal=np.array(palette,np.float32); ci=(cv_*len(pal)).astype(int)%len(pal); col=pal[ci]
    col=col*(0.75+0.35*(1-r)[...,None])+rib[...,None]*25
    rk=np.array(rock,np.float32)*(0.8+0.4*noise(1.5,3,seed+1))[...,None]
    if clump:   # bare rock (owner's photos 17 Dec 2026): rounded boulders in the shallows, pink coralline, olive turf, urchin pits
        bd,_,_,bR,_,bv=cells(mask,0.9,0.3,0.75,seed+20); bh=np.clip(1-(bd/bR)**2,0,1)**0.5
        bhs=hill(cv2.GaussianBlur(bh,(0,0),1.0),z=5); shal=np.clip((4.5-DEP)/2.5,0.25,1)
        rk=rk*(1-shal[...,None]*0.6+shal[...,None]*0.6*(0.45+0.8*bhs)[...,None])
        pk=np.clip((noise(1.8,3,seed+12)-0.45)*3,0,1)*np.clip(bh*1.6,0.3,1)
        pink=np.array([206,150,162],np.float32)*(0.85+0.3*noise(0.3,2,seed+15))[...,None]
        rk=rk*(1-pk[...,None]*0.55)+pink*pk[...,None]*0.55
        tf=np.clip((noise(1.2,3,seed+16)-0.4)*3,0,1)*np.clip(1.2-bh*1.4,0.2,1)
        turf=np.array([108,96,54],np.float32)*(0.75+0.45*noise(0.25,2,seed+17))[...,None]
        rk=rk*(1-tf[...,None]*0.7)+turf*tf[...,None]*0.7
        rk*=(1-0.3*(noise(0.4,1,seed+13)>0.95))[...,None]
        pal0=np.array(palette,np.float32).mean(0)*0.62               # shaded canopy under the fronds
        under=pal0*(0.75+0.5*noise(0.7,3,seed+14))[...,None]
        rk=rk*(1-cm[...,None])+under*cm[...,None]
        # Sargassum tufts, mostly in the 2-6 m band
        sd,sx,sy,sR,sph,sv=cells(mask,0.7,0.15,0.32,seed+30); sth=np.arctan2(sy,sx)+sph
        band=np.interp(DEP,[1.0,2.0,4.0,6.5],[0.25,0.7,0.7,0.15]); on=sv<band*0.55
        tuft=np.clip(((0.55+0.45*np.cos(11*sth))*1.2-sd/sR)*4,0,1)*on
        sg=np.array([150,148,60],np.float32)*(0.8+0.4*(1-sd/sR))[...,None]
        rk=rk*(1-tuft[...,None]*0.85)+sg*tuft[...,None]*0.85
    out=rk*(1-frond[...,None])+col*frond[...,None]
    return out*(0.7+0.4*Hs)[...,None]*(1-0.12*drop)[...,None]
kelp=kelpbed(REEF,1.6,[[176,132,52],[160,118,44],[190,148,62],[145,108,40]],[128,120,106],21,clump=(4,0.6))
save('kelp',tint(kelp),soft(REEF,0.3)*shorefade)
# owner 17 Dec 2026: shallow reef darker so the Bower fingers stand out against the sand
shore=kelpbed(SH,1.6,[[134,102,40],[116,90,36],[150,116,46]],[118,110,98],31,0.3,0.5,clump=(3,0.55))
save('shore',tint(shore),soft(SH,0.3)*np.clip((dl-1.0)/3.0,0,1)**1.3)
# ---- 3 deep reef: blue-grey rock, sparse kelp, sponges
deep=kelpbed(DEEP,1.2,[[150,116,48],[130,104,46]],[92,100,100],41,cover=0.5)
d,dx,dy,R,ph,cv_=cells(DEEP,0.25,0.12,0.3,43)
sp=np.clip((1-d/R)*3,0,1)
spc=np.array([[214,140,64],[206,180,80],[150,96,130],[196,108,84]],np.float32)[(cv_*4).astype(int)%4]
deep=deep*(1-sp[...,None]*0.8)+spc*sp[...,None]*0.8*(0.6+0.5*Hs)[...,None]
save('deepreef',tint(deep,0.08),soft(DEEP,0.3)*shorefade)
# ---- 4 barren boulders: large shaded rocks, pink coralline, urchins in the gaps
def boulderbed(mask,dens,rmin,rmax,seed):
    d,dx,dy,R,ph,cv_=cells(mask,dens,rmin,rmax,seed)
    h=np.clip(1-(d/R)**2,0,1)**0.5
    hs=hill(cv2.GaussianBlur(h,(0,0),1.0),z=5)
    base=np.array([[150,142,126],[136,130,118],[162,152,134],[128,124,114],[144,134,116]],np.float32)[(cv_*5).astype(int)%5]
    pink=(noise(2.5,2,seed+2)>0.72)&(h>0.5)
    base[pink]=base[pink]*0.7+np.array([190,140,150],np.float32)*0.3
    col=base*(0.35+0.85*hs)[...,None]
    gap=h<0.08
    col[gap]=col[gap]*0.5+np.array([70,72,64],np.float32)*0.5
    rr=np.random.default_rng(seed+3); urch=(rr.random((Hp,Wp))<0.0015)&(h<0.3)
    urch=nd.binary_dilation(urch,iterations=1); col[urch]=np.array([22,18,26],np.float32)
    return col,h
import boulders2                                             # owner's photos 16 Dec 2026: packed rounded boulders, thinning onto sand
bo,bo_a,_=boulders2.field(BO,RES,seed=51,sand=sand)
sc,hsc=boulderbed(SC,0.15,0.5,1.5,71)                      # scattered boulders on sand, about 20% cover
kg=np.array([[96,112,50],[78,98,42],[118,124,58],[66,86,40]],np.float32)[(noise(0.8,2,72)*4).astype(int).clip(0,3)]
spk=(noise(0.25,1,73)>0.55)[...,None]; kg=np.where(spk,kg*1.25+np.array([20,18,0],np.float32),kg)   # kelp growing on the boulders
hs_sc=hill(cv2.GaussianBlur(hsc,(0,0),1.0),z=5); sc=kg*(0.4+0.8*hs_sc)[...,None]
isb=hsc>0.05; print('scattered cover %.0f%%'%(100*isb[SC].mean()))
bo=np.where(SC[...,None],sc,bo); ba=np.where(SC,soft(SC,0.3)*isb,bo_a)
bo=np.where((BO&~SC)[...,None],bo*1.3+18,bo)   # owner 18 Dec 2026: barren boulders too dark, lightened
save('boulders',tint(bo*(1-0.3*drop)[...,None]),ba*shorefade)
# ---- 5 reef fringe: sand with scattered rocks
fr,h=boulderbed(FR,0.08,0.3,1.0,61)
rk=h>0.05; frc=np.where(rk[...,None],fr,sand)
save('fringe',tint(frc),soft(FR,0.3)*np.where(rk,1.0,0.0)*shorefade)
np.save('grid_hs.npy',Hs); np.save('grid_drop.npy',drop)
Image.fromarray(painted).save('T_painted.jpg',quality=90)
print('done')
