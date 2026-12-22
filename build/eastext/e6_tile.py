# tile east_painted, east_seabed, south_painted, south_seabed (z15-20 WebP, as westext/s4_tile.py).
#  painted: opaque in its box; east fades in over the 25 m overlap west of tex.E, south over 10 m north of tex.S, so the
#           stylised aerial melts into the old drawn land. Old tiles are black beyond their edge, so the new one is opaque there.
#  seabed:  opaque in the sea; lies over the old seabed and fades out 5-12 m inside the old edge (old ones paint after it).
#  east_seabed also carries a 12 m ragged continuation of the old map's kelp/reef past tex.E and past tex.S in the corner below it (mirrored across the edge,
#           whole stones picked by clump noise, as s17 does), so the old reef does not stop on a straight line.
#  No reef is read from the aerial in the east box: its water is too deep and dark, and the shallows are surf.
#  The east reef comes from SEED (e9_reef.py: Statewide Seabed Landforms, resampled), drawn with the house reef texture
#  exactly as s17_reef.py draws its satellite reef (stone-picked edge, tone match per zoom, sand gaps between clumps).
import json,math as m,numpy as np,cv2,os,sys
from PIL import Image
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb east ext")
from reeftex import _noise,tex
Image.MAX_IMAGE_PIXELS=None
KX,KY=92505.2,110574.0; OUT=r'C:/Users/stica/repos/ctb-map/tiles/'; WOUT=os.environ.get('WOUT',OUT)   # round 4: the fix box writes to scratch
T=json.load(open('tex_bounds.json')); EDGE_M=float(os.environ.get('EDGE_M','0'))   # round 3: the mirror read as a kaleidoscope; replaced by the 15 m crossfade below (BAND_M)
BAND_M=15.0     # round 3: east_seabed (sand + SEED reef) runs 15 m inside the old box's east/south edges and fades in with noise;
                # bake/index.html draw it ABOVE the old reef layers, so the old map hands over to it with no straight line
SEAM_M=40.0     # round 2: where the old map is plain water at tex.E, the SEED reef fades in over 40 m
GAP_T=0.78      # round 2: fewer sand gaps between clumps (s17 used 0.66)
SAND_IN_REEF=0.45   # round 2: sand inside the reef envelope is pulled this far toward the reef tone (no light blobs)
ZOOMS=range(15,21)
def tx(lon,n): return (lon+180)/360*n
def ty(lat,n): return (1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n
def tiles_of(B,img,z):
    """yield (X,Y,tile RGBA uint8) for box B's image resampled at zoom z"""
    Hp,Wp=img.shape[:2]; RES=B['res']; n=2**z; mpp=156543.03*m.cos(m.radians((B['N']+B['S'])/2))/n; f=max(1.0,mpp/RES)
    src=img if f<1.5 else cv2.resize(img,(int(Wp/f),int(Hp/f)),interpolation=cv2.INTER_AREA); g=(1 if f<1.5 else f)
    for X in range(int(tx(B['W'],n)),int(tx(B['E'],n))+1):
        for Y in range(int(ty(B['N'],n)),int(ty(B['S'],n))+1):
            px=(X+(np.arange(256)+0.5)/256); py=(Y+(np.arange(256)+0.5)/256)
            lon=px/n*360-180; lat=np.degrees(np.arctan(np.sinh(np.pi*(1-2*py/n))))
            mx=((lon-B['W'])*KX/RES/g-0.5).astype(np.float32); my=((B['N']-lat)*KY/RES/g-0.5).astype(np.float32)
            MX,MY=np.meshgrid(mx,my)
            t=cv2.remap(src,MX,MY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)        # round 3: colour runs to the edge (no dark fringe)
            if t.ndim==3 and t.shape[2]==4:
                t[...,3]=cv2.remap(np.ascontiguousarray(src[...,3]),MX,MY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            yield X,Y,t,lon,lat
def save(name,z,X,Y,t):
    d=WOUT+'%s/%d/%d'%(name,z,X); os.makedirs(d,exist_ok=True); Image.fromarray(t).save('%s/%d.webp'%(d,Y),quality=80,method=4)
def rd(p):
    return np.asarray(Image.open(OUT+p).convert('RGBA'),np.float32) if os.path.exists(OUT+p) else None
OLDREEF=['kelp','shore','deepreef','boulders','fringe','seagrass']        # bake order
def mirror_reef(z,X,Y,lon,lat):
    """old reef layers mirrored across tex.E (and across tex.S in the corner below the old box) for pixels within EDGE_M
    outside the old box, with a ragged stone-picked fade"""
    n=2**z; sc=2**(20-z); gE=tx(T['E'],n)*256; gS=ty(T['S'],n)*256; mpp=156543.03*m.cos(m.radians(-33.8))/n
    gx=X*256+np.arange(256)+0.5; gy=Y*256+np.arange(256)+0.5
    GXp,GYp=np.meshgrid(gx,gy); dE=(GXp-gE)*mpp; dS=(GYp-gS)*mpp
    dd=np.maximum(np.maximum(dE,0),np.maximum(dS,0))
    zone=(dd>0)&(dd<=EDGE_M)
    if not zone.any(): return None
    sx=np.where(dE>0,2*gE-GXp-2.0,GXp); sy=np.where(dS>0,2*gS-GYp-2.0,GYp)
    TXa=(sx//256).astype(int); TYa=(sy//256).astype(int)
    out=np.zeros((256,256,4),np.float32)
    pairs=set(zip(TXa[zone].tolist(),TYa[zone].tolist()))
    for L in OLDREEF:
        lay=np.zeros((256,256,4),np.float32); hit=False
        for Xa,Ya in pairs:
            t=rd('%s/%d/%d/%d.webp'%(L,z,Xa,Ya))
            if t is None: continue
            sel=zone&(TXa==Xa)&(TYa==Ya)
            lay[sel]=t[(sy[sel]-Ya*256).astype(int).clip(0,255),(sx[sel]-Xa*256).astype(int).clip(0,255)]; hit=True
        if not hit: continue
        a=lay[...,3:]/255; out[...,:3]=lay[...,:3]*a+out[...,:3]*(1-a); out[...,3:]=a*255+out[...,3:]*(1-a)
    if out[...,3].max()==0: return None
    GX,GY=GXp*sc,GYp*sc; nz=0.7*_noise(GX,GY,91,24.0)+0.3*_noise(GX,GY,92,8.0)
    f=np.clip(1-dd/EDGE_M,0,1)*zone
    out[...,3]*=np.clip((f-(0.1+0.8*nz))/0.08+0.5,0,1)*zone; return out
REPO='C:/Users/stica/repos/ctb-map/'
DJ=json.load(open(REPO+'data/depth_seed2018.json')); _DP=cv2.imread(REPO+'data/depth_seed2018.png',0)
from scipy import ndimage as _nd
_i=_nd.distance_transform_edt(_DP==255,return_distances=False,return_indices=True)
DSM=cv2.GaussianBlur(_DP[_i[0],_i[1]].astype(np.float32)*0.1,(0,0),5.5)
DFA,DFB=0.0564,-0.1772      # depthfield = a*m + b, fitted on the old map's east edge in e5_sea.py
WC=np.array([24,96,128],np.float32)
def kdepth(lon,lat):
    MX,MY=np.meshgrid(((lon-DJ['W'])/(DJ['E']-DJ['W'])*DJ['w']-0.5).astype(np.float32),((DJ['N']-lat)/(DJ['N']-DJ['S'])*DJ['h']-0.5).astype(np.float32))
    D=np.clip(DFA*cv2.remap(DSM,MX,MY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)+DFB,0,1)
    return (0.10+0.55*D+0.05)[...,None]
def run(NAME):
    B=json.load(open(NAME+'_bounds.json')); RES=B['res']
    Hp=round((B['N']-B['S'])*KY/RES); Wp=round((B['E']-B['W'])*KX/RES)
    LON=B['W']+(np.arange(Wp)+0.5)*RES/KX; LAT=B['N']-(np.arange(Hp)+0.5)*RES/KY
    south_of=np.clip((T['S']+10/KY-LAT)/(10/KY),0,1).astype(np.float32)           # 1 south of tex.S, 0 10 m north of it
    if NAME=='east':
        ax=np.clip((LON-B['W'])/(T['E']-B['W']),0,1).astype(np.float32)
        sx_=np.clip((LON-(T['E']-12/KX))/(7/KX),0,1).astype(np.float32)
    else:
        ax=np.zeros(Wp,np.float32); sx_=np.zeros(Wp,np.float32)
    if os.environ.get('SEABED_ONLY'): P=None
    else: P=np.asarray(Image.open(NAME+'_painted.jpg').convert('RGBA')).copy()
    cnt=0
    for z in (ZOOMS if P is not None else []):
        if z==ZOOMS[0]:
            # round 3: in the 5 m the south band overlaps, only the south band fades north (two equal fades stacked made a box)
            # round 3: across the 5 m the south band overlaps, the east box ramps in linearly over it (no step at either edge)
            ov=np.clip((LON-B['W'])/(json.load(open('south_bounds.json'))['E']-B['W']),0,1).astype(np.float32)
            sx2=south_of[:,None]*ov[None,:] if NAME=='east' else south_of[:,None]
            P[...,3]=(255*np.maximum(ax[None,:],sx2)).astype(np.uint8)
        for X,Y,t,lon,lat in tiles_of(B,P,z):
            if t[...,3].max()==0: continue
            save(NAME+'_painted',z,X,Y,t); cnt+=1
    print(NAME+'_painted',cnt,'tiles',flush=True); del P
    S=np.asarray(Image.open(NAME+'_seabed.png').convert('RGBA')).copy()
    RA=np.load(NAME+'_reefA.npy').astype(np.float32) if os.path.exists(NAME+'_reefA.npy') else None
    if RA is not None and NAME=='east':
        # old reef presence along tex.E, per row (old reef layers' alpha 2-6 m inside the edge at z18, smoothed 5 m along it)
        z=18; n=2**z; e=np.zeros(Hp,np.float32); cache={}
        gx=[(T['E']-k/KX+180)/360*n*256 for k in (2,3,4,5,6)]
        for i,la in enumerate(LAT):
            if la<=T['S']: continue
            gy=(1-m.asinh(m.tan(m.radians(la)))/m.pi)/2*n*256; v=0
            for x in gx:
                X,Y=int(x//256),int(gy//256)
                for L in OLDREEF:
                    k_=(L,X,Y)
                    if k_ not in cache: cache[k_]=rd('%s/%d/%d/%d.webp'%(L,z,X,Y))
                    t_=cache[k_]
                    if t_ is not None: v=max(v,t_[int(gy-Y*256),int(x-X*256),3]/255)
            e[i]=v
        if os.path.exists('fix_reefA.npy'):   # round 4: the fix box's SEED reef now reaches tex.E where the old reef was cut
            FX=json.load(open('fix_bounds.json')); FA=np.load('fix_reefA.npy').astype(np.float32)[:,-30:-5].max(1)
            fy=((FX['N']-LAT)*KY/RES).astype(int); okf=(fy>=0)&(fy<len(FA))
            e[okf]=np.maximum(e[okf],FA[fy[okf]])
        from scipy.ndimage import gaussian_filter1d as gf
        e[LAT<=T['S']]=1                       # round 3: no old map west of the rows below tex.S; smoothed with the rest, so no step at tex.S
        e=np.clip(gf(e,5/RES)*1.3,0,1)
        dE=np.clip((LON-T['E'])*KX,0,None); r_=np.clip(dE/SEAM_M,0,1); ramp=r_*r_*(3-2*r_)
        mult=e[:,None]+(1-e[:,None])*ramp[None,:]
        RA*=mult; del mult
        print('seam: rows with old reef at tex.E %.0f%%'%(100*(e[LAT>T['S']]>0.5).mean()),flush=True)
    southS=np.clip((T['S']+9/KY-LAT)/(6/KY),0,1).astype(np.float32)               # south: 0 9 m north of tex.S, 1 at 3 m
    if NAME=='east':
        inE=np.clip((T['E']-LON)*KX,0,None)[None,:]; inS=np.clip((LAT-T['S'])*KY,0,None)[:,None]
        inside=(LON<T['E'])[None,:]&(LAT>T['S'])[:,None]
        BR=np.where(inside,np.clip(1-np.minimum(np.broadcast_to(inE,inside.shape),np.broadcast_to(inS,inside.shape))/BAND_M,0,1),1).astype(np.float32)
        ov=np.clip((LON-B['W'])/(json.load(open('south_bounds.json'))['E']-B['W']),0,1).astype(np.float32)
        S[...,3]=(S[...,3]*BR*(1-southS[:,None]*(1-ov[None,:]))).astype(np.uint8)   # round 3: same ramp over the south band's overlap
    elif NAME=='south':
        BR=None; S[...,3]=(S[...,3]*southS[:,None]).astype(np.uint8)
    else:
        BR=None
    cnt=0; cr=0
    for z in ZOOMS:
        if RA is not None:
            n=2**z; mpp=156543.03*m.cos(m.radians((B['N']+B['S'])/2))/n; fz=max(1.0,mpp/RES)
            RAz=RA if fz<1.5 else cv2.resize(RA,(int(Wp/fz),int(Hp/fz)),interpolation=cv2.INTER_AREA); gz=(1 if fz<1.5 else fz)
        for X,Y,t,lon,lat in tiles_of(B,S,z):
            if RA is not None:
                MX,MY=np.meshgrid(((lon-B['W'])*KX/RES/gz-0.5).astype(np.float32),((B['N']-lat)*KY/RES/gz-0.5).astype(np.float32))
                a=cv2.remap(RAz,MX,MY,cv2.INTER_LINEAR,borderValue=0)
                if a.max()>0.004 and z>=16:          # the house texture has no z15 pyramid level
                    sc=2**(20-z); GX,GY=np.meshgrid((X*256+np.arange(256)+0.5)*sc,(Y*256+np.arange(256)+0.5)*sc)
                    tt=tex(X*256,Y*256,256,256,sc)
                    nz=0.7*_noise(GX,GY,77,24.0)+0.3*_noise(GX,GY,78,8.0)
                    a=np.clip((a-(0.1+0.8*nz))/0.08+0.5,0,1)
                    dL={15:10,16:9,17:8,18:7,19:6,20:6}[z]; mc=np.array([97,92,77],np.float32)
                    tt=tt.copy(); tt[...,:3]=np.clip(mc+(tt[...,:3]-mc)*1.15+dL,0,255)
                    ng=0.65*_noise(GX,GY,79,40.0)+0.35*_noise(GX,GY,80,16.0)
                    a=a*np.clip((GAP_T-ng)/0.04+0.5,0,1)
                    env=cv2.GaussianBlur(cv2.remap(RAz,MX,MY,cv2.INTER_LINEAR,borderValue=0),(0,0),max(1.0,3.0/(0.2*sc*0.62)))
                    kd=kdepth(lon,lat); tt[...,:3]=tt[...,:3]*(1-kd)+WC*kd          # round 2: reef darkens with depth like the old reef
                    rt=(np.array([97,92,77],np.float32)+dL)*(1-kd)+WC*kd; kk=(SAND_IN_REEF*np.clip(env*1.5,0,1))[...,None]
                    t=t.copy(); t[...,:3]=np.clip(t[...,:3]*(1-kk)+rt*kk,0,255).astype(np.uint8)
                    na=tt[...,3]/255*a*(t[...,3]/255.0)
                    tf=t.astype(np.float32); oa=tf[...,3]/255; al=na+oa*(1-na)
                    tf[...,:3]=(tt[...,:3]*na[...,None]+tf[...,:3]*(oa*(1-na))[...,None])/np.maximum(al,1e-4)[...,None]; tf[...,3]=al*255
                    t=np.clip(np.round(tf),0,255).astype(np.uint8); cr+=1
            if BR is not None:
                n_=2**z; g_=max(1.0,(156543.03*m.cos(m.radians((B['N']+B['S'])/2))/n_)/RES); g_=1 if g_<1.5 else g_
                MX,MY=np.meshgrid(((lon-B['W'])*KX/RES/g_-0.5).astype(np.float32),((B['N']-lat)*KY/RES/g_-0.5).astype(np.float32))
                BRz=BR if g_==1 else cv2.resize(BR,(int(Wp/g_),int(Hp/g_)),interpolation=cv2.INTER_AREA)
                br=cv2.remap(BRz,MX,MY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                if br.min()<1:
                    sc_=2**(20-z); GX,GY=np.meshgrid((X*256+np.arange(256)+0.5)*sc_,(Y*256+np.arange(256)+0.5)*sc_)
                    nz=0.6*_noise(GX,GY,151,60.0)+0.4*_noise(GX,GY,152,16.0)
                    k_=np.clip((br-0.15-0.7*nz)/0.2,0,1)*(br>0)
                    os_=rd('seabed/%d/%d/%d.webp'%(z,X,Y))                    # old map's own water mask: never over its land
                    if os_ is not None:   # never over the old map's land, except in the last 8 m, where the coastline hands over to OSM's
                        k_=np.where(br<0.9,k_*np.maximum(os_[...,3]/255,np.clip((br-7/15)/(8/15),0,1)**2),k_)
                    t=t.copy(); t[...,3]=(t[...,3]*k_).astype(np.uint8)
            if NAME=='east' and EDGE_M>0:
                r=mirror_reef(z,X,Y,lon,lat)
                if r is not None:
                    # only over sea
                    r[...,3]*=(t[...,3]/255.0); t=t.astype(np.float32)
                    a=r[...,3:]/255; ta=t[...,3:]/255; oa=a+ta*(1-a)
                    t[...,:3]=(r[...,:3]*a+t[...,:3]*ta*(1-a))/np.maximum(oa,1e-4); t[...,3:]=oa*255
                    t=np.clip(np.round(t),0,255).astype(np.uint8); cr+=1
            if t[...,3].max()==0: continue
            save(NAME+'_seabed',z,X,Y,t); cnt+=1
    print(NAME+'_seabed',cnt,'tiles (reef in %d)'%cr,flush=True)
for nm in sys.argv[1:]: run(nm)
