# Marine Parade walk: ONE smoothed centreline (lon/lat) from the South Steyne forecourt to the bend at the point,
# rendered at ONE width. Old grey band centres (map, = NSW aerial) where it existed; the pale strip band's centre
# west of it; the bridged middle (Hermite). WIDTH = the old band's own width east of the loop (median 1.85 m).
import numpy as np,json,cv2
from scipy.interpolate import splprep,splev
WIDTH=1.85; RIM=0.25
KX,KY=92505.2,110574.0
WBW,WBE,WBN,WBS=151.29030,151.29215,-33.79905,-33.79985; WBw,WBh=int((WBE-WBW)*KX/0.1),int((WBN-WBS)*KY/0.1)
def _wb2ll(p): p=np.asarray(p,float); return np.c_[WBW+(p[:,0]+0.5)*(WBE-WBW)/WBw, WBN-(p[:,1]+0.5)*(WBN-WBS)/WBh]
def centreline():
    Wb,Eb,Nb,Sb,wb,hb=[float(v) for v in open('box52.txt').read().split()]
    b=np.load('walk_band_old.npy')
    def cy(x):
        yy=np.where(b[:,x]>0)[0]; yy=yy[yy>600]; return yy.mean()
    pts=[]; wts=[]
    west=[(385,560),(402,549),(450,516),(500,484),(600,428),(660,397)]           # wb px: from the forecourt apron's east edge, pale band centre (flare ignored)
    for x,y in west: pts.append(_wb2ll([(x,y)])[0]); wts.append(1.0)
    def b2ll(x,y): return [Wb+(x+0.5)/wb*(Eb-Wb), Nb-(y+0.5)/hb*(Nb-Sb)]
    for x in range(450,506,15): pts.append(b2ll(x,cy(x))); wts.append(2.0)   # the grey band west of 450 bends down: let the spline run smooth
    x0,x1=508,797; y0,y1=cy(x0),cy(x1); s0=(cy(x0)-cy(x0-24))/24; s1=(cy(x1+24)-cy(x1))/24
    for t in np.linspace(0.1,0.9,8):
        L=x1-x0; x=x0+t*L; y=(2*t**3-3*t**2+1)*y0+(t**3-2*t**2+t)*L*s0+(-2*t**3+3*t**2)*y1+(t**3-t**2)*L*s1; pts.append(b2ll(x,y)); wts.append(1.0)
    for x in range(800,1101,15): pts.append(b2ll(x,cy(x))); wts.append(6.0)   # the existing walk: follow it closely
    P=np.array(pts); M=np.c_[(P[:,0]-P[0,0])*KX,(P[:,1]-P[0,1])*KY]
    tck,u=splprep([M[:,0],M[:,1]],w=np.array(wts),s=len(M)*0.25)
    uu=np.linspace(0,1,4000); X,Y=splev(uu,tck)
    return np.c_[P[0,0]+X/KX,P[0,1]+Y/KY], M
APRON_LON,APRON_LAT=151.290735,-33.79953   # the forecourt apron (kept as is): the walk stops square at its edge
def apron_box(shape,lon2px,lat2px):
    m=np.zeros(shape,bool); x=int(np.ceil(lon2px(APRON_LON))); y=int(np.ceil(lat2px(APRON_LAT)))
    m[max(y,0):,:max(x,0)]=True; return m
def masks(lon2px,lat2px,shape,res):
    """band (fill), rim (sea-side wall line), signed dist (m) on any grid; lon2px/lat2px map lon/lat to grid px"""
    C,_=centreline(); pts=np.c_[lon2px(C[:,0]),lat2px(C[:,1])].astype(np.float32)
    line=np.zeros(shape,np.uint8); cv2.polylines(line,[np.round(pts*8).astype(np.int32)],False,1,1,shift=3)
    from scipy import ndimage as nd
    d=nd.distance_transform_edt(1-line)*res
    # side: north (sea) = left of the direction of travel (W->E)
    side=np.zeros(shape,np.uint8); poly=np.vstack([pts,[pts[-1][0],-1e4],[pts[0][0],-1e4]]).astype(np.int32)
    cv2.fillPoly(side,[poly],1)
    band=(d<=WIDTH/2)&~apron_box(shape,lon2px,lat2px); rim=band&(d>=WIDTH/2-RIM)&(side>0)
    return band,rim,d,side>0
