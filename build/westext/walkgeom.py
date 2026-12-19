# Marine Parade walk through the loop box (0.1 m grid of box52.txt): the old map's grey band, its missing middle
# (x 510-795, painted over by the old gold shelf) bridged by a Hermite curve of the same width.
import numpy as np,cv2
def walk(h=1078,w=1223):
    # since walk2 (owner, 20 Dec 2026): walk_band.npy IS the new constant-width walk (walkline.py); nothing to bridge
    b=np.load('walk_band.npy').astype(np.uint8); return b,np.zeros_like(b),None
def _walk_old(h=1078,w=1223):
    b=np.load('walk_band.npy')
    def cy(x):
        yy=np.where(b[:,x]>0)[0]; yy=yy[yy>600]; return yy.mean()
    x0,x1=508,797
    y0,y1=cy(x0),cy(x1); s0=(cy(x0)-cy(x0-24))/24; s1=(cy(x1+24)-cy(x1))/24
    t=np.linspace(0,1,200); L=x1-x0
    hx=x0+t*L; hy=(2*t**3-3*t**2+1)*y0+(t**3-2*t**2+t)*L*s0+(-2*t**3+3*t**2)*y1+(t**3-t**2)*L*s1
    gap=np.zeros((h,w),np.uint8); cv2.polylines(gap,[np.c_[hx,hy].round().astype(np.int32)],False,1,19)
    gap[:, :x0-6]=0; gap[:, x1+6:]=0
    full=((b>0)|(gap>0)).astype(np.uint8)
    full=cv2.morphologyEx(full,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    return full,gap,np.c_[hx,hy]
if __name__=='__main__':
    full,gap,c=walk()
    for name,im in (('map','box52_w10.png'),('sat','sat52al.png')):
        v=cv2.imread(im); e=cv2.morphologyEx(full,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0; v[e]=(255,0,255)
        cv2.imwrite('wg_'+name+'.png',v)
    cv2.imwrite('wg_pair.jpg',cv2.resize(np.hstack([cv2.imread('wg_map.png'),cv2.imread('wg_sat.png')])[600:,:],None,fx=0.5,fy=0.5))
