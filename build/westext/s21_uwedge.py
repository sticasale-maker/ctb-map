# w13, 20 Dec 2026: Underwater showed a thin dark line down the old map's west edge (151.29096) at every zoom. The old uwtint
# tiles and the strip's top-up (west_uwtint) both carry darkened colour in their part-transparent edge pixels (resampled
# against black). Give every part-transparent pixel within 3 tile px of the edge the colour of its nearest
# pixel of the same layer just outside that band; alpha is left exactly as it is, so the two layers still sum to the same tint. Run LAST (after s20_corner.py).
import sys,os,math as m,numpy as np
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb west ext")
import tilebk
TL=tilebk.TL; oldW=151.29096139088202; N,S=-33.79524939658217,-33.80102833195577
cnt=0
for z in range(16,21):
    n=2**z; gx=(oldW+180)/360*n*256; X=int(gx//256); col=gx-X*256
    Y0=int((1-m.asinh(m.tan(m.radians(N)))/m.pi)/2*n); Y1=int((1-m.asinh(m.tan(m.radians(S)))/m.pi)/2*n)
    for L in ('uwtint','west_uwtint'):
        for Y in range(Y0,Y1+1):
            p='%s/%d/%d/%d.webp'%(L,z,X,Y)
            if not os.path.exists(TL+p): continue
            t=np.asarray(Image.open(TL+p).convert('RGBA')).copy(); a=t[...,3]
            near=np.zeros(a.shape,bool); near[:,max(0,int(col)-3):min(256,int(col)+4)]=True
            solid=~near&(a>=26)          # colour donors: just outside the edge band, the layer's own tint
            fix=near&(a>0)
            if not fix.any() or not solid.any(): continue
            _,(iy,ix)=nd.distance_transform_edt(~solid,return_indices=True)
            t[fix,:3]=t[iy[fix],ix[fix],:3]
            tilebk.touch(p); Image.fromarray(t,'RGBA').save(TL+p,quality=80,method=4); cnt+=1
print('uw edge tiles fixed',cnt)
