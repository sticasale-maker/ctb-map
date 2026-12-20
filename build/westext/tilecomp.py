# offline render of the map's Natural style from the tiles on disk (no labels), for exact same-extent comparisons
import sys,os,math as m,numpy as np
from PIL import Image
W_,E_,N_,S_,w,h,z,out=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7]),sys.argv[8]
style=sys.argv[9] if len(sys.argv)>9 else 'nat'
T=os.environ.get('TILES','C:/Users/stica/repos/ctb-map/tiles/')
n=2**z; tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n
X0,X1,Y0,Y1=int(tx(W_)),int(tx(E_)),int(ty(N_)),int(ty(S_))
L=['painted','west_painted','seabed','west_seabed','deepreef','kelp','shore','fringe','boulders','seagrass']
if style=='uw': L+=['uwtint','west_uwtint']
canvas=Image.new('RGBA',((X1-X0+1)*256,(Y1-Y0+1)*256),(0,0,0,255))
for l in L:
    for X in range(X0,X1+1):
        for Y in range(Y0,Y1+1):
            f=T+'%s/%d/%d/%d.webp'%(l,z,X,Y)
            if os.path.exists(f):
                t=Image.open(f).convert('RGBA'); canvas.alpha_composite(t,((X-X0)*256,(Y-Y0)*256))
x0=(tx(W_)-X0)*256;x1=(tx(E_)-X0)*256;y0=(ty(N_)-Y0)*256;y1=(ty(S_)-Y0)*256
canvas.crop((int(x0),int(y0),int(x1),int(y1))).convert('RGB').resize((w,h),Image.LANCZOS).save(out)
