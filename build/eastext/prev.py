# render a lon/lat window from tile dirs (stacked in order) at zoom z -> png
import sys,math,os,numpy as np
from PIL import Image
TL='C:/Users/stica/repos/ctb-map/tiles/'
def render(layers,z,W,E,N,S,out,bg=(0,0,0)):
    n=2**z; tx=lambda lon:(lon+180)/360*n*256; ty=lambda lat:(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*n*256
    x0,x1,y0,y1=int(tx(W)),int(tx(E)),int(ty(N)),int(ty(S))
    im=Image.new('RGBA',(x1-x0,y1-y0),bg+(255,))
    for L in layers:
        for X in range(x0//256,x1//256+1):
            for Y in range(y0//256,y1//256+1):
                p=TL+'%s/%d/%d/%d.webp'%(L,z,X,Y)
                if os.path.exists(p):
                    t=Image.open(p).convert('RGBA'); c=Image.new('RGBA',im.size,(0,0,0,0)); c.paste(t,(X*256-x0,Y*256-y0)); im.alpha_composite(c)
    im.convert('RGB').save(out); return im.size
if __name__=='__main__':
    a=sys.argv; print(render(a[1].split(','),int(a[2]),*map(float,a[3:7]),a[7]))
