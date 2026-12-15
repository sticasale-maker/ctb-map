import json,math as m,numpy as np,cv2,os,sys
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
B=json.load(open('tex_bounds.json')); RES=B['res']; KX,KY=92505.2,110574.0
def tile_layer(src,name,zooms=range(16,21),rgb=False,q=80):
    im=np.asarray(Image.open(src).convert('RGB' if rgb else 'RGBA'))
    Hp,Wp=im.shape[:2]; cnt=0
    for z in zooms:
        n=2**z
        mpp=156543.03*m.cos(m.radians((B['N']+B['S'])/2))/n; f=max(1.0,mpp/RES)
        src_im=im if f<1.5 else cv2.resize(im,(int(Wp/f),int(Hp/f)),interpolation=cv2.INTER_AREA)
        tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n
        for X in range(int(tx(B['W'])),int(tx(B['E']))+1):
            for Y in range(int(ty(B['N'])),int(ty(B['S']))+1):
                px=(X+(np.arange(256)+0.5)/256); py=(Y+(np.arange(256)+0.5)/256)
                lon=px/n*360-180; lat=np.degrees(np.arctan(np.sinh(np.pi*(1-2*py/n))))
                mx=((lon-B['W'])*KX/RES/(1 if f<1.5 else f)-0.5).astype(np.float32); my=((B['N']-lat)*KY/RES/(1 if f<1.5 else f)-0.5).astype(np.float32)
                MX,MY=np.meshgrid(mx,my)
                interp=cv2.INTER_AREA if False else cv2.INTER_LINEAR
                # pre-shrink for low zooms to avoid aliasing
                scale=(256/(n))*360/ (256) ; t=cv2.remap(src_im,MX,MY,interp,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
                if not rgb and t[...,3].max()==0: continue
                if rgb and (MX.max()<0 or MY.max()<0 or MX.min()>Wp or MY.min()>Hp): continue
                d='web/tiles/%s/%d/%d'%(name,z,X); os.makedirs(d,exist_ok=True)
                Image.fromarray(t).save('%s/%d.webp'%(d,Y),quality=q,method=4); cnt+=1
    print(name,cnt,'tiles',flush=True)
def pyramid(src):
    """low zooms sample a blurred copy so fine texture doesn't alias"""
    return src
if __name__=='__main__':
    for a in sys.argv[1:]:
        nm,rgb=a.split(':') if ':' in a else (a,'')
        tile_layer(('T_%s.png' if not rgb else 'T_%s.jpg')%nm,nm,rgb=bool(rgb))
