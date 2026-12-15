import math,urllib.request,io,json,os,numpy as np,cv2,time
from PIL import Image
from scipy import ndimage as nd
G=json.load(open('georef_gps.json'))
def ll(x,y):
    e=G['a']*x+G['b']*y+G['tx']; n=G['b']*x-G['a']*y+G['ty']; return G['lon0']+e/G['kx'], G['lat0']+n/G['ky']
def inv(lon,lat):  # lon/lat -> pdf pt
    e=(lon-G['lon0'])*G['kx']; n=(lat-G['lat0'])*G['ky']; e-=G['tx']; n-=G['ty']; a,b=G['a'],G['b']; d=a*a+b*b
    return (a*e+b*n)/d, (b*e-a*n)/d
lons,lats=zip(*[ll(x,y) for x in (0,2528) for y in (0,1744)])
W_,E_,S_,N_=min(lons),max(lons),min(lats),max(lats); print('extent',W_,E_,S_,N_)
z=19; n=2**z
tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*n
x0,x1=int(tx(W_)),int(tx(E_)); y0,y1=int(ty(N_)),int(ty(S_))
os.makedirs('tiles',exist_ok=True); mosaic=Image.new('RGB',((x1-x0+1)*256,(y1-y0+1)*256))
for X in range(x0,x1+1):
    for Y in range(y0,y1+1):
        f='tiles/%d_%d_%d.jpg'%(z,X,Y)
        if not os.path.exists(f):
            u='https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Imagery/MapServer/tile/%d/%d/%d'%(z,Y,X)
            open(f,'wb').write(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'ctb-map-build'}),timeout=30).read()); time.sleep(0.05)
        mosaic.paste(Image.open(f),((X-x0)*256,(Y-y0)*256))
print('tiles',(x1-x0+1)*(y1-y0+1))
# georef of mosaic pixels (web mercator)
Wm,Hm=mosaic.size
lonpx=lambda px:(x0+px/256)/n*360-180
latpx=lambda py:math.degrees(math.atan(math.sinh(math.pi*(1-2*(y0+py/256)/n))))
# land mask from the map classification, sampled per mosaic pixel
cls=np.load('cls.npy'); land=cls==6
land=nd.binary_opening(land,iterations=3); lab,k=nd.label(land); sz=nd.sum(land,lab,range(1,k+1)); land=np.isin(lab,1+np.flatnonzero(sz>20000)); land=nd.binary_fill_holes(land)
lab,k=nd.label(land); edge=set(np.unique(lab[-3:,:]))|set(np.unique(lab[:,-3:]))|set(np.unique(lab[:,:3])); edge.discard(0)
land=np.isin(lab,list(edge)); land[:int(600*1.5),:]=False
np.save('landmask.npy',land)
LON=np.array([lonpx(p) for p in range(Wm)]); LAT=np.array([latpx(p) for p in range(Hm)])
LO,LA=np.meshgrid(LON,LAT); PX,PY=inv(LO,LA); I=(PY*1.5).astype(int); J=(PX*1.5).astype(int)
ok=(I>=0)&(I<land.shape[0])&(J>=0)&(J<land.shape[1]); M=np.zeros((Hm,Wm),bool); M[ok]=land[I[ok],J[ok]]
M=cv2.GaussianBlur(M.astype(np.float32),(0,0),2)
np.save('landM.npy',M)
img=np.asarray(mosaic)
b=img.copy()
for _ in range(3): b=cv2.bilateralFilter(b,9,40,7)
f=b.astype(float)/255; f=f**0.75                                   # lift shadows
hsv=cv2.cvtColor((f*255).astype(np.uint8),cv2.COLOR_RGB2HSV).astype(float); hsv[...,1]*=1.15
f=cv2.cvtColor(np.clip(hsv,0,255).astype(np.uint8),cv2.COLOR_HSV2RGB).astype(float)
st=(np.round(f/24)*24)*0.55+f*0.45                                  # soft posterise = painted look
gray=cv2.cvtColor(b,cv2.COLOR_RGB2GRAY); e=cv2.Canny(gray,60,140); e=cv2.GaussianBlur(e.astype(np.float32),(0,0),0.8)/255
st=st*(1-0.35*e[...,None])
Image.fromarray(np.clip(st,0,255).astype(np.uint8)).save('illustrated_full.jpg',quality=88)
water=np.array([150,205,235],float)
out=st*M[...,None]+water*(1-M[...,None])
Image.fromarray(out.astype(np.uint8)).save('illustrated.jpg',quality=86)
json.dump({'nw':[lonpx(0),latpx(0)],'se':[lonpx(Wm),latpx(Hm)]},open('illustrated_bounds.json','w'))
Image.fromarray(out.astype(np.uint8)).resize((Wm//4,Hm//4)).save('illustrated_s.jpg')
print(mosaic.size)
