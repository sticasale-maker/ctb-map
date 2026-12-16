import json,base64,io,urllib.request,urllib.parse,numpy as np,time
from PIL import Image
from scipy.spatial import cKDTree
S='https://mapprod2.environment.nsw.gov.au/arcgis/rest/services/Coastal_Marine/NSW_Marine_Lidar_Bathymetry_Data_2018/MapServer'
d=json.load(urllib.request.urlopen(S+'/legend?f=json'))
L=[l for l in d['layers'] if l['layerId']==2][0]['legend']
ramp=np.vstack([np.array(Image.open(io.BytesIO(base64.b64decode(x['imageData']))).convert('RGB'))[:,10] for x in L]).astype(np.float32)
t=np.linspace(0,len(ramp)-1,4000); R=np.array([np.interp(t,np.arange(len(ramp)),ramp[:,k]) for k in range(3)]).T
a=np.array(Image.open('dem.png').convert('RGBA')).astype(np.float32); ok=a[...,3]>200
T=np.full(a.shape[:2],np.nan,np.float32); _,idx=cKDTree(R).query(a[...,:3][ok]); T[ok]=idx/4000.
W,E,So,N=151.2890,151.3020,-33.8030,-33.7935; h,w=T.shape
rng=np.random.default_rng(1); pts=[]
cand=np.argwhere(ok); sel=cand[rng.choice(len(cand),130,replace=False)]
for i,j in sel:
    lo=W+(j+.5)/w*(E-W); la=N-(i+.5)/h*(N-So)
    q=urllib.parse.urlencode(dict(geometry=json.dumps({'x':lo,'y':la}),geometryType='esriGeometryPoint',sr=4326,layers='all:2',tolerance=0,mapExtent=f'{W},{So},{E},{N}',imageDisplay=f'{w},{h},96',f='json'))
    r=json.load(urllib.request.urlopen(S+'/identify?'+q))['results']
    if r and r[0]['attributes']['Pixel Value'] not in ('NoData',''): pts.append((T[i,j],float(r[0]['attributes']['Pixel Value'])))
    time.sleep(0.15)
P=np.array(pts); np.save('calib_pts.npy',P)
from sklearn.isotonic import IsotonicRegression
ir=IsotonicRegression(increasing=False,out_of_bounds='clip').fit(P[:,0],P[:,1])
pred=ir.predict(P[:,0]); print('n',len(P),'resid rms %.2f  max %.2f'%(np.sqrt(((pred-P[:,1])**2).mean()),np.abs(pred-P[:,1]).max()))
dep=np.full(T.shape,np.nan,np.float32); dep[ok]=ir.predict(T[ok]); np.save('dem_cal.npy',dep)
