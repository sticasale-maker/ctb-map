# round 4: NSW z19 aerial resampled onto the OLD box grid (tex, 0.2 m) for the whole tex box -> r4/tex_aerial.npy
import sys,json,math,numpy as np,cv2,os
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb east ext")
T=json.load(open('tex_bounds.json')); RES=0.2; KX,KY=92505.2,110574.0
Wp=round((T['E']-T['W'])*KX/RES); Hp=round((T['N']-T['S'])*KY/RES)
z=19;n=2**z
tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2*n
X0,X1=int(tx(T['W'])),int(tx(T['E'])); Y0,Y1=int(ty(T['N'])),int(ty(T['S']))
M=np.zeros(((Y1-Y0+1)*256,(X1-X0+1)*256,3),np.uint8)
for X in range(X0,X1+1):
  for Y in range(Y0,Y1+1):
    f='tiles/%d_%d_%d.jpg'%(z,X,Y)
    if not os.path.exists(f):
      import urllib.request,time
      u='https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Imagery/MapServer/tile/%d/%d/%d'%(z,Y,X)
      open(f,'wb').write(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'ctb-map-build'}),timeout=30).read()); time.sleep(0.05)
    M[(Y-Y0)*256:(Y-Y0+1)*256,(X-X0)*256:(X-X0+1)*256]=cv2.imread(f)[...,::-1]
lon=T['W']+(np.arange(Wp)+0.5)*RES/KX; lat=T['N']-(np.arange(Hp)+0.5)*RES/KY
MX=((tx(lon)-X0)*256-0.5).astype(np.float32); MY=((ty(lat)-Y0)*256-0.5).astype(np.float32)
GX,GY=np.meshgrid(MX,MY)
A=cv2.remap(M,GX,GY,cv2.INTER_LINEAR); np.save('r4/tex_aerial.npy',A); print(A.shape)
