import math as m,os,subprocess,numpy as np,cv2,json
z=20;n=2**z
tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n
W,E,N,S=151.2893,151.2912,-33.7990,-33.8000
X0,X1,Y0,Y1=int(tx(W)),int(tx(E)),int(ty(N)),int(ty(S))
rows=[]
for Y in range(Y0,Y1+1):
  r=[]
  for X in range(X0,X1+1):
    f='z20/%d_%d.jpg'%(X,Y)
    if not os.path.exists(f): subprocess.run(['curl','-s','-A','ctb-map-build/1.0','-o',f,'https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Imagery/MapServer/tile/%d/%d/%d'%(z,Y,X)])
    im=cv2.imread(f); r.append(im if im is not None else np.zeros((256,256,3),np.uint8))
  rows.append(np.hstack(r))
M=np.vstack(rows); cv2.imwrite('corner_z20.png',M)
json.dump({'X0':X0,'Y0':Y0,'z':z},open('corner_z20.json','w')); print(M.shape)
