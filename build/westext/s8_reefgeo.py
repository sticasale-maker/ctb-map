import math as m,os,subprocess,numpy as np,cv2,json
z=19;n=2**z
tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-m.asinh(m.tan(m.radians(lat)))/m.pi)/2*n
W,E,N,S=151.2885,151.2945,-33.7970,-33.8010
X0,X1,Y0,Y1=int(tx(W)),int(tx(E)),int(ty(N)),int(ty(S))
rows=[]
for Y in range(Y0,Y1+1):
  r=[]
  for X in range(X0,X1+1):
    f='z19b/%d_%d.jpg'%(X,Y)
    if not os.path.exists(f): subprocess.run(['curl','-s','-A','ctb-map-build/1.0','-o',f,'https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Imagery/MapServer/tile/%d/%d/%d'%(z,Y,X)])
    im=cv2.imread(f); r.append(im if im is not None else np.zeros((256,256,3),np.uint8))
  rows.append(np.hstack(r))
M=np.vstack(rows); cv2.imwrite('nsw19.png',M); json.dump({'X0':X0,'Y0':Y0,'z':z},open('nsw19.json','w'))
ll2p=lambda lon,lat:((tx(lon)-X0)*256,(ty(lat)-Y0)*256)
# 49.jpg control points (image px -> lon,lat)
cp=[((315,985),(151.2905131,-33.7996622)),((1915,1178),(151.293652,-33.800018)),((565,1070),(151.2910214,-33.799816))]
src=np.float32([c[0] for c in cp]); dst=np.float32([ll2p(*c[1]) for c in cp])
A0=cv2.getAffineTransform(src,dst); print(A0)
I=cv2.imread(r'C:/Users/stica/AppData/Local/Temp/claude/6c5b5f204eb7a798/7ae169fb-0766-4e60-addc-54fc53e0095a/images/49.jpg')
Wp=cv2.warpAffine(I,A0,(M.shape[1],M.shape[0]))
def prep(J):
    g=cv2.cvtColor(J,cv2.COLOR_BGR2GRAY).astype(np.float32); g=cv2.GaussianBlur(g,(0,0),1.5)
    gx=cv2.Sobel(g,cv2.CV_32F,1,0);gy=cv2.Sobel(g,cv2.CV_32F,0,1); mm=np.sqrt(gx*gx+gy*gy); return mm/mm.max()
# land region only (south part) for ECC
p0=ll2p(151.2895,-33.7992); p1=ll2p(151.2935,-33.8008)
x0,y0,x1,y1=int(p0[0]),int(p0[1]),int(p1[0]),int(p1[1])
Wc=np.eye(2,3,dtype=np.float32)
cc,Wc=cv2.findTransformECC(prep(M)[y0:y1,x0:x1],prep(Wp)[y0:y1,x0:x1],Wc,cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,300,1e-6),None,5)
print('cc',cc,Wc)
Wi=cv2.invertAffineTransform(Wc)
# full: 49 px -> nsw19 px = shift(x0,y0) * Wi * shift(-x0,-y0) * A0
def H(a): return np.vstack([a,[0,0,1]])
T=np.array([[1,0,x0],[0,1,y0],[0,0,1]])@H(Wi)@np.array([[1,0,-x0],[0,1,-y0],[0,0,1]])@H(A0)
np.save('g49_to_nsw19.npy',T)
R=cv2.warpAffine(I,T[:2],(M.shape[1],M.shape[0]))
cv2.imwrite('g49_chk.jpg',cv2.resize(np.hstack([M,cv2.addWeighted(M,0.5,R,0.5,0)]),None,fx=0.4,fy=0.4))
cv2.imwrite('g49_warp.png',R)
