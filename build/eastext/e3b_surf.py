# east: take the surf out of the illustrated base. Whitewater (bright, grey) connected to the sea within 3 m of the OSM
# coastline is filled with the plain tone of the rock around it, so no white blobs sit on the platforms and
# nothing new is drawn. Writes east_painted.jpg in place (keeps east_painted_raw.jpg).
import numpy as np,cv2,os,sys,shutil
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb east ext")
Image.MAX_IMAGE_PIXELS=None; RES=0.2
NAME=sys.argv[1] if len(sys.argv)>1 else 'east'      # round 3: south too (its NE corner); replaces e3c_southsurf.py
if not os.path.exists(NAME+'_painted_raw.jpg'): shutil.copy(NAME+'_painted.jpg',NAME+'_painted_raw.jpg')
P=np.asarray(Image.open(NAME+'_painted_raw.jpg').convert('RGB')); A=np.load(NAME+'_aerial.npy'); LAND=np.load(NAME+'_land.npy')
s=cv2.GaussianBlur(A,(0,0),2.5).astype(np.int16); L=s.mean(2); sat=s.max(2)-s.min(2)
white=(L>165)&(sat<60)&((s[...,0]-s[...,2])<12)                     # surf: bright, grey or blue-white, never sand-warm
dsea=nd.distance_transform_edt(LAND)*RES                               # metres inland from the OSM sea
white&=dsea<40
white=cv2.morphologyEx(white.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))>0
lab,k=nd.label(white); touch=np.unique(lab[white&(dsea<3)]); touch=touch[touch>0]
W=np.isin(lab,touch); W=cv2.dilate(W.astype(np.uint8),np.ones((9,9),np.uint8))>0
print('surf filled m2 %.0f (on land side %.0f)'%(W.sum()*RES*RES,(W&LAND).sum()*RES*RES))
# fill from the non-surf LAND around it (normalised blur, growing until every hole pixel has a source): plain rock tone
f=4; Ps=cv2.resize(P,(P.shape[1]//f,P.shape[0]//f),interpolation=cv2.INTER_AREA).astype(np.float32)
V=cv2.resize((LAND&~W).astype(np.float32),(Ps.shape[1],Ps.shape[0]),interpolation=cv2.INTER_AREA)
need=cv2.resize(W.astype(np.uint8),(Ps.shape[1],Ps.shape[0]),interpolation=cv2.INTER_NEAREST)>0
F=np.zeros_like(Ps); got=np.zeros(need.shape,bool); sg=1.5/(RES*f)
for _ in range(6):
    den=cv2.GaussianBlur(V,(0,0),sg); num=cv2.GaussianBlur(Ps*V[...,None],(0,0),sg)
    ok=(den>0.05)&~got; F[ok]=num[ok]/den[ok][:,None]; got|=ok
    if got[need].all(): break
    sg*=2
F=cv2.resize(F,(P.shape[1],P.shape[0]),interpolation=cv2.INTER_LINEAR)
G=cv2.resize(got.astype(np.uint8),(P.shape[1],P.shape[0]),interpolation=cv2.INTER_NEAREST)>0   # far out at sea: left as is (under the opaque seabed)
a=cv2.GaussianBlur((W&G).astype(np.float32),(0,0),2)[...,None]
out=(P*(1-a)+F*a).astype(np.uint8); Image.fromarray(out).save(NAME+'_painted.jpg',quality=92)

