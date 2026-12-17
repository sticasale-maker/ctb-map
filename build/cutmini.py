import sys,numpy as np,cv2
from PIL import Image
import json
src,out=sys.argv[1],sys.argv[2]
im=np.asarray(Image.open(src).convert('RGB'))
P=np.array(json.loads(sys.argv[3])) if len(sys.argv)>3 else np.array([(110,370),(160,312),(300,268),(520,246),(800,252),(930,330),(968,420),(985,560),(965,700),(905,785),(862,870),(780,940),(680,978),(560,978),(470,932),(400,852),(338,772),(258,700),(198,600),(148,480)],np.int32)
m=np.zeros(im.shape[:2],np.uint8); P=P.astype(np.int32); cv2.fillPoly(m,[P],255); m=cv2.GaussianBlur(m,(0,0),5)
# lift the haze a little so it reads on a small marker
f=im.astype(np.float32); f=(f-f.mean((0,1)))*1.35+f.mean((0,1))+8
rgba=np.dstack([f.clip(0,255).astype(np.uint8),m])
x,y,w,h=cv2.boundingRect(P); c=rgba[y-8:y+h+8,x-8:x+w+8]
Image.fromarray(c,'RGBA').resize((240,int(240*c.shape[0]/c.shape[1])),Image.LANCZOS).save(out,quality=90)
print(c.shape)
