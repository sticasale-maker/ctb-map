# Underwater style: a depth tint over the painted seabed. Colour and strength follow the 2018 depths,
# so shallow sand stays bright turquoise and the deep edge goes dark blue (owner 18 Dec 2026: "differentiate more between depths").
import json,numpy as np,cv2
from PIL import Image
from scipy import ndimage as nd
Image.MAX_IMAGE_PIXELS=None
B=json.load(open('tex_bounds.json'))
land=np.asarray(Image.open('T_land2.png'))[...,3].astype(np.float32)/255
H,W=land.shape
DJ=json.load(open(r'C:/Users/stica/repos/ctb-map/data/depth_seed2018.json')); DP=cv2.imread(r'C:/Users/stica/repos/ctb-map/data/depth_seed2018.png',0)
bad=DP==255; idx=nd.distance_transform_edt(bad,return_distances=False,return_indices=True)
Df=DP[idx[0],idx[1]].astype(np.float32)*0.1
lo=B['W']+(np.arange(W)+0.5)/W*(B['E']-B['W']); la=B['N']-(np.arange(H)+0.5)/H*(B['N']-B['S'])
mx=((lo-DJ['W'])/(DJ['E']-DJ['W'])*DJ['w']-0.5).astype(np.float32); my=((DJ['N']-la)/(DJ['N']-DJ['S'])*DJ['h']-0.5).astype(np.float32)
MX,MY=np.meshgrid(mx,my)
Dsm=cv2.GaussianBlur(Df,(0,0),4)   # ~8 m: colours blend smoothly between depths (owner 18 Dec 2026)
D=cv2.remap(Dsm,MX,MY,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
D=cv2.GaussianBlur(D,(0,0),15)   # 3 m at 0.2 m/px: no stair-steps from the 2 m source grid
#        depth  colour            alpha
R=[(0,(150,235,225),0.10),(2,(80,200,205),0.22),(4,(40,160,190),0.36),(6,(22,120,170),0.50),(8,(20,100,155),0.56),(11,(16,78,132),0.64),(16,(12,58,108),0.70)]   # deep lightened 18 Dec 2026 (owner)
d=[r[0] for r in R]
rgb=np.stack([np.interp(D,d,[r[1][c] for r in R]) for c in range(3)],-1)
a=np.interp(D,d,[r[2] for r in R])
# gentle bands every 2 m so steps read at a glance (a few % lighter at the shallow side of each band)
a=a*np.clip((0.85-land)/0.5,0,1)
out=np.dstack([rgb,a*255]).clip(0,255).astype(np.uint8)
Image.fromarray(out,'RGBA').save('T_uwtint.png'); print(out.shape, 'depth range',D.min(),D.max())
