import json,math as m,numpy as np,cv2,sys
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, r"C:\Users\stica"); import heavyq; heavyq.hold("ctb land paint")
Image.MAX_IMAGE_PIXELS=None
B=json.load(open('tex_bounds.json')); RES=B['res']
K=np.load('land_classes.npy'); A=np.load('land_aerial.npy').astype(np.float32); Hp,Wp=K.shape
LAND=(K>0)&(K!=11)
dw=(nd.distance_transform_edt(K>0)*RES).astype(np.float32)
def noise(scale_m,oct=4,seed=0):
    r=np.random.default_rng(seed); out=np.zeros((Hp,Wp),np.float32); amp=1; tot=0; s=scale_m/RES
    for o in range(oct):
        ss=max(2,int(s/(2**o))); h,w=Hp//ss+3,Wp//ss+3
        out+=amp*cv2.resize(r.random((h,w)).astype(np.float32),(w*ss,h*ss),interpolation=cv2.INTER_CUBIC)[:Hp,:Wp]; tot+=amp; amp*=0.5
    return out/tot
def hill(h,z=1.0):
    gy,gx=np.gradient(h*z); sl=np.pi/2-np.arctan(np.hypot(gx,gy)); asp=np.arctan2(-gx,gy); a=m.radians(315); al=m.radians(40)
    return np.clip(np.sin(al)*np.sin(sl)+np.cos(al)*np.cos(sl)*np.cos(a-asp),0,1).astype(np.float32)
def cells(mask,density,rmin,rmax,seed):
    r=np.random.default_rng(seed); seeds=np.ones((Hp,Wp),np.uint8); ys,xs=np.nonzero(mask[::2,::2]); ys*=2; xs*=2
    k=max(1,int(mask.sum()*RES*RES*density)); pick=r.integers(0,len(xs),k); seeds[ys[pick],xs[pick]]=0
    dist,lab=cv2.distanceTransformWithLabels(seeds,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    N=k+1; Rr=(rmin+(rmax-rmin)*r.random(N+1)).astype(np.float32); cv_=r.random(N+1).astype(np.float32)
    return dist*RES,Rr[lab-1],cv_[lab-1]
out=np.zeros((Hp,Wp,3),np.float32); H=np.zeros((Hp,Wp),np.float32)
n1=noise(2,3,1); n2=noise(0.6,2,2); n3=noise(12,3,3)
# 10 garden / 2 grass
lawn=np.array([138,168,96],np.float32)*(0.9+0.15*n1+0.08*n2)[...,None]
out[(K==10)|(K==2)]=lawn[(K==10)|(K==2)]
stripes=(np.sin(np.arange(Wp)[None,:]*RES*m.pi/1.5)*0.03+1)
g2=K==2; out[g2]=(np.array([150,184,102],np.float32)*(0.95+0.1*n2)[...,None]*stripes[...,None])[g2]
# 3 sand with a wet edge
sand=np.array([238,224,186],np.float32)*(0.95+0.06*n2+0.05*n3)[...,None]
wet=np.clip(1-dw/4.0,0,1)[...,None]; sand=sand*(1-0.18*wet)
out[K==3]=sand[K==3]
# 4 sandstone platforms: ledges, the aerial's own cracks and pools, darker wet rock at the water
La=cv2.GaussianBlur(A.mean(2),(0,0),1.0); Lm=cv2.GaussianBlur(A.mean(2),(0,0),15)+1
struct=np.clip(La/Lm,0.55,1.5)**0.7
ledge=(dw+noise(5,3,4)*4+noise(1.2,2,11)*1.2)/1.1; step=np.floor(ledge); frac=ledge-step
terr=step*0.35+np.clip(frac*4,0,1)*0.12
rk=K==4; H[rk]=terr[rk]
tone=(np.sin(step*2.1)*0.06+1)[...,None]
rock=np.array([206,170,120],np.float32)*tone*(0.85+0.25*noise(3,4,6))[...,None]*struct[...,None]
rim=np.clip(1-frac*5,0,1)[...,None]; rock*=1-0.18*rim                   # dark lip on each ledge
wetr=np.clip(1-(dw-0.5)/3.0,0,1)[...,None]
rock=rock*(1-0.42*wetr)+np.array([60,62,46],np.float32)*0.42*wetr*np.clip(1-(dw-0.5)/1.5,0,1)[...,None]
out[rk]=rock[rk]
# 6 pavement 7 road 8 path 9 pool
out[K==6]=(np.array([206,201,191],np.float32)*(0.95+0.06*n2)[...,None])[K==6]
road=K==7; out[road]=(np.array([102,104,110],np.float32)*(0.96+0.06*n2)[...,None])[road]
kerb=road&(nd.binary_dilation(~road,iterations=2)); out[kerb]=np.array([190,188,182])
out[K==8]=(np.array([234,226,206],np.float32)*(0.97+0.04*n2)[...,None])[K==8]
pool=K==9; out[pool]=np.array([96,200,214]); rim=pool&nd.binary_dilation(~pool,iterations=2); out[rim]=np.array([240,240,236])
# 1 bush: tree crowns
bu=(K==1)|((K==10)&(noise(4,2,8)>0.62))
d,R,cv_=cells(bu,0.14,1.0,2.6,9)
h=np.clip(1-(d/R)**2,0,1)**0.6*(bu)
Ht=h*3.0; H=np.maximum(H,Ht)
pal=np.array([[56,92,46],[70,106,52],[46,80,40],[86,116,60],[62,98,58]],np.float32)
tree=pal[(cv_*5).astype(int)%5]*(0.9+0.2*n2)[...,None]
tree[h<0.05]=np.array([34,54,30])
out[bu]=tree[bu]
# 5 roofs: one flat colour per building from the aerial, bevel and height
rf=K==5; lab,nr=nd.label(rf)
if nr:
    mean=np.array([nd.median(A[...,c],lab,range(1,nr+1)) for c in range(3)]).T
    lum=mean.mean(1,keepdims=True); col=lum+(mean-lum)*1.8              # stronger colour than the hazy photo
    col=np.clip(col*1.08+8,40,240)
    rc=np.vstack([[0,0,0],col])[lab]
    din=nd.distance_transform_edt(rf)*RES; bev=np.clip(din/0.8,0,1)
    H=np.maximum(H,rf*(5+bev*1.0))
    out[rf]=rc[rf]*(0.92+0.06*n2[rf])[:,None]
# light and shadows from the height field
hs=hill(cv2.GaussianBlur(H,(0,0),1.0),z=2.5)
lit=(0.62+0.55*hs)
sh=np.zeros_like(H)
for k in range(1,26):                                    # cast shadow toward the SE
    sh=np.maximum(sh,np.roll(np.roll(H,k,0),k,1)-k*RES*1.0)
shadow=np.clip(sh-H,0,3)/3
out=out*lit[...,None]*(1-0.45*shadow)[...,None]
out=cv2.GaussianBlur(out,(0,0),0.5)
soft=np.isin(K,[3,4])
alpha=LAND.astype(np.float32)
fade=np.clip((dw-0.2)/(1.2+1.0*noise(3,2,12)),0,1)**0.8
alpha=np.where(soft,alpha*fade,alpha)
alpha=cv2.GaussianBlur(alpha,(0,0),1.5)
Image.fromarray(np.dstack([np.clip(out,0,255).astype(np.uint8),(alpha*255).astype(np.uint8)])).save('T_land.png')
# new illustrated base: painted aerial (sea, surf) under the drawn land
base=Image.open('T_painted.jpg').convert('RGBA'); base.alpha_composite(Image.open('T_land.png')); base.save('T_paintedA.png')
w,h_=base.size; base.convert('RGB').crop((int(w*.55),int(h_*.6),int(w*.95),int(h_*1.0))).save('land_crop.jpg',quality=88)
base.convert('RGB').crop((0,int(h_*.6),int(w*.3),int(h_*1.0))).save('land_crop2.jpg',quality=88)
print('done')
