# owner 17 Dec 2026: west meadow on the video edge too (only seagrass the camera saw, gaps <4 m bridged
# only where the camera did not see sand). Main patch and north clump unchanged.
import numpy as np
from scipy import ndimage as nd
Z=np.load('patches.npz'); RES=float(Z['res'])
cv=np.load('cover_video_before_west.npy').astype(float); cf=np.load('cover_final.npy').astype(float); prop=np.load('west_prop.npy')
L,n=nd.label(cv>=0.1); A=nd.sum(np.ones_like(cv),L,range(1,n+1)); o=np.argsort(A)[::-1]
west=L==o[1]+1; zone=nd.binary_dilation(west,iterations=int(1/RES))
g=(cf>=0.1)&prop
sm=nd.gaussian_filter(np.where(g,cf,0),2/RES)/np.maximum(nd.gaussian_filter(g.astype(float),2/RES),1e-3)
w=np.where(g,cf,np.where(prop,np.clip(sm,0.15,1),0))
w=nd.gaussian_filter(w,int(round(0.3/RES)))*nd.binary_dilation(prop,iterations=1); w[w<0.08]=0
c=np.where(zone,0,cv); c=np.maximum(c,w)
np.save('cover_video.npy',c)
L2,n2=nd.label(c>=0.1); A2=np.sort(nd.sum(np.ones_like(c),L2,range(1,n2+1))*RES*RES)[::-1]
print('west %.0f -> %.0f m2'%(west.sum()*RES*RES,((w>=0.1)).sum()*RES*RES)); print('patches',n2,np.round(A2[:8],1))
