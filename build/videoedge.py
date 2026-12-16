# owner 17 Dec 2026: the merge overextended the big patch. Use the video edge for it:
# main patch = cover_final's main patch (what the video saw), interior still full cover
# (single-edge choice of 16 Dec), no rim from merged isolated bits, bays left open.
# West meadow + north clump unchanged from cover_single.
import json,numpy as np
from scipy import ndimage as nd
Z=np.load('patches.npz'); RES=float(Z['res']); m=lambda x:int(round(x/RES))
cf=np.load('cover_final.npy').astype(float); cs=np.load('cover_single.npy').astype(float)
Lf,nf=nd.label(cf>=0.1); Af=nd.sum(np.ones_like(cf),Lf,range(1,nf+1)); M0=Lf==1+int(np.argmax(Af))
Ls,ns=nd.label(cs>=0.1); As=nd.sum(np.ones_like(cs),Ls,range(1,ns+1)); Ms=Ls==1+int(np.argmax(As))
# old main region (with a margin) is replaced; everything else in cover_single kept
zone=nd.binary_dilation(Ms,iterations=m(1.0))
others=np.where(zone,0,cs)
filled=nd.binary_fill_holes(M0)
solid=nd.binary_erosion(filled,iterations=m(0.5))
main=np.where(M0,cf,0); main[solid]=1.0
main=np.maximum(main,nd.gaussian_filter(solid.astype(float),m(0.5)))*filled
main=nd.gaussian_filter(main,m(0.3)); main[main<0.08]=0
c=np.maximum(others,main)
np.save('cover_video.npy',c)
L2,n2=nd.label(c>=0.1); A2=np.sort(nd.sum(np.ones_like(c),L2,range(1,n2+1))*RES*RES)[::-1]
print('main old %.0f m2 -> video %.0f m2'%(Ms.sum()*RES*RES,(main>=0.1).sum()*RES*RES))
print('patches',n2,np.round(A2,1))
