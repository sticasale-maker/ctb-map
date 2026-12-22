# round 4 report: old map coast (T_land2 edge facing the sea, after the round-4 fix) vs the OSM coastline; stretches > 10 m off
import json,numpy as np,cv2
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
from scipy import ndimage as nd
T=json.load(open('tex_bounds.json')); RES=0.2; KX,KY=92505.2,110574.0
C='C:/Users/stica/AppData/Local/Temp/claude/s/229255366949/scratchpad/ctbmap/'
la=np.asarray(Image.open(C+'T_land2.png'))[...,3]>127; H,W=la.shape
FB=json.load(open('fix_bounds.json')); fl=np.load('fix_land.npy'); x0,y0=FB['x0'],FB['y0']
sub=la[y0:y0+fl.shape[0],x0:x0+fl.shape[1]]; la[y0:y0+fl.shape[0],x0:x0+fl.shape[1]]=sub&fl
lab,_=nd.label(~la); sea=lab==lab[5,W-5]
edge=sea&nd.binary_dilation(~sea)&nd.binary_erosion(np.ones_like(sea),iterations=3)   # not the box border
edge&=nd.binary_dilation(la,iterations=1)
bar=np.zeros((H,W),np.uint8)
px=lambda lon,lat:((lon-T['W'])*KX/RES,(T['N']-lat)*KY/RES)
for e in json.load(open('osmland/land.json',encoding='utf-8'))['elements']:
    if e.get('tags',{}).get('natural')=='coastline':
        pts=np.round(np.array([px(p['lon'],p['lat']) for p in e['geometry']])).astype(np.int32); cv2.polylines(bar,[pts],False,1,1)
d=nd.distance_transform_edt(bar==0)*RES
# side: is the old edge seaward (old land too big) or landward of OSM?  OSM land side via flood from the sea corner
ol,_=nd.label(bar==0); osea=ol==ol[5,W-5]
off=edge&(d>10)
print('old coast px',edge.sum(),'median offset %.1f m p90 %.1f'%(np.median(d[edge]),np.percentile(d[edge],90)))
L,n=nd.label(nd.binary_dilation(off,iterations=25)&edge|off, structure=np.ones((3,3)))
L,n=nd.label(nd.binary_dilation(off,iterations=25)); rows=[]
for i in range(1,n+1):
    sel=(L==i)&off
    if sel.sum()<50: continue    # < 10 m of coast
    ys,xs=np.nonzero(sel); dd=d[sel]
    side='old land seaward of OSM (too much land)' if (~osea[ys,xs]).mean()<0.5 else 'old land landward of OSM (too little land)'
    cy,cx=int(np.median(ys)),int(np.median(xs))
    rows.append((dd.max(),len(ys)*RES,T['N']-cy*RES/KY,T['W']+cx*RES/KX,T['N']-ys.max()*RES/KY,T['N']-ys.min()*RES/KY,T['W']+xs.min()*RES/KX,T['W']+xs.max()*RES/KX,np.median(dd),side))
for r in sorted(rows,reverse=True): print('max %.0f m median %.0f m, ~%.0f m of coast, centre %.5f,%.5f (lat %.5f..%.5f lon %.5f..%.5f) %s'%(r[0],r[8],r[1],r[2],r[3],r[4],r[5],r[6],r[7],r[9]))
v=np.load('r4/tex_aerial.npy').copy(); v[nd.binary_dilation(bar>0,iterations=2)]=(255,0,0); v[nd.binary_dilation(edge,iterations=2)]=(255,255,0); v[nd.binary_dilation(off,iterations=3)]=(255,0,255)
cv2.imwrite('r4/v_coastcheck.jpg',cv2.cvtColor(cv2.resize(v,None,fx=0.25,fy=0.25,interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2BGR))
# ---- the same against the aerial waterline (open water: blue over red; whitewater), whole old box
A=np.load('r4/tex_aerial.npy').astype(np.float32); a=cv2.GaussianBlur(A,(0,0),1.5); R_,G_,B_=a[...,0],a[...,1],a[...,2]
mx=a.max(2); mn=a.min(2)
wsea=((mn>150)&((mx-mn)<60))|((B_>R_+12)&(G_>R_))
wsea=cv2.morphologyEx(wsea.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))).astype(bool)
l2,_=nd.label(wsea); wsea=l2==l2[5,W-5]
hol=nd.binary_fill_holes(wsea)&~wsea; hl,nh=nd.label(hol); sz=nd.sum(hol,hl,range(1,nh+1)); wsea|=np.isin(hl,np.nonzero(sz<1000)[0]+1)
wsea=cv2.GaussianBlur(wsea.astype(np.float32),(0,0),5.0)>0.5
wb=wsea&nd.binary_dilation(~wsea)
dA=nd.distance_transform_edt(~wb)*RES
offA=edge&(dA>10)
print('vs aerial: median offset %.1f m p90 %.1f'%(np.median(dA[edge]),np.percentile(dA[edge],90)))
L,n=nd.label(nd.binary_dilation(offA,iterations=25)); rows=[]
for i in range(1,n+1):
    sel=(L==i)&offA
    if sel.sum()<50: continue
    ys,xs=np.nonzero(sel); dd=dA[sel]
    side='old land seaward of the aerial waterline' if wsea[ys,xs].mean()>0.5 else 'old land landward of the aerial waterline'
    rows.append((dd.max(),np.median(dd),len(ys)*RES,T['N']-np.median(ys)*RES/KY,T['W']+np.median(xs)*RES/KX,T['N']-ys.max()*RES/KY,T['N']-ys.min()*RES/KY,T['W']+xs.min()*RES/KX,T['W']+xs.max()*RES/KX,side))
for r in sorted(rows,reverse=True): print('AERIAL max %.0f m median %.0f m, ~%.0f px-m, centre %.5f,%.5f (lat %.5f..%.5f lon %.5f..%.5f) %s'%r)
v=A.astype(np.uint8).copy(); v[nd.binary_dilation(wb,iterations=2)]=(0,255,255); v[nd.binary_dilation(edge,iterations=2)]=(255,255,0); v[nd.binary_dilation(offA,iterations=3)]=(255,0,255)
cv2.imwrite('r4/v_coastcheck_aerial.jpg',cv2.cvtColor(cv2.resize(v,None,fx=0.25,fy=0.25,interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2BGR))
