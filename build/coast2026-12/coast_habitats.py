"""Run after coast_fix.py: the habitat layer (data/habitats.geojson) stopped at the old coast; this adds the strip up to
the new one, in the classes build/habitats.py uses (reef there is shallower than 3 m: 1, boulders 4, sand 7). Rerunnable."""
import os,json,math as m,numpy as np,cv2
from PIL import Image
from scipy import ndimage as nd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(os.path.dirname(HERE)); Z=19; n=2**Z
T=json.load(open(os.path.join(HERE,'coast_trace.json'))); a,b,c,d=T['window20']; X0,Y0,X1,Y1=a//2,b//2,c//2,d//2
def al(L):
    o=np.zeros(((Y1-Y0+1)*256,(X1-X0+1)*256),np.uint8)
    for x in range(X0,X1+1):
        for y in range(Y0,Y1+1):
            p=os.path.join(ROOT,'tiles',L,str(Z),str(x),'%d.webp'%y)
            if os.path.exists(p): o[(y-Y0)*256:(y-Y0+1)*256,(x-X0)*256:(x-X0+1)*256]=np.asarray(Image.open(p).convert('RGBA'))[...,3]
    return o
F=os.path.join(ROOT,'data','habitats.geojson'); G=json.load(open(F,encoding='utf-8')); G['features']=[f for f in G['features'] if f['properties'].get('add')!='coast2026-12']
px=lambda lo,la:((lo+180)/360*n*256-X0*256,(1-m.asinh(m.tan(m.radians(la)))/m.pi)/2*n*256-Y0*256)
ll=lambda x,y:[round((x+X0*256)/256/n*360-180,7),round(m.degrees(m.atan(m.sinh(m.pi*(1-2*(y+Y0*256)/256/n)))),7)]
sea=al('seabed')>100; cov=np.zeros(sea.shape,np.uint8)
for f in G['features']:
    if f['geometry']['type']=='Polygon': cv2.fillPoly(cov,[np.int32([px(*q) for q in r]) for r in f['geometry']['coordinates']],1)
S=np.zeros(sea.shape,np.uint8); off=np.array([(T['X0']-X0)*256,(T['Y0']-Y0)*256])
for s in T['stretches']: cv2.fillPoly(S,[np.int32(np.array(s['line']+s['offshore'])+off)],1)
cv2.fillPoly(S,[np.int32(np.array([(2560,1660),(2670,1660),(2670,1790),(2560,1790)])+off)],1)   # a square left empty by the 22 Dec patch
gap=sea&(cov==0)&(nd.binary_dilation(S>0,iterations=6))
gap=nd.binary_opening(gap,iterations=3)
C=np.where(al('boulders')>127,4,np.where(al('shore')>127,1,7)).astype(np.uint8); C=cv2.medianBlur(C,15)
NM={1:'Shallow algae, 1-3 m',4:'Barrens / coralline flats',7:'Sand flats'}; mpp=156543.03392*m.cos(m.radians(33.798))/n; k=0
for h,nm in NM.items():
    q=nd.binary_dilation((C==h)&gap,iterations=1).astype(np.uint8)
    for c in cv2.findContours(q,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        A=cv2.contourArea(c)*mpp**2
        if A<12: continue
        r=[ll(float(x),float(y)) for x,y in cv2.approxPolyDP(c,2.0,True)[:,0,:]]
        if len(r)<3: continue
        i=next((j for j,f in enumerate(G['features']) if f['geometry']['type']=='Point'),len(G['features']))
        G['features'].insert(i,{'type':'Feature','properties':{'h':h,'name':nm,'area':round(A),'add':'coast2026-12'},'geometry':{'type':'Polygon','coordinates':[r+[r[0]]]}}); k+=1; print(nm,round(A),'m2')
json.dump(G,open(F,'w',encoding='utf-8')); print(k,'added')
