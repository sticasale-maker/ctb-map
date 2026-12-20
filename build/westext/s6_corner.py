# South Steyne corner, traced by hand (owner 20 Dec 2026). Points are z20 NSW aerial pixels (corner_z20.json);
# the ramp and forecourt were checked against the owner's Google Earth screenshot, used for tracing only.
import json,os,numpy as np,cv2
from geo import px2grid,px2ll
if not os.path.exists('land_classes_v2_auto.npy'): np.save('land_classes_v2_auto.npy',np.load('land_classes_v2.npy'))
K=np.load('land_classes_v2_auto.npy').copy(); Hp,Wp=K.shape
def poly(pts):
    g=np.array([px2grid(x,y) for x,y in pts],np.float32); m=np.zeros((Hp,Wp),np.uint8)
    cv2.fillPoly(m,[np.round(g*4).astype(np.int32)],1,lineType=cv2.LINE_8,shift=2); return m.astype(bool)
# ramp, boulder band and wall end from the owner's high-res Google Earth view (2.jpg, tracing only), fitted to the
# NSW aerial by ECC on the forecourt, club and stairs (g2a.py); path and railing stay on the NSW orthophoto
# z21 view (552x575 screen frame) in which 2.jpg was projected through the ECC fit (gcrop.py) and traced
import math as _m, json as _j
_C=_j.load(open('corner_z20.json')); _n=2**20*256
_W,_E,_N,_S=151.29044137895107,151.29105828702453,-33.799213076710224,-33.79974745250504
def scr(x,y):
    lon=_W+x/552*(_E-_W); lat=_N+y/575*(_S-_N)
    return ((lon+180)/360*_n-_C['X0']*256, (1-_m.asinh(_m.tan(_m.radians(lat)))/_m.pi)/2*_n-_C['Y0']*256)
S_=lambda pts:[scr(x,y) for x,y in pts]
RAMP=S_([(250,220),(300,240),(292,267),(277,290),(260,310),(240,327),(215,340),(182,349),(175,332),(167,315),(205,291),(230,262)])
NORTH=S_([(182,349),(215,340),(240,327),(260,310),(277,290),(292,267),(300,240)])           # ramp's east wall, SW to NE
PAVE_N=S_([(190,352),(250,337),(270,317),(310,289),(350,275),(380,252),(410,225),(470,188),(560,135)])   # boulders | promenade
PAVE_S=S_([(560,205),(500,250),(450,285),(400,322),(350,355),(290,388)])                   # promenade | garden
BOULD_N=S_([(560,85),(470,130),(400,165),(350,195),(310,215),(300,240)])                    # sea | boulders
RAIL=S_([(100,362),(250,355),(290,342),(325,325),(375,290),(450,220),(560,140)])
LOOSE=[S_([(x-4,y-3),(x+4,y-3),(x+5,y+3),(x-4,y+4)]) for x,y in ((292,212),(305,203),(318,226),(330,205),(278,214))]
# Marine Parade: ONE path of constant width, railing on its sea side (owner 20 Dec 2026: "a single path,
# it does not get wider and does not have plants in the middle"). South edge = the railing line offset 55 screen px.
def _off(pts,d):
    p=np.array(pts,float); out=[]
    for i in range(len(p)):
        a=p[max(i-1,0)]; b=p[min(i+1,len(p)-1)]; t=(b-a)/np.hypot(*(b-a)); out.append(tuple(p[i]+d*np.array([-t[1],t[0]])))
    return out
RAILS=[(150,358),(250,355),(290,342),(325,325),(375,290),(450,220),(560,140)]
PSOUTH=_off(RAILS,55)
PATH=S_(RAILS)+S_(PSOUTH[::-1])
P=dict(
 sand=[(700,470)]+S_([(200,0),(250,220)])+RAMP[-1:]+RAMP[-2:-1][::-1]+[(998,601),(940,606),(890,606),(840,602),(790,595),(740,575),(700,558)],
 prom=[(600,505),(640,525),(690,555),(740,575),(790,595),(840,602),(890,606),(940,606),(998,601)]+S_([(167,315),(175,332),(182,349),(190,352)])+[(1062,682),(940,690),(830,682),(660,680),(600,600)],
 forecourt=[(747,587),(790,596),(840,603),(890,607),(940,607),(998,601)]+S_([(167,315),(175,332),(182,349),(150,352)])+[(940,641),(939,680),(832,680),(805,650),(765,610)],
 ramp=RAMP,
 sea=S_([(250,220),(300,240)]+[p for p in _off(RAILS,-50) if p[0]>320]+[(600,60),(600,-40),(240,-40)]),
 rock=NORTH+S_([p for p in _off(RAILS,-55) if p[0]>320])+S_(RAILS[::-1][:-1])+S_([(215,345),(190,352)]),
 path=PATH,
 bush=S_([p for p in PSOUTH if p[0]>=280])+S_([p for p in _off(RAILS,105) if p[0]>=280][::-1]),
 stairs=[(1080,692),(1210,662),(1215,673),(1085,703)])
M={k:poly(v) for k,v in P.items()}
K[M['sand']&(K>0)]=3
K[M['prom']&np.isin(K,[3,4,7,8,10,11])]=6
K[M['forecourt']]=12
K[M['sea']]=0
K[M['rock']]=15
for q in LOOSE: K[poly(q)]=15
K[M['bush']&np.isin(K,[2,3,4,6,7,8,10,11])]=1
K[M['path']]=8
K[M['stairs']]=14
K[M['ramp']]=13
np.save('land_classes_v2.npy',K)
L=dict(wall=[(640,525),(690,555),(740,575),(790,595),(840,602),(890,606),(940,606),(958,608),(996,599)],
       rail=RAIL,
       ramp_w=RAMP[-4:]+RAMP[:1],ramp_e=NORTH,
       ramp_axis=[scr(178,333),scr(275,230)])
json.dump({k:[[float(c) for c in px2grid(x,y)] for x,y in v] for k,v in L.items()},open('corner_lines.json','w'))
c=np.array(cv2.moments(np.array(P['ramp'],np.float32)) and [cv2.moments(np.array(P['ramp'],np.float32))[k] for k in ('m10','m01')])/cv2.moments(np.array(P['ramp'],np.float32))['m00']; lon,lat=px2ll(*c); print('ramp centre %.6f, %.6f'%(lat,lon))
for k in ('ramp','forecourt','stairs'): print(k,int(M[k].sum()*0.04),'m2')
