# Pocillopora aliciae transect inset from the hand-drawn map (CTB.pdf, Drive VIZ/MAPS/CTB):
# rock slabs, grey boulders, kelp patches, the coral colonies (green dots) and the dashed site circle,
# carried over as vectors -> data/pocillopora_detail.geojson.  Run: python build/pocillopora_detail.py <CTB.pdf>
import sys,json,pymupdf as fitz
G=json.load(open('build/georef_gps.json'))
def ll(x,y):
    e=G['a']*x+G['b']*y+G['tx']; n=G['b']*x-G['a']*y+G['ty']
    return [round(G['lon0']+e/G['kx'],8),round(G['lat0']+n/G['ky'],8)]
p=fitz.open(sys.argv[1])[0]; box=fitz.Rect(2190,945,2345,1080)
KIND={(0.05,0.55,0.26):'colony',(1.0,1.0,1.0):'slab',(0.59,0.59,0.6):'rock',(0.58,0.59,0.6):'rock',(0.74,0.74,0.75):'rock_light',(0.62,0.53,0.19):'kelp'}
def rings(d):
    out=[];cur=[]
    for it in d['items']:
        if it[0]=='l': a,b=it[1],it[2]; pts=[(a.x,a.y),(b.x,b.y)]
        elif it[0]=='c':
            P=it[1:5]; pts=[((1-t)**3*P[0].x+3*(1-t)**2*t*P[1].x+3*(1-t)*t*t*P[2].x+t**3*P[3].x,(1-t)**3*P[0].y+3*(1-t)**2*t*P[1].y+3*(1-t)*t*t*P[2].y+t**3*P[3].y) for t in [k/8 for k in range(9)]]
        elif it[0]=='re': r=it[1]; pts=[(r.x0,r.y0),(r.x1,r.y0),(r.x1,r.y1),(r.x0,r.y1),(r.x0,r.y0)]
        else: continue
        if cur and (abs(cur[-1][0]-pts[0][0])>0.05 or abs(cur[-1][1]-pts[0][1])>0.05): out.append(cur); cur=[]
        cur+=pts if not cur else pts[1:]
    if cur: out.append(cur)
    return out
F=[]
for i,d in enumerate(p.get_drawings()):
    r=d['rect']
    if not box.contains(r): continue
    if (d.get('dashes') or '').startswith('[ 12'):
        for rg in rings(d): F.append({'type':'Feature','properties':{'kind':'circle','o':i},'geometry':{'type':'LineString','coordinates':[ll(*q) for q in rg]}})
        continue
    if not d.get('fill'): continue
    k=KIND.get(tuple(round(v,2) for v in d['fill']))
    if not k or (k=='slab' and not d.get('color')): continue          # white without outline = logo / scale bar
    for rg in rings(d):
        if len(rg)<3: continue
        c=[ll(*q) for q in rg]; c.append(c[0])
        F.append({'type':'Feature','properties':{'kind':k,'o':i},'geometry':{'type':'Polygon','coordinates':[c]}})
json.dump({'type':'FeatureCollection','source':'hand-drawn map CTB.pdf','features':F},open('data/pocillopora_detail.geojson','w'))
import collections; print(collections.Counter(f['properties']['kind'] for f in F))
