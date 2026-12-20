import math,urllib.request,os,time,json,xml.etree.ElementTree as ET
# strip bounds: new west edge 151.2890 (= the 2018 depth survey's west edge), overlap 25 m into the old map for the seam blend
OLD=json.load(open('tex_bounds.json'))
SB={'W':151.2890,'E':OLD['W']+25/92505.2,'N':OLD['N'],'S':OLD['S'],'res':0.2,'oldW':OLD['W']}
json.dump(SB,open('strip_bounds.json','w')); print(SB)
z=19;n=2**z
tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*n
os.makedirs('tiles',exist_ok=True); c=0
for X in range(int(tx(SB['W']))-1,int(tx(SB['E']))+2):
  for Y in range(int(ty(SB['N']))-1,int(ty(SB['S']))+2):
    f='tiles/%d_%d_%d.jpg'%(z,X,Y)
    if not os.path.exists(f):
      u='https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Imagery/MapServer/tile/%d/%d/%d'%(z,Y,X)
      open(f,'wb').write(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'ctb-map-build'}),timeout=30).read()); time.sleep(0.05); c+=1
print('fetched',c)
# OSM XML -> overpass-like json (ways with geometry, relations with outer member geometry)
r=ET.parse('osm_strip.xml').getroot(); N={x.get('id'):(float(x.get('lon')),float(x.get('lat'))) for x in r.findall('node')}
W={};els=[]
for w in r.findall('way'):
  g=[{'lon':N[nd.get('ref')][0],'lat':N[nd.get('ref')][1]} for nd in w.findall('nd') if nd.get('ref') in N]
  t={x.get('k'):x.get('v') for x in w.findall('tag')}; W[w.get('id')]=g; els.append({'type':'way','id':w.get('id'),'tags':t,'geometry':g})
for rel in r.findall('relation'):
  t={x.get('k'):x.get('v') for x in rel.findall('tag')}
  mem=[{'type':m.get('type'),'role':m.get('role'),'geometry':W[m.get('ref')]} for m in rel.findall('member') if m.get('type')=='way' and m.get('ref') in W]
  els.append({'type':'relation','id':rel.get('id'),'tags':t,'members':mem})
os.makedirs('osmland',exist_ok=True); json.dump({'elements':els},open('osmland/land.json','w',encoding='utf-8'))
print('ways',len(W),'coastline',sum(1 for e in els if e['tags'].get('natural')=='coastline'))
for e in els:
  t=e['tags']
  if any(k in t for k in('leisure','amenity','man_made')) or t.get('natural') in('beach','coastline','bare_rock') or 'slipway' in json.dumps(t) or t.get('name'):
    print(e['type'],t.get('name',''),{k:v for k,v in t.items() if k in('natural','leisure','amenity','man_made','highway','building','surface','leisure')})
