# NSW Imagery z19 tiles (CC BY) for the extension (east box + south band) and OSM for the east box
import math,urllib.request,urllib.parse,os,time,json,re
REPO='C:/Users/stica/repos/ctb-map/'
B=json.loads(re.search(r"window\.BOUNDS=(\{.*\});?",open(REPO+'bounds.js').read()).group(1))
T=B['tex']; KX=92505.2
EB={'W':T['E']-25/KX,'E':151.3095,'N':T['N'],'S':-33.8085,'res':0.2,'oldE':T['E']}
KY=110574.0
# south band: 10 m overlap north into the old map (painted fade), 5 m east into the east box (no gap between the two)
SB={'W':B['all']['W'],'E':EB['W']+5/KX,'N':T['S']+10/KY,'S':-33.8085,'res':0.2,'oldS':T['S']}
json.dump(EB,open('east_bounds.json','w')); json.dump(SB,open('south_bounds.json','w')); json.dump(T,open('tex_bounds.json','w'))
print('east',EB); print('south',SB)
z=19;n=2**z
tx=lambda lon:(lon+180)/360*n; ty=lambda lat:(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*n
os.makedirs('tiles',exist_ok=True); c=0
for X in range(int(tx(SB['W']))-1,int(tx(EB['E']))+2):
  for Y in range(int(ty(EB['N']))-1,int(ty(EB['S']))+2):
    f='tiles/%d_%d_%d.jpg'%(z,X,Y)
    if not os.path.exists(f):
      u='https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Imagery/MapServer/tile/%d/%d/%d'%(z,Y,X)
      open(f,'wb').write(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'ctb-map-build'}),timeout=30).read()); time.sleep(0.05); c+=1
print('fetched',c)
if False:   # Overpass was down (22 Dec 2026): OSM came from the 0.6 API instead, see rerun.sh
    q='[out:json][timeout:60];(way(%f,%f,%f,%f);relation(%f,%f,%f,%f);node(913265124););out geom;'%((EB['S']-0.001,SB['W'],EB['N']+0.001,EB['E']+0.001)*2)
    r=urllib.request.urlopen(urllib.request.Request('https://overpass-api.de/api/interpreter',data=urllib.parse.urlencode({'data':q}).encode(),headers={'User-Agent':'ctb-map-build'}),timeout=120).read()
    open('osm_east.json','wb').write(r)
O=json.load(open('osm_east.json',encoding='utf-8'))['elements']
print('elements',len(O))
for e in O:
    t=e.get('tags',{})
    if e['type']=='node': print('node',e['id'],e.get('lat'),e.get('lon'),t)
    elif t.get('natural') in ('coastline','cliff','bare_rock','reef','beach') or t.get('name') or 'man_made' in t:
        print(e['type'],e['id'],t.get('name',''),{k:v for k,v in t.items() if k in('natural','man_made','landuse','leisure','amenity','building')})
