# Aquatic reserve boundary from the official NSW DPIRD Marine Protected Areas layer (CC BY 4.0):
# spatial.industry.nsw.gov.au/arcgis/rest/services/Fisheries_Portal/NSW_Marine_Protected_Areas/MapServer/0
# (NAME 'Cabbage Tree Bay', gazetted 31 Mar 2002). Keeps the open-water side of the polygon (from the line off the Shelly headland, round the arc, across the bay, to the western rocks); the rest follows the shore.
import json,math
P=json.load(open('build/source/ctb-aquatic-reserve-dpird.geojson'))['features'][0]['geometry']['coordinates'][0]
KX,KY=92505.2,110574.0
L=lambda a,b:math.hypot((b[0]-a[0])*KX,(b[1]-a[1])*KY)
i=max(range(len(P)-1),key=lambda k:L(P[k],P[k+1]))        # the long line across the bay
j=next(k for k in range(1,len(P)-1) if L(P[k],P[k+1])>80)  # the short line down to the western rocks
k0=max(k for k in range(i) if L(P[k],P[k+1])>80)   # the line out from the Shelly headland shore; from there the edge is open water
line=P[k0:-1]+P[0:j+2]
Z=json.load(open('data/zones.geojson',encoding='utf-8'))
for f in Z['features']:
    if f['properties']['layer']=='reserve':
        f['geometry']={'type':'LineString','coordinates':[[round(x,7),round(y,7)] for x,y in line]}
        f['properties']['source']='NSW DPIRD Marine Protected Areas (CC BY 4.0)'
json.dump(Z,open('data/zones.geojson','w',encoding='utf-8'))
print(len(line),'points; %.0f m long'%sum(L(line[k],line[k+1]) for k in range(len(line)-1)))
