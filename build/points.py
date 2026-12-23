import json
G=json.load(open('georef_gps.json'))
def ll(x,y):
    e=G['a']*x+G['b']*y+G['tx']; n=G['b']*x-G['a']*y+G['ty']
    return [round(G['lon0']+e/G['kx'],7), round(G['lat0']+n/G['ky'],7)]
feats=[]
def P(layer,name,coord,**k):
    feats.append({'type':'Feature','geometry':{'type':'Point','coordinates':coord},'properties':dict(layer=layer,name=name,**k)})
gps=lambda la,lo:[lo,la]
# objects with GPS from viz.net.au (WGS84)
P('objects','Motorbike 1',gps(-33.799318,151.295836),src='GPS',pic=True)
P('objects','Motorbike 2',gps(-33.798606,151.295833),src='GPS')
P('objects','The Big Cube',gps(-33.798315,151.296285),src='GPS',pic=True,note='Roughly 3 m across')
P('objects','Stargazer Rock',gps(-33.798058,151.296793),src='GPS',pic=True,depth='6.5 m')
P('objects','The Arch',gps(-33.798796,151.295821),src='GPS',note='About 3 m long, 30 cm off the floor')
P('receivers','Acoustic receiver 1',gps(-33.798553,151.295093),src='GPS')
P('objects','The Big Dick',gps(-33.797908,151.295545),src='GPS',pic=True)
P('objects','Sarah (Yamaha 15 HP outboard)',gps(-33.797003,151.296911),src='GPS',pic=True,depth='13 m')
# from the map's X marks
P('objects','The Dragon Tooth',ll(1606,784),src='map',pic=True,depth='6 m')
P('objects','Motorbike 3 (20 m NE of pipes)',ll(809,1437),src='map')
P('objects','Concrete pipes',ll(747,1461),src='map')
P('receivers','Acoustic receiver 2',ll(809,1131),src='map')
P('receivers','Acoustic receiver 3',ll(764,1384),src='map')
P('receivers','Acoustic receiver 4',ll(710,1070),src='map')
for nm,(x,y) in [('Truck tyre 2',(1157,1180)),('Truck tyre',(1145,1274)),('Tyre',(1079,1299)),('Truck tyre',(1159,1337))]:
    P('tyres',nm,ll(x,y),src='map')
for nm,(x,y) in [('Pin with square base',(2246.7,955.8)),('Pin with 2 ties',(2252.7,960.0)),('Pin with square base',(2247.9,971.8)),('Pin with yellow tag',(2260.1,998.2)),
                 ('Pin with 2 ties',(2290.7,1016.2)),('Pin with square base',(2287.4,1028.0)),('Bent with 1 tie',(2277.1,1057.3)),('Bent with 1 tie',(2296.0,1062.2))]:   # on the red pin symbols, not the labels
    P('pocillopora',nm,ll(x,y),src='map')
P('tyres','Truck tyre',gps(-33.7994377,151.295856),src='video',note='Seen in the 15 Dec 2026 survey video')
# earlier depth soundings, zero tide (word centres)
for d,(x0,y0,x1,y1) in [('12',(1689,455,1733,486)),('7.8',(726,1060,773,1087)),('8.7',(1097,1285,1143,1312)),('8',(1178,1323,1209,1350)),('7',(751,1417,782,1444)),
    ('7.5',(1242,1221,1289,1248)),('8.3',(1195,1278,1242,1305)),('8.8',(1243,994,1290,1022)),('5',(1326,928,1356,955)),('8',(1206,1053,1236,1080)),('13',(1332,587,1376,618)),
    ('10.5',(1181,776,1244,807)),('6.5',(1471,847,1521,878)),('16',(2133,315,2160,340)),('18',(2420,362,2447,387))]:
    P('olddepths',d+' m',ll((x0+x1)/2,(y0+y1)/2),depth=float(d))
# area names
for nm,(x,y) in [('Weedyland',(1400,383)),('Yeet reef',(2015,287)),
                 ('Cabbage Tree Bay Aquatic Reserve',(750,905))]:
    P('names',nm,ll(x,y))
# descriptions of the bottom, not place names (owner 22 Dec 2026); tex = the seabed switch each one follows
for nm,(x,y),tx in [('Barren boulders',(1550,1032),'boulders'),('Deep reef',(1035,598),'deepreef'),('Reef, mostly covered by kelp',(2200,543),'kelp')]:
    P('desc',nm,ll(x,y),tex=tx)
feats.append({'type':'Feature','geometry':{'type':'Point','coordinates':[151.2955819, -33.7969539]},'properties':{'layer':'names','name':'Goggles Graveyard','dir':'left'}})
json.dump({'type':'FeatureCollection','features':feats},open('ctb_points.geojson','w'))
print(len(feats),'points')
