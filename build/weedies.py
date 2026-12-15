# Weedy seadragon sightings inside the map area, last 12 months -> data/weedies.geojson
# Source: the owner's sightings sheet (Drive VIZ/MAPS/CTB/build-2026-12/weedy-sightings-*.csv).
# Observer names and free-text notes are deliberately NOT published.
import csv,json,sys,datetime as dt
SRC=sys.argv[1]; TODAY=dt.date.fromisoformat(sys.argv[2]) if len(sys.argv)>2 else dt.date.today()
BOX=(-33.8035,-33.7880,151.2880,151.3085)          # S,N,W,E: the bay and its points
SEX={'m':'Male','male':'Male','f':'Female','female':'Female','j':'Juvenile','juvenile':'Juvenile'}
out=[]
for r in csv.DictReader(open(SRC,encoding='utf-8-sig')):
    try: d=dt.date.fromisoformat(r['date']); la=float(r['lat']); lo=float(r['lon'])
    except Exception: continue
    if not(BOX[0]<=la<=BOX[1] and BOX[2]<=lo<=BOX[3]): continue
    if (TODAY-d).days>365: continue
    src=r['position_source'].lower()
    p={'date':r['date'],'id':r['specimen_id'] or None,'sex':SEX.get(r['sex'].strip().lower(),'Unknown'),
       'eggs':r['eggs'].strip().upper()=='Y' or 'egg' in r['notes'].lower(),'count':int(r['count'] or 1),
       'depth':float(r['depth_m']) if r['depth_m'] else None,'resight':r['is_resight'].strip().upper()=='Y' or 'RESIGHT' in r['notes'],
       'gps':src.startswith('gps'),'juv':'juvenile' in (r['sex']+r['notes']).lower() or r['sex'].strip().upper()=='J'}
    out.append({'type':'Feature','geometry':{'type':'Point','coordinates':[round(lo,6),round(la,6)]},'properties':p})
out.sort(key=lambda f:f['properties']['date'])
json.dump({'type':'FeatureCollection','asof':TODAY.isoformat(),'features':out},open('data/weedies.geojson','w'),indent=0)
print(len(out),'sightings'); [print(f['properties']['date'],f['properties']['id'],f['properties']['sex'],f['properties']['depth'],'GPS' if f['properties']['gps'] else 'est',f['geometry']['coordinates']) for f in out]
