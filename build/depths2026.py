# owner 16 Dec 2026: the computer was often off the bottom, and hung ~0.3 m above it even at rest.
# Across the three laps, keep the deepest reading in each area, then add 0.3 m.
import csv,json,sys,numpy as np
OUT='C:/Users/stica/Google Drive/VIZ/2026 seagrass/results/'
g=json.load(open('../osm/georef.json'))
TT=np.array([11,12,13,14]); TH=np.array([1.42,1.55,1.59,1.52])
R=list(csv.DictReader(open(OUT+'depths-all-dives.csv')))
lon=np.array([float(r['lon']) for r in R]); lat=np.array([float(r['lat']) for r in R])
x=g['X0']+(lon-g['lon0'])*g['kx']; y=g['Y0']-(lat-g['lat0'])*g['ky']
hrs=np.array([int(r['time'][:2])+int(r['time'][3:5])/60+int(r['time'][6:])/3600 for r in R])
dat=np.array([float(r['suunto_m']) for r in R])-np.interp(hrs,TT,TH)
drop=(lon>151.2955)&(lon<151.2960)&(lat>-33.79949)&(lat<-33.79935)      # row south of Motorbike 1, removed by the owner
x,y,dat,lon,lat=x[~drop],y[~drop],dat[~drop],lon[~drop],lat[~drop]
RAD=float(sys.argv[1]) if len(sys.argv)>1 else 5.0; SP=float(sys.argv[2]) if len(sys.argv)>2 else 7.0; HANG=0.3
deep=np.array([dat[np.hypot(x-x[i],y-y[i])<=RAD].max() for i in range(len(x))])
nn=np.array([(np.hypot(x-x[i],y-y[i])<=RAD).sum() for i in range(len(x))])
order=np.lexsort((-nn,-deep)); kept=[]
for i in order:
    if nn[i]<2: continue
    if all(np.hypot(x[i]-x[j],y[i]-y[j])>=SP for j in kept): kept.append(i)
F=[{'type':'Feature','geometry':{'type':'Point','coordinates':[round(float(lon[i]),6),round(float(lat[i]),6)]},'properties':{'layer':'depths2026','depth':round(float(deep[i])+HANG,1),'n':int(nn[i])}} for i in kept]
json.dump(F,open(sys.argv[3],'w')); print(len(x),'readings ->',len(F),'labels; range %.1f-%.1f'%(min(f['properties']['depth'] for f in F),max(f['properties']['depth'] for f in F)))
