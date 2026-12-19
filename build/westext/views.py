import math as m,json,sys,subprocess
L=json.load(open('loop_ll.json')); lon0=sum(p[0] for p in L)/len(L); lat0=sum(p[1] for p in L)/len(L)
def box(z,wpx=920,hpx=959):
    mpp=156543.03392*m.cos(m.radians(lat0))/2**z
    dlon=wpx*mpp/92505.2/2; dlat=hpx*mpp/110574/2
    return lon0-dlon,lon0+dlon,lat0+dlat,lat0-dlat
tag=sys.argv[1]
for zv,zt in ((18,18),(19.5,20)):
    W,E,N,S=box(zv)
    for st in ('nat','uw'):
        subprocess.run(['python','tilecomp.py',repr(W),repr(E),repr(N),repr(S),'552','575',str(zt),'../loop-%s-z%s-%s.jpg'%(st,zv,tag),st],check=True)
print(lon0,lat0)
