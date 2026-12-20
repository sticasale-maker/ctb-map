import json,math as m,numpy as np
C=json.load(open('corner_z20.json')); B=json.load(open('strip_bounds.json')); KX,KY=92505.2,110574.0
n=2**C['z']*256
def px2ll(x,y):
    gx=C['X0']*256+np.asarray(x,float); gy=C['Y0']*256+np.asarray(y,float)
    return gx/n*360-180, np.degrees(np.arctan(np.sinh(np.pi*(1-2*gy/n))))
def ll2grid(lon,lat): return (lon-B['W'])*KX/B['res'], (B['N']-lat)*KY/B['res']
def px2grid(x,y): return ll2grid(*px2ll(x,y))
