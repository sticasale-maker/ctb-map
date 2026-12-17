# owner 18 Dec 2026: Fairy Bower pool traced by hand from the NSW aerial (z21, 0.05 m/px crop centred 151.29440,-33.80075, 44 m square):
# wide concrete walkway on the west, sandstone blocks along the seaward north wall, water inside.
import json,numpy as np,cv2
K=np.load('land_classes_v2.npy'); B=json.load(open('tex_bounds.json')); Hp,Wp=K.shape
P=dict(W=151.29440-22/(111320*np.cos(np.radians(-33.80075))),E=151.29440+22/(111320*np.cos(np.radians(-33.80075))),N=-33.80075+22/110574,S=-33.80075-22/110574)
def g(pts):
    out=[]
    for x,y in pts:
        lo=P['W']+x/880*(P['E']-P['W']); la=P['N']-y/880*(P['N']-P['S'])
        out.append([(lo-B['W'])/(B['E']-B['W'])*Wp,(B['N']-la)/(B['N']-B['S'])*Hp])
    return np.array(out,np.int32)
shapes=[(6,[(165,370),(215,368),(680,510),(800,518),(880,560),(880,600),(40,785),(0,790),(0,755)]),   # concrete walls and walkway
        (4,[(285,305),(360,292),(500,288),(600,300),(625,350),(615,470),(560,472),(420,432),(282,388)]), # sandstone blocks
        (9,[(228,405),(655,522),(690,600),(95,718)])]                                                      # water
for c,pts in shapes:
    m=np.zeros(K.shape,np.uint8); cv2.fillPoly(m,[g(pts)],1); K[m>0]=c; print(c,int(m.sum()))
np.save('land_classes_v2.npy',K)
