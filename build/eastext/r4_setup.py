# round 4: the 'fix' box = the old box's east headland stretch on the old grid; its land = landward of the aerial waterline
import json,numpy as np
T=json.load(open('tex_bounds.json')); KX,KY=92505.2,110574.0; RES=0.2
x0,y0,x1,y1=[int(v) for v in np.load('r4/win.npy')]
FB={'W':T['W']+x0*RES/KX,'E':T['W']+x1*RES/KX,'N':T['N']-y0*RES/KY,'S':T['N']-y1*RES/KY,'res':RES,'x0':x0,'y0':y0}
json.dump(FB,open('fix_bounds.json','w')); print(FB)
sea=np.load('r4/sea.npy')[y0:y1,x0:x1]; np.save('fix_land.npy',~sea); print(sea.shape)
