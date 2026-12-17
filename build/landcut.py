# owner 18 Dec 2026: sea layers sit over the painted base on the map; cut them back where the land paint (T_land2) is solid,
# so the pool walls and rock shelf added by shorefix.py are not covered by reef.
import sys; sys.path.insert(0,r'C:\Users\stica'); import heavyq; heavyq.hold('ctb landcut')
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
la=np.asarray(Image.open('T_land2.png'))[...,3].astype(np.float32)/255
keep=np.clip((0.85-la)/0.5,0,1)
for n in ['seabed','fringe','deepreef','shore','kelp','boulders']:
    im=np.array(Image.open('T_%s.png'%n)); a=im[...,3].astype(np.float32)
    cut=(a>0)&(keep<1); im[...,3]=(a*keep).astype(np.uint8)
    Image.fromarray(im).save('T_%s.png'%n); print(n,'px cut',int((cut&(a*keep<a-8)).sum()))
