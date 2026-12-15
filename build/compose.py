import numpy as np,os
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
base=Image.new('RGBA',Image.open('L_seabed.png').size,(150,205,235,255))
for n in ['seabed','fringe','deepreef','shore','kelp','boulders','seagrass']:
    if os.path.exists('L_%s.png'%n): base.alpha_composite(Image.open('L_%s.png'%n))
base.convert('RGB').save('compose_full.jpg',quality=88)
w,h=base.size; base.convert('RGB').resize((w//3,h//3),Image.LANCZOS).save('compose_s.jpg',quality=85)
base.convert('RGB').crop((int(w*.45),int(h*.25),int(w*.45)+1200,int(h*.25)+800)).save('compose_crop.jpg',quality=88)
