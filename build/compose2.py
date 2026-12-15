from PIL import Image
Image.MAX_IMAGE_PIXELS=None
base=Image.open('T_painted.jpg').convert('RGBA')
for n in ['seabed','fringe','deepreef','shore','kelp','boulders','seagrass']: base.alpha_composite(Image.open('T_%s.png'%n))
rgb=base.convert('RGB'); rgb.save('T_illustrated.jpg',quality=90)
w,h=rgb.size; rgb.resize((w//3,h//3),Image.LANCZOS).save('c2_s.jpg',quality=85)
rgb.crop((int(w*.50),int(h*.30),int(w*.50)+1200,int(h*.30)+800)).save('c2_crop1.jpg',quality=88)
rgb.crop((int(w*.30),int(h*.62),int(w*.30)+1200,int(h*.62)+800)).save('c2_crop2.jpg',quality=88)
