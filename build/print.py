import json,csv,math,io,pymupdf as fitz,numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
B=json.load(open('tex_bounds.json')); KX,KY=92505.2,110574.0
PW=2527.0; PH=round(PW*(B['N']-B['S'])*KY/((B['E']-B['W'])*KX),1)
P=lambda lon,lat:fitz.Point((lon-B['W'])/(B['E']-B['W'])*PW,(B['N']-lat)/(B['N']-B['S'])*PH)
MPP=(B['E']-B['W'])*KX/PW                    # metres per point
doc=fitz.open(); pg=doc.new_page(width=PW,height=PH)
F={'r':'C:/Windows/Fonts/segoeui.ttf','b':'C:/Windows/Fonts/segoeuib.ttf','i':'C:/Windows/Fonts/segoeuii.ttf'}
for k,v in F.items(): pg.insert_font(fontname='F'+k,fontfile=v)
fonts={k:fitz.Font(fontfile=v) for k,v in F.items()}
# --- map picture
buf=io.BytesIO(); Image.open('T_illustrated.jpg').save(buf,'JPEG',quality=92); pg.insert_image(fitz.Rect(0,0,PW,PH),stream=buf.getvalue())
TAKEN=[fitz.Rect(60,30,810,810),fitz.Rect(60,815,530,1015)]
def free(r): return not any(r.intersects(t) for t in TAKEN)
def text(pt,s,size,f='b',col=(1,1,1),halo=(0.05,0.15,0.22),hw=0.22,anchor='l',avoid=None):
    w=fonts[f].text_length(s,size)
    if avoid is not None:
        for dx,dy,an in avoid:
            q=fitz.Point(pt.x+dx,pt.y+dy); x=q.x-(w/2 if an=='c' else w if an=='r' else 0)
            r=fitz.Rect(x-2,q.y-size*0.55,x+w+2,q.y+size*0.55)
            if free(r): pt,anchor=q,an; break
        else: return False
    x=pt.x-(w/2 if anchor=='c' else w if anchor=='r' else 0); y=pt.y+size*0.35
    TAKEN.append(fitz.Rect(x-2,pt.y-size*0.55,x+w+2,pt.y+size*0.55))
    if halo: pg.insert_text((x,y),s,fontsize=size,fontname='F'+f,color=halo,render_mode=1,border_width=hw,stroke_opacity=0.9)
    pg.insert_text((x,y),s,fontsize=size,fontname='F'+f,color=col)
    return True
def line(coords,col,w,dash=None,op=1):
    pts=[P(*c) for c in coords]; sh=pg.new_shape(); sh.draw_polyline(pts); sh.finish(color=col,width=w,dashes=dash,stroke_opacity=op,closePath=False); sh.commit()
Z=json.load(open('ctb_zones.geojson'))['features']; PT=json.load(open('ctb_points.geojson'))['features']
zl=lambda k:[f for f in Z if f['properties']['layer']==k]; pl=lambda k:[f for f in PT if f['properties']['layer']==k]
for f in zl('line8'): line(f['geometry']['coordinates'],(0.18,0.19,0.57),2.2,'[10 8] 0',0.8)
for f in zl('reserve'): line(f['geometry']['coordinates'],(0.93,0,0.55),5,'[17 17] 0')
for f in zl('weedyland'): line(f['geometry']['coordinates'],(0.18,0.19,0.57),5)
for f in zl('goggles'): line(f['geometry']['coordinates'],(0.93,0.11,0.14),3)
for f in zl('pocillopora'): line(f['geometry']['coordinates'],(0.93,0.11,0.14),2)
# 8 m line labels
l8=zl('line8')
for f,lab in zip(l8,['8 m at low tide','8 m at high tide']):
    c=f['geometry']['coordinates']; mid=P(*c[len(c)//3]); text(fitz.Point(mid.x+8,mid.y),lab,15,'i',(0.18,0.19,0.57),(1,1,1),0.25)
# objects
def xmark(p,s=9):
    for w,c in ((6,(0,0,0)),(3.4,(1,0.83,0))):
        sh=pg.new_shape(); sh.draw_line(fitz.Point(p.x-s,p.y-s),fitz.Point(p.x+s,p.y+s)); sh.draw_line(fitz.Point(p.x-s,p.y+s),fitz.Point(p.x+s,p.y-s)); sh.finish(color=c,width=w,lineCap=1); sh.commit()
for f in pl('objects'):
    p=P(*f['geometry']['coordinates']); xmark(p); nm=f['properties']['name']; TAKEN.append(fitz.Rect(p.x-11,p.y-11,p.x+11,p.y+11))
    text(p,nm,19,'b',avoid=[(14,0,'l'),(-14,0,'r'),(0,-22,'c'),(0,22,'c'),(14,-18,'l'),(14,18,'l')])
# 2026 soundings, thinned to 15 m
rows=list(csv.DictReader(open('C:/Users/stica/Google Drive/VIZ/2026 seagrass/results/depths-chart-datum-2026-12-15.csv')))
rows.sort(key=lambda r:-int(r['readings'])); keep=[]
for r in rows:
    x,y=float(r['lon'])*KX,float(r['lat'])*KY
    if all(math.hypot(x-a,y-b)>15 for a,b,_ in keep): keep.append((x,y,float(r['depth_below_chart_datum_m'])))
for x,y,dp in keep:
    p=P(x/KX,y/KY)
    if text(p,'%.1f'%dp,13,'b',(0.02,0.2,0.29),(1,1,1),0.3,avoid=[(5,0,'l'),(-5,0,'r'),(0,-12,'c'),(0,12,'c')]): pg.draw_circle(p,2.2,color=None,fill=(0.02,0.2,0.29))
for f in pl('olddepths'):
    text(P(*f['geometry']['coordinates']),f['properties']['name'],17,'b',(0.35,0.12,0.42),(1,1,1),0.3,'c',avoid=[(0,0,'c'),(0,-24,'c'),(0,24,'c'),(-40,0,'c'),(40,0,'c'),(0,-46,'c'),(0,46,'c')])
for f in pl('receivers'):
    p=P(*f['geometry']['coordinates']); pg.draw_circle(p,7,color=(1,1,1),fill=(0,0.68,0.94),width=2); text(p,f['properties']['name'],14,'r',avoid=[(11,0,'l'),(-11,0,'r'),(0,-16,'c'),(0,16,'c')])
for f in pl('tyres'):
    p=P(*f['geometry']['coordinates']); pg.draw_circle(p,6.5,color=(1,1,1),fill=(0.15,0.15,0.18),width=1.6)
tx=np.mean([P(*f['geometry']['coordinates']).x for f in pl('tyres')]); ty=max(P(*f['geometry']['coordinates']).y for f in pl('tyres'))
text(fitz.Point(tx,ty+20),'Truck tyres',15,'r',anchor='c')
for f in pl('pocillopora'):
    p=P(*f['geometry']['coordinates']); pg.draw_circle(p,3.2,color=(1,1,1),fill=(1,0.4,0.67),width=1)
pp=P(*pl('pocillopora')[0]['geometry']['coordinates']); text(fitz.Point(pp.x-30,pp.y-28),'Pocillopora aliciae transect',16,'i',anchor='r')
for f in pl('wildlife'):
    p=P(*f['geometry']['coordinates'])
    if 'Weedy' in f['properties']['name']:
        pg.insert_image(fitz.Rect(p.x-20,p.y-70,p.x+120,p.y+51),filename='dragon_413.png')
    else:
        pg.draw_circle(p,6,color=(1,1,1),fill=(0.97,0.58,0.12),width=1.6); text(fitz.Point(p.x+10,p.y),f['properties']['name'],16,'b')
for f in pl('names'):
    nm=f['properties']['name']; text(P(*f['geometry']['coordinates']),nm,30 if 'Reserve' not in nm else 24,'i',anchor='c',avoid=[(0,0,'c'),(120,0,'c'),(0,-36,'c'),(0,36,'c'),(200,0,'c')])
# --- title banner
tw=fonts['b'].text_length('UNDERWATER MAP OF CABBAGE TREE BAY',68); cx=PW/2+150
r=fitz.Rect(cx-tw/2-40,38,cx+tw/2+40,150); pg.draw_rect(r,color=None,fill=(0.03,0.2,0.28),fill_opacity=0.82,radius=0.2)
text(fitz.Point(cx,80),'UNDERWATER MAP OF CABBAGE TREE BAY',68,'b',(1,0.86,0.35),None,anchor='c')
text(fitz.Point(cx,128),'by Marco Bordieri  ·  Manly, Sydney',26,'r',(1,1,1),None,anchor='c')
pg.insert_image(fitz.Rect(70,40,250,220),filename='logo.png')
# --- info box
ib=fitz.Rect(70,240,800,800); pg.draw_rect(ib,color=None,fill=(1,1,1),fill_opacity=0.88,radius=0.04)
y=[ib.y0+40]
def para(s,size=17,f='r',col=(0.06,0.17,0.23),gap=1.35):
    words=s.split(); ln=''
    for w in words:
        t=(ln+' '+w).strip()
        if fonts[f].text_length(t,size)>ib.width-60: pg.insert_text((ib.x0+30,y[0]),ln,fontsize=size,fontname='F'+f,color=col); y[0]+=size*gap; ln=w
        else: ln=t
    if ln: pg.insert_text((ib.x0+30,y[0]),ln,fontsize=size,fontname='F'+f,color=col); y[0]+=size*gap
def head(s): y[0]+=8; para(s,21,'b',(0.02,0.35,0.5))
para('This map is published on viz.net.au: check online for dive site descriptions, pictures and updates.',19,'b')
head('Depths'); para('All depths are below chart datum (zero tide): add the tide of the moment. Purple: earlier surveys. Dark blue: survey of 15 December 2026 (deepest reading per spot).')
head('Seagrass'); para('Seagrass from the survey of 15 December 2026, drawn by density: denser grass is darker. Please do not anchor on it.')
head('Accuracy'); para('The author has made every effort to ensure that the information provided by this map is as accurate as possible, by leveraging GPS tracing, depth meter, compass and 360° video camera. Objects with a published GPS position are placed on it; others within a few metres. Over time, sand lines, exposed reef and seagrass may shift.')
head('Safety'); para('This map is an aid and not a replacement for proper knowledge of the dive site. The author accepts no responsibility for any inconvenience arising from using this map.')
y[0]+=6; para('Updated with no regular cadence: check viz.net.au for the latest, and write to vizgroupsydney@gmail.com with comments and suggestions. Last surveys: December 2024; seagrass and depths December 2026.',15,'i')
para('Creative Commons BY-NC-ND  ·  Land illustrated from imagery © Spatial Services NSW',14,'r',(0.3,0.35,0.4))
# --- legend with texture swatches
items=[('kelp','Reef with kelp'),('shore','Shallow rocky reef'),('deepreef','Deep reef'),('boulders','Barren boulders'),('fringe','Sand with scattered rocks'),('seagrass','Seagrass (Dec 2026)'),('seabed','Sand')]
lg=fitz.Rect(70,820,520,820+len(items)*46+30); pg.draw_rect(lg,color=None,fill=(1,1,1),fill_opacity=0.88,radius=0.06)
for i,(k,lab) in enumerate(items):
    im=Image.open('T_%s.png'%k); a=np.asarray(im.getchannel('A'))
    ys,xs=np.nonzero(a[::8,::8]>250); j=len(xs)//2; cx_,cy_=xs[j]*8,ys[j]*8
    sw=Image.open('T_illustrated.jpg').crop((cx_-60,cy_-30,cx_+60,cy_+30)) if k!='seabed' else Image.open('T_illustrated.jpg').crop((900,600,1020,660))
    b=io.BytesIO(); sw.save(b,'PNG'); yy=lg.y0+18+i*46
    pg.insert_image(fitz.Rect(lg.x0+20,yy,lg.x0+92,yy+36),stream=b.getvalue()); pg.draw_rect(fitz.Rect(lg.x0+20,yy,lg.x0+92,yy+36),color=(0.4,0.4,0.4),width=0.8)
    pg.insert_text((lg.x0+108,yy+25),lab,fontsize=19,fontname='Fr',color=(0.06,0.17,0.23))
# --- scale bar + north
sx,sy=560,1075; L=50/MPP
for i in range(5):
    pg.draw_rect(fitz.Rect(sx+i*L/5,sy,sx+(i+1)*L/5,sy+10),color=(0,0,0),fill=(0,0,0) if i%2==0 else (1,1,1),width=1)
for v,xx in ((0,sx),(25,sx+L/2),(50,sx+L)): text(fitz.Point(xx,sy-14),'%d'%v,15,'b',anchor='c')
text(fitz.Point(sx+L+10,sy+6),'m',15,'b')
nx,ny=sx+L+70,sy-20; sh=pg.new_shape(); sh.draw_polyline([fitz.Point(nx,ny-30),fitz.Point(nx+12,ny+12),fitz.Point(nx,ny+4),fitz.Point(nx-12,ny+12),fitz.Point(nx,ny-30)]); sh.finish(color=(1,1,1),fill=(0.06,0.17,0.23),width=1.5); sh.commit()
text(fitz.Point(nx,ny-42),'N',18,'b',anchor='c')
out=r'C:/Users/stica/Google Drive/VIZ/MAPS/CTB/CTB-2026-print-draft.pdf'
doc.save(out,deflate=True,garbage=3); print('saved',out,PW,PH)
pix=doc[0].get_pixmap(matrix=fitz.Matrix(0.6,0.6)); pix.save('print_prev.png')
