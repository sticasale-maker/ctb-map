"""Owner, 23 Dec 2026: the reef at The Arch, redrawn by the owner on the 3D view from straight above ("update the 2D map
with the new reef shape"). The finger of reef east of The Arch goes; the long reef west of it comes out to the owner's
line and joins The Arch, which runs west to east. Same outlines as the 3D page (metres east and south of LON, LAT).

Edits the deepreef tiles (new reef wears the reef's own texture from a few metres west), the soft shadow in the seabed
tiles, and data/habitats.geojson; then bakes only the flat tiles touched.

    python build/archreef/arch_reef.py        from the repo root, ONCE; then a new TV
"""
import json, math, os, sys
import cv2, numpy as np
from PIL import Image
from shapely.geometry import Polygon, mapping, shape
from shapely.ops import unary_union
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'build')); import bake
MX, MZ = 92505, 110574                                       # metres a degree here
LON, LAT = 151.295821 - 0.24 / MX, -33.798796 + 0.32 / MZ     # the middle of The Arch in the 3D page
GONE = [[-5.2, 8.7], [-3.6, 10.9], [-2.17, 12.1], [-1.2, 13.2], [1.6, 13.6], [4, 6], [5, -2.6], [1.3, -2.6], [-0.4, 0.9], [-2.2, 3.4], [-3.5, 6.2]]
NEW = [[-4.2, -4.3], [-3.8, -3.3], [-3.35, -2.4], [-3.3, -1.63], [-2.72, -0.86], [-1.65, -0.52], [-1.65, 0.26], [-3.28, 1.37], [-4.17, 3.15], [-4.9, 4.6], [-5.95, 6.37], [-5.9, 7.6], [-5.2, 8.7], [-5.4, 9.4], [-8, 9.4], [-8, 3], [-6, -4.3]]
ARCH = [[-2.2, -0.42], [-1.4, -0.34], [0.5, -0.3], [0.9, -0.4], [1.5, -0.38], [1.7, -0.2], [1.7, 0.2], [1.5, 0.38], [0.9, 0.4], [0.5, 0.3], [-1.4, 0.34], [-2.2, 0.42]]

def cover(polys, cx, cy, mpp, size, soft):
    """How much of each pixel the outlines cover, 0 to 1, softened over `soft` m; supersampled for the low zooms."""
    ss = 4; m = np.zeros((size * ss, size * ss), np.uint8)
    for P in polys:
        q = np.array([[(cx + x / mpp) * ss, (cy + z / mpp) * ss] for x, z in P])
        cv2.fillPoly(m, [np.round(q * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    m = m.astype(np.float32) / 255
    s = soft / mpp * ss
    if s > 0.5: m = cv2.GaussianBlur(m, (0, 0), s)
    return cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA)[..., None]

def east(im, m, mpp): return np.roll(im, -round(m / mpp), 1)   # the picture m metres further east (below 0: west)

touched = set()
for z in range(16, 21):
    tx, ty = (LON + 180) / 360 * 2 ** z, (1 - math.asinh(math.tan(math.radians(LAT))) / math.pi) / 2 * 2 ** z
    x0, y0, mpp = int(tx) - 1, int(ty) - 1, 156543.034 * math.cos(math.radians(LAT)) / 2 ** z
    cx, cy = (tx - x0) * 256, (ty - y0) * 256
    gone, new, arch = (cover(p, cx, cy, mpp, 768, 0.18) for p in ([GONE], [NEW], [ARCH]))
    add = np.maximum(new, arch); gone = gone * (1 - arch)
    for layer in ('deepreef', 'seabed'):
        im = np.zeros((768, 768, 4), np.float32); have = {}
        for i in range(3):
            for j in range(3):
                t = bake.load(layer, z, x0 + i, y0 + j)
                if t is not None:
                    have[i, j] = 1; im[j * 256:j * 256 + 256, i * 256:i * 256 + 256] = np.asarray(t)
        if layer == 'deepreef':
            a = im[..., 3:] / 255 * (1 - gone)
            near, far = east(im, -5, mpp), east(im, -9, mpp)   # solid reef: 5 m west of the new part, 9 m west of The Arch
            col = np.where(np.arange(768)[None, :, None] < cx - 1.65 / mpp, near, far)[..., :3]
            solid = im[..., 3].max() / 255
            b = add * solid * (1 - a / max(solid, 1e-6)).clip(0, 1)    # under what is there already
            out = np.concatenate([(im[..., :3] * a + col * b) / np.maximum(a + b, 1e-6), (a + b).clip(0, 1) * 255], 2)
            out = np.where((gone > 0.002) | (add > 0.002), out, im)
        else:
            k = cover([GONE], cx, cy, mpp, 768, 0.5); k = np.maximum(k, (cover([GONE], cx + .8 / mpp, cy + .8 / mpp, mpp, 768, 0.6)))
            sand = east(im, 7.5, mpp)
            out = im * (1 - k) + sand * k
        for (i, j) in have:
            sl = np.s_[j * 256:j * 256 + 256, i * 256:i * 256 + 256]
            if (np.abs(np.round(out[sl]) - im[sl]) > 1.5).any():
                p = os.path.join(ROOT, 'tiles', layer, str(z), str(x0 + i), f'{y0 + j}.webp')
                Image.fromarray(np.round(out[sl]).clip(0, 255).astype(np.uint8)).save(p, quality=90, method=4)
                touched.add((z, x0 + i, y0 + j)); print(layer, z, x0 + i, y0 + j)
for t in sorted(touched): bake.bake(t)
for x, y in {(x // 2, y // 2) for z, x, y in touched if z == 16}:      # z15 is z16 made smaller, as in bake.py
    for kind in ('flat_nat', 'flat_uw'):
        big = Image.new('RGB', (512, 512))
        for dx in (0, 1):
            for dy in (0, 1):
                p = os.path.join(ROOT, 'tiles', kind, '16', str(2 * x + dx), f'{2 * y + dy}.webp')
                if os.path.exists(p): big.paste(Image.open(p).convert('RGB'), (256 * dx, 256 * dy))
        big.resize((256, 256), Image.LANCZOS).save(os.path.join(ROOT, 'tiles', kind, '15', str(x), f'{y}.webp'), 'WEBP', quality=82, method=6)
print(len(touched), 'squares baked')

# the habitat outlines: what goes becomes sand, what comes takes the class of the reef it grows from
P = os.path.join(ROOT, 'data', 'habitats.geojson'); raw = open(P, encoding='utf8').read(); D = json.loads(raw)
ll = lambda q: Polygon([(LON + x / MX, LAT - y / MZ) for x, y in q])
gone, add = ll(GONE).difference(ll(ARCH)), unary_union([ll(NEW), ll(ARCH)])
F = [f for f in D['features'] if f['geometry']['type'] in ('Polygon', 'MultiPolygon')]
G = {id(f): shape(f['geometry']).buffer(0) for f in F}
m2 = lambda g: g.area * MX * MZ
sand = max((f for f in F if str(f['properties']['h']) == '7'), key=lambda f: G[id(f)].area)
reef = max((f for f in F if str(f['properties']['h']) != '7'), key=lambda f: G[id(f)].intersection(add.buffer(1 / MX)).area)
print('reef class', reef['properties'], 'before m2', round(m2(G[id(reef)])), 'sand', round(m2(G[id(sand)])))
freed = []
new = dict(G)
for f in F:
    g = G[id(f)]
    if f is sand or not g.intersects(gone.union(add)): continue
    if str(f['properties']['h']) != '7': freed.append(g.intersection(gone)); new[id(f)] = g.difference(gone)
new[id(reef)] = unary_union([new[id(reef)], add.difference(unary_union([new[id(f)] for f in F if f is not reef and str(f['properties']['h']) != '7']))])
new[id(sand)] = unary_union([G[id(sand)], *freed]).buffer(1e-7).buffer(-1e-7).difference(unary_union([new[id(f)] for f in F if f is not sand and new[id(f)].intersects(add.buffer(20 / MX))]))
rnd = lambda c: [rnd(x) for x in c] if isinstance(c[0], (list, tuple)) else [round(c[0], 7), round(c[1], 7)]
extra = []
for f in F:
    g = new[id(f)]
    if g.equals(G[id(f)]): continue
    parts = sorted((p for p in (g.geoms if hasattr(g, 'geoms') else [g]) if p.geom_type == 'Polygon' and m2(p) > 1.5), key=lambda p: -p.area)
    for n, p in enumerate(parts):
        t = f if n == 0 else {'type': 'Feature', 'properties': dict(f['properties']), 'geometry': None}
        t['geometry'] = {'type': 'Polygon', 'coordinates': rnd(mapping(p)['coordinates'])}; t['properties']['area'] = type(f['properties']['area'])(round(m2(p)))
        if n: extra.append(t)
    print('habitat', f['properties'], len(parts), 'part(s)')
D['features'] += extra
open(P, 'w', encoding='utf8', newline='').write(json.dumps(D, separators=(',', ':') if '": ' not in raw[:300] else None, ensure_ascii='\\u' in raw))
