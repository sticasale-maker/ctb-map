# owner 23 Dec 2026: patch only the pixels the band repaint changed into the repo's kelp and boulders tiles.
# Old and new layers are tiled the same way; where they differ the new pixel goes into the live tile, so every
# other pixel (including the 22 Dec east-coast patch) stays as it is.
import json, math as m, numpy as np, cv2, os, sys
from PIL import Image
sys.path.insert(0, r'C:\Users\stica'); import heavyq; heavyq.hold('ctb band tiles')
Image.MAX_IMAGE_PIXELS = None
REPO = sys.argv[1]                      # repo tiles folder
B = json.load(open('tex_bounds.json')); RES = B['res']; KX, KY = 92505.2, 110574.0
ring = np.array(json.load(open('band_outline.json'))['ring'])
MW, ME, MS, MN = ring[:, 0].min(), ring[:, 0].max(), ring[:, 1].min(), ring[:, 1].max()
pad = 120  # m of crop around the band, so low-zoom shrinking sees the same neighbourhood
x0 = int((MW - B['W']) * KX / RES - pad / RES); x1 = int((ME - B['W']) * KX / RES + pad / RES)
y0 = int((B['N'] - MN) * KY / RES - pad / RES); y1 = int((B['N'] - MS) * KY / RES + pad / RES)
stats = {}
for L in ['kelp', 'boulders']:
    old = np.asarray(Image.open('T_%s.png' % L).convert('RGBA'))[y0:y1, x0:x1]
    new = np.asarray(Image.open('T_band%s.png' % L).convert('RGBA'))[y0:y1, x0:x1]
    Hc, Wc = old.shape[:2]; cnt = 0
    for z in range(16, 21):
        n = 2 ** z
        mpp = 156543.03 * m.cos(m.radians((B['N'] + B['S']) / 2)) / n; f = max(1.0, mpp / RES)
        if f >= 1.5:
            so = cv2.resize(old, (int(Wc / f), int(Hc / f)), interpolation=cv2.INTER_AREA)
            sn = cv2.resize(new, (int(Wc / f), int(Hc / f)), interpolation=cv2.INTER_AREA); ff = f
        else:
            so, sn, ff = old, new, 1
        tx = lambda lon: (lon + 180) / 360 * n; ty = lambda lat: (1 - m.asinh(m.tan(m.radians(lat)))) / m.pi
        ty = lambda lat: (1 - m.asinh(m.tan(m.radians(lat))) / m.pi) / 2 * n
        for X in range(int(tx(MW)), int(tx(ME)) + 1):
            for Y in range(int(ty(MN)), int(ty(MS)) + 1):
                px = X + (np.arange(256) + 0.5) / 256; py = Y + (np.arange(256) + 0.5) / 256
                lon = px / n * 360 - 180; lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * py / n))))
                mx = ((lon - B['W']) * KX / RES - x0) / ff - 0.5; my = ((B['N'] - lat) * KY / RES - y0) / ff - 0.5
                MX, MY = np.meshgrid(mx.astype(np.float32), my.astype(np.float32))
                to = cv2.remap(so, MX, MY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                tn = cv2.remap(sn, MX, MY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                diff = (np.abs(to.astype(int) - tn.astype(int)).max(2) > 0)
                if not diff.any(): continue
                p = '%s/%s/%d/%d/%d.webp' % (REPO, L, z, X, Y)
                cur = np.asarray(Image.open(p).convert('RGBA')).copy() if os.path.exists(p) else np.zeros((256, 256, 4), np.uint8)
                cur[diff] = tn[diff]
                os.makedirs(os.path.dirname(p), exist_ok=True)
                if cur[..., 3].max() == 0:
                    if os.path.exists(p): os.remove(p)
                else:
                    Image.fromarray(cur).save(p, quality=80, method=4)
                cnt += 1
    stats[L] = cnt; print(L, cnt, 'tiles patched', flush=True)
print('done', stats)
