"""Owner, 23 Dec 2026: the small kelp patch under Motorbike 1 is the bike itself, seen in the drone photo. Take it off.

Poly 24 of bike_patches_drone.json (traced 17 Dec 2026): 3.0 x 1.7 m, centre 0.57 m east and 1.06 m south of the
bike's GPS point, long axis 008/188 deg true. Its kelp goes from the kelp tiles, and its soft shadow from the seabed
tiles (sand copied from 6 m north). Then bakes only the flat tiles touched. paint2.py's inputs drop the poly too:
build with bike_patches_drone.json less that poly.

    python build/bikepatch/bike_patch.py        from the repo root, once; then a new TV
"""
import math, os, sys
import cv2, numpy as np
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'build')); import bake
LON, LAT = 151.295836 + 0.57 / 92505, -33.799318 - 1.06 / 110574
AX, HALF_L, HALF_W = math.radians(8.2), 1.55, 0.95          # the patch's axis and half sizes, m

def mask(z, x0, y0, n, grow, soft):
    """1 on the patch grown by `grow` m, fading over `soft` m, on an n x n tile mosaic; supersampled for the low zooms."""
    ss = 4; N = n * 256 * ss
    mpp = 156543.034 * math.cos(math.radians(LAT)) / 2 ** z / ss
    cx = ((LON + 180) / 360 * 2 ** z - x0) * 256 * ss
    cy = ((1 - math.asinh(math.tan(math.radians(LAT))) / math.pi) / 2 * 2 ** z - y0) * 256 * ss
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    e, s = (xx + .5 - cx) * mpp, (yy + .5 - cy) * mpp
    a, b = e * math.sin(AX) - s * math.cos(AX), e * math.cos(AX) + s * math.sin(AX)
    d = np.hypot(a / (HALF_L + grow), b / (HALF_W + grow))
    k = np.clip((1 - d) * (HALF_W + grow) / soft + 1, 0, 1)
    return cv2.resize(k, (n * 256, n * 256), interpolation=cv2.INTER_AREA)

touched = set()
for z in range(16, 21):
    tx, ty = (LON + 180) / 360 * 2 ** z, (1 - math.asinh(math.tan(math.radians(LAT))) / math.pi) / 2 * 2 ** z
    x0, y0, n = int(tx) - 1, int(ty) - 1, 3
    mpp = 156543.034 * math.cos(math.radians(LAT)) / 2 ** z
    for layer, grow, soft in (('kelp', 0.45, 0.25), ('seabed', 1.0, 0.8)):
        im = np.zeros((768, 768, 4), np.float32); have = {}
        for i in range(3):
            for j in range(3):
                t = bake.load(layer, z, x0 + i, y0 + j)
                if t is not None:
                    have[i, j] = 1; im[j * 256:j * 256 + 256, i * 256:i * 256 + 256] = np.asarray(t)
        k = mask(z, x0, y0, n, grow, soft)[..., None]
        if layer == 'kelp':
            new = im.copy(); new[..., 3:] *= 1 - k
        else:
            new = im * (1 - k) + np.roll(im, round(6 / mpp), 0) * k
        for (i, j) in have:
            sl = np.s_[j * 256:j * 256 + 256, i * 256:i * 256 + 256]
            if (np.abs(np.round(new[sl]) - im[sl]) > 0.5).any():
                p = os.path.join(ROOT, 'tiles', layer, str(z), str(x0 + i), f'{y0 + j}.webp')
                Image.fromarray(np.round(new[sl]).astype(np.uint8)).save(p, quality=90, method=4)
                touched.add((z, x0 + i, y0 + j)); print(layer, z, x0 + i, y0 + j)
for t in sorted(touched): bake.bake(t)
print(len(touched), 'squares baked')
