"""Flatten the map's default tile stack into one picture per square (owner, 20 Dec 2026: "compact the map").

The page normally stacks up to 12 transparent tile layers per square. This bakes the default view, every
seabed and survey layer on, into two ready-made sets:
  tiles/flat_uw/   Underwater style (the default): the stack plus the depth tint
  tiles/flat_nat/  Natural style: the stack without the tint
The page shows a flat set while every default layer is on, and falls back to the separate layers as soon as
one of them is switched off, so the switches keep working.

The stack mirrors index.html exactly: same order, same per-layer bounds (old layers inside BOUNDS.tex, strip
layers inside [WW, west.E], west_uwtint only in tile columns wholly west of BOUNDS.tex.W), black map
background, and the black mask west of BOUNDS.all.W.

RERUN after any tile change (paint passes, build/westext/rerun.sh), then bump TV in index.html.
Run from the repo root: python build/bake.py
"""
import os, sys, json, math, re
from concurrent.futures import ProcessPoolExecutor
from PIL import Image

sys.path.insert(0, r"C:\Users\stica")
try:
    import heavyq
except ImportError:
    heavyq = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TILES = os.path.join(ROOT, "tiles")
B = json.loads(re.search(r"window\.BOUNDS\s*=\s*(\{.*\})", open(os.path.join(ROOT, "bounds.js"), encoding="utf8").read(), re.S).group(1))
TEX, WEST, ALL = B["tex"], B["west"], B["all"]
WW = max(WEST["W"], ALL["W"])

# draw order: tilePane in the order index.html adds the layers, then the 'uw' pane above it
BASE = [("painted", "tex"), ("west_painted", "west"), ("seabed", "tex"), ("west_seabed", "west"),
        ("kelp", "tex"), ("shore", "tex"), ("deepreef", "tex"), ("boulders", "tex"), ("fringe", "tex"), ("seagrass", "tex")]
TINT = [("uwtint", "tex"), ("west_uwtint", "westonly")]
ZOOMS = range(15, 21)


def lon(x, z): return x / 2 ** z * 360 - 180
def lat(y, z): return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / 2 ** z))))


def tile_box(z, x, y):  # W, E, N, S
    return lon(x, z), lon(x + 1, z), lat(y, z), lat(y + 1, z)


def wanted(rule, z, x, y):
    W, E, N, S = tile_box(z, x, y)
    if rule == "tex":
        b = (TEX["W"], TEX["E"], TEX["N"], TEX["S"])
    else:
        b = (WW, WEST["E"], WEST["N"], WEST["S"])
    hit = W < b[1] and E > b[0] and S < b[2] and N > b[3]
    if rule == "westonly":
        hit = hit and E <= TEX["W"]
    return hit


def load(name, z, x, y):
    p = os.path.join(TILES, name, str(z), str(x), f"{y}.webp")
    if not os.path.exists(p): return None
    im = Image.open(p).convert("RGBA")
    return im if im.size == (256, 256) else im.resize((256, 256), Image.LANCZOS)


def mask_west(im, z, x, y):
    W, E, _, _ = tile_box(z, x, y)
    if W >= ALL["W"]: return im
    cut = min(256, max(0, round((ALL["W"] - W) / (E - W) * 256)))
    if cut: im.paste((0, 0, 0, 255), (0, 0, cut, 256))
    return im


def bake(job):
    z, x, y = job
    canvas = Image.new("RGBA", (256, 256), (0, 0, 0, 255))
    got = False
    for name, rule in BASE:
        if wanted(rule, z, x, y):
            t = load(name, z, x, y)
            if t is not None: canvas.alpha_composite(t); got = True
    if not got: return 0
    out = 0
    for kind, layers in (("flat_nat", []), ("flat_uw", TINT)):
        im = canvas.copy()
        for name, rule in layers:
            if wanted(rule, z, x, y):
                t = load(name, z, x, y)
                if t is not None: im.alpha_composite(t)
        im = mask_west(im, z, x, y)
        d = os.path.join(TILES, kind, str(z), str(x)); os.makedirs(d, exist_ok=True)
        im.convert("RGB").save(os.path.join(d, f"{y}.webp"), "WEBP", quality=82, method=6)
        out += 1
    return out


def jobs():
    seen = set()
    for name, _ in BASE:
        for z in ZOOMS:
            zd = os.path.join(TILES, name, str(z))
            if not os.path.isdir(zd): continue
            for xs in os.listdir(zd):
                for f in os.listdir(os.path.join(zd, xs)):
                    if f.endswith(".webp"): seen.add((z, int(xs), int(f[:-5])))
    return sorted(seen)


if __name__ == "__main__":
    if heavyq: heavyq.hold("ctb-map bake.py")
    J = jobs()
    print(len(J), "squares to bake", flush=True)
    with ProcessPoolExecutor() as ex:
        n = sum(ex.map(bake, J, chunksize=16))
    print(n, "tiles written", flush=True)
