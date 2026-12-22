"""Flatten the map's default tile stack into one picture per square (owner, 20 Dec 2026: "compact the map").

The page normally stacks up to 12 transparent tile layers per square. This bakes the default view, every
seabed and survey layer on, into two ready-made sets:
  tiles/flat_uw/   Underwater style (the default): the stack plus the depth tint
  tiles/flat_nat/  Natural style: the stack without the tint
The page shows a flat set while every default layer is on, and falls back to the separate layers as soon as
one of them is switched off, so the switches keep working.

The stack mirrors index.html exactly: same order, same per-layer bounds (old layers inside BOUNDS.tex, strip
layers inside [WW, west.E], west_uwtint only in tile columns wholly west of BOUNDS.tex.W), black map
background, and the black mask west of BOUNDS.all.W. 22 Dec 2026: plus the east and south extension layers
(BOUNDS.east / BOUNDS.south, tints partitioned by tile, see wanted()) and z15 made by downsampling z16.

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
EAST, SOUTH = B.get("east"), B.get("south")   # 22 Dec 2026: the North Head extension (build/eastext)
WW = max(WEST["W"], ALL["W"])

# draw order: tilePane in the order index.html adds the layers, then the 'uw' pane above it
BASE = [("painted", "tex"), ("west_painted", "west"), ("south_painted", "south"), ("east_painted", "east"),
        ("seabed", "tex"), ("west_seabed", "west"), ("south_seabed", "south"),
        ("kelp", "tex"), ("shore", "tex"), ("deepreef", "tex"), ("boulders", "tex"), ("fringe", "tex"), ("seagrass", "tex"),
        ("east_seabed", "east")]   # round 3 (22 Dec 2026): east_seabed ABOVE the old reef layers: it crossfades over the old map's last 15 m
TINT = [("uwtint", "tex"), ("west_uwtint", "westonly"), ("south_uwtint", "southonly"), ("east_uwtint", "eastonly")]
ZOOMS = range(16, 21)
LOWZ = [15]   # baked by 2x2 downsampling the flat tiles one zoom up (the old layers have no z15 of their own)


def lon(x, z): return x / 2 ** z * 360 - 180
def lat(y, z): return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / 2 ** z))))


def tile_box(z, x, y):  # W, E, N, S
    return lon(x, z), lon(x + 1, z), lat(y, z), lat(y + 1, z)


def wanted(rule, z, x, y):
    W, E, N, S = tile_box(z, x, y)
    if rule == "tex":
        b = (TEX["W"], TEX["E"], TEX["N"], TEX["S"])
    elif rule in ("east", "eastonly"):
        if not EAST: return False
        b = (EAST["W"], EAST["E"], EAST["N"], EAST["S"])
    elif rule in ("south", "southonly"):
        if not SOUTH: return False
        b = (max(SOUTH["W"], ALL["W"]), SOUTH["E"], SOUTH["N"], SOUTH["S"])
    else:
        b = (WW, WEST["E"], WEST["N"], WEST["S"])
    hit = W < b[1] and E > b[0] and S < b[2] and N > b[3]
    touches_tex = W < TEX["E"] and E > TEX["W"] and S < TEX["N"] and N > TEX["S"]
    if rule == "westonly":
        hit = hit and E <= TEX["W"]
    # the tints partition by tile (build/eastext/e7_tint.py): uwtint owns every tile touching BOUNDS.tex, east_uwtint the
    # other tiles reaching east of tex.E, south_uwtint the tiles wholly south of tex.S and not east of tex.E
    if rule == "eastonly":
        hit = hit and not touches_tex and E > TEX["E"]
    if rule == "southonly":
        hit = hit and N <= TEX["S"] and E <= TEX["E"]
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
    for z in LOWZ:
        m = 0
        for kind in ("flat_nat", "flat_uw"):
            up = os.path.join(TILES, kind, str(z + 1))
            par = set()
            for xs in os.listdir(up):
                for f in os.listdir(os.path.join(up, xs)):
                    if f.endswith(".webp"): par.add((int(xs) // 2, int(f[:-5]) // 2))
            for x, y in sorted(par):
                big = Image.new("RGB", (512, 512), (0, 0, 0))
                for dx in (0, 1):
                    for dy in (0, 1):
                        p = os.path.join(up, str(2 * x + dx), f"{2 * y + dy}.webp")
                        if os.path.exists(p): big.paste(Image.open(p).convert("RGB"), (256 * dx, 256 * dy))
                d = os.path.join(TILES, kind, str(z), str(x)); os.makedirs(d, exist_ok=True)
                big.resize((256, 256), Image.LANCZOS).save(os.path.join(d, f"{y}.webp"), "WEBP", quality=82, method=6); m += 1
        print(m, "z%d tiles downsampled" % z, flush=True)
