# full rerun order for the east box (North Head to just past Blue Fish Point) and the plain south land band (22 Dec 2026).
# Run from a scratch copy of build/eastext (the intermediates are big and stay out of the repo). Needs westext's
# depthfield.npy (old seabed depth field, path in e5_sea.py) and the old layer tiles in the repo.
set -e
python e1_depth.py                 # 2018 LiDAR -> data/depth_seed2018.{json,png} (copy from out/) + dem_cal_union.npy
cp out/depth_seed2018.json out/depth_seed2018.png /c/Users/stica/repos/ctb-map/data/
python /c/Users/stica/repos/ctb-map/build/contours_seed2018.py dem_cal_union.npy
python e2_fetch.py                 # boxes (east_bounds.json, south_bounds.json), NSW Imagery z19
# OSM: curl -A ctb-map-build "https://api.openstreetmap.org/api/0.6/map?bbox=151.289867,-33.8095,151.3105,-33.79425" -o osm_east.xml
# then parse to osmland/land.json as westext/s1_fetch.py does
python e3_painted.py east
python e3_painted.py south
python e4_land.py east
python e4_land.py south            # round 3: the south band's NE corner sea, seeded from the east box's sea
python e3b_surf.py east            # surf out of the illustrated base
python e3b_surf.py south
# SEED Seabed Landforms for the union box (reef source for the east box)
curl -s "https://mapprod2.environment.nsw.gov.au/arcgis/rest/services/Coastal_Marine/SeabedLandforms/MapServer/0/query" --data-urlencode "geometry=151.2885,-33.8095,151.3105,-33.7930" --data "geometryType=esriGeometryEnvelope&inSR=4326&outSR=4326&spatialRel=esriSpatialRelIntersects&outFields=*&f=geojson" -o lf_union.geojson
cp /c/Users/stica/repos/ctb-map/build/westext/reeftex.py .
python e8_reefsrc.py               # report only: landforms vs LiDAR roughness against the old map's drawn reef
python e9_reef.py east             # -> east_reefA.npy (also 15 m inside the old box for the crossfade)
python e9_reef.py south            # -> south_reefA.npy
python e10_tint_rebuild.py         # old uwtint, west_uwtint (+ s21) and west_seabed on the corrected depth grid (once per grid change)
python e5_sea.py east
python e5_sea.py south
rm -rf /c/Users/stica/repos/ctb-map/tiles/{east,south}_{painted,seabed,uwtint}
python e6_tile.py east south
python e7_tint.py                  # LAST before the bake: partitions the tints, rewrites the old uwtint tiles on tex.E / tex.S
echo ALLDONE
# then flatten: cd "$(git rev-parse --show-toplevel)" && python build/bake.py   (and bump TV in index.html)
# ---- round 4 (22 Dec 2026): the old map's coast on the east side of the Shelly headland moved to the aerial waterline
# (reads the old map's T_*.png intermediates in the ctbmap scratch; old tiles are backed up once to r4/backup and patched from there)
python r4_crop.py                  # NSW z19 aerial on the old grid -> r4/tex_aerial.npy
python r4_water.py                 # aerial waterline (landward edge of the whitewater) -> r4/sea.npy
python r4_setup.py                 # fix box + fix_land.npy
python e5_sea.py fix               # sand by depth + tint on the new coast
python e9_reef.py fix              # SEED reef
WOUT="$(pwd -W)/r4/tiles/" SEABED_ONLY=1 python e6_tile.py fix
python r4_patch.py                 # patches old seabed/uwtint/reef layers/painted tiles in place
SEABED_ONLY=1 python e6_tile.py east   # east band reads the old seabed's water mask
python e7_tint.py
python r4_coastcheck.py            # report only: rest of the old coast vs OSM and the aerial
