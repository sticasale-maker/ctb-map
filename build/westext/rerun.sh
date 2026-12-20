# full rerun order for the west strip (w14). s17 never alone: it composites over existing reef. Run from the scratch westext dir.
set -e
cd /c/Users/stica/AppData/Local/Temp/claude/s/232770291421/scratchpad/westext
python s18_walkclasses.py
python s2b_landpaint.py
python s3b_sea.py
rm -rf /c/Users/stica/repos/ctb-map/tiles/west_painted /c/Users/stica/repos/ctb-map/tiles/west_seabed /c/Users/stica/repos/ctb-map/tiles/west_uwtint
python s4_tile.py
rm -rf /c/Users/stica/repos/ctb-map/build/westext/backup_west_s4
python s13_spur.py
python s15_loop3.py
python s17_reef.py
python s19_walkpaint.py
python s20_corner.py
python s21_uwseam.py
echo ALLDONE

# then flatten the default view into tiles/flat_uw + tiles/flat_nat (owner 20 Dec 2026), and bump TV in index.html
cd "$(git rev-parse --show-toplevel)" && python build/bake.py
