# Boulder band, 23 Dec 2026 (owner)

The kelp/vegetated band between the barren boulders and the sand, from The Big Cube south to the
Fairy Bower rocks, is boulders all the way to the sand line. Outline traced from the owner's screenshot
(tracing only, the screenshot is not kept): `band_outline.json`, fitted to The Big Cube, Stargazer Rock,
Motorbike 2 and The Arch (residuals under 1 m).

- `band_paint.py`: paint2.py's zone set-up, then the band (kelp inside the outline, and kelp or sand
  slivers within 5 m of it that sit between the band and the boulders) gets a second boulder field
  (seed 52) under the old one, so the old boulders and every other layer stay exactly as they were.
  Writes T_bandboulders.png, T_bandkelp.png (kelp cut out of the band).
- `band_tile.py <repo>/tiles`: tiles old and new layers the same way and writes only the pixels that
  differ into the live kelp and boulders tiles (the 22 Dec east-coast patch is untouched).
- Then `python build/bake.py` and a new TV.

Run both from the paint2.py working folder (it holds the inputs).
