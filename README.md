# Cabbage Tree Bay underwater map

Served at https://app.viz.net.au/ctb-map/

- `index.html` – layered map for divers and snorkellers (Leaflet). Every seabed type, the Dec 2026 seagrass survey, depths, lines and objects switch on and off; background is illustrated or the NSW aerial.
- `boat.html` – simple page for boaters: the phone's GPS position against the seagrass. Position never leaves the phone.
- `data/` – GeoJSON (WGS84): zones, points, Dec 2026 survey (seagrass bands + soundings below chart datum), surveyed area.
- `tiles/` – XYZ WebP tiles z16–20 painted from the zone map.
- `build/` – the scripts that made them (inputs live in Drive `VIZ/MAPS/CTB/build-2026-12`).

Georeference: hand-drawn map fitted to 6 published GPS fixes (RMS 2.7 m). Not for navigation.
Imagery © Spatial Services NSW. Map content CC BY-NC-ND, VIZ.
