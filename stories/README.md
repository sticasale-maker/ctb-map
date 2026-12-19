# Pictures in the story bubbles (the blue (i) on the map, and the popups of objects such as the motorbikes)

You can add or change a picture yourself on github.com, with no code.

1. Open https://github.com/sticasale-maker/ctb-map/tree/main/stories
2. **Add file > Upload files**, drop the picture, and name it as in `pictures.json`
   (Fairy Bower: `fairy-bower.jpg`, Poo Rock: `poo-rock.jpg`, Goggles Graveyard: `goggles-graveyard.jpg`, Weedyland: `weedyland.jpg`, Sydney Coral Gardens: `coral-gardens.jpg`, Motorbike 2: `motorbike-2.jpg`, Motorbike 3: `motorbike-3.jpg`). Keep it under about 500 KB (around 1200 px wide).
   Uploading a file with the same name replaces the old one.
3. Optional: open `pictures.json`, tap the pencil, and fill in
   - `caption`: a line shown under the picture
   - `credit`: who made it. It is shown under the picture and added to the map's Credits.
4. **Commit changes**. The live map shows it within about 10 minutes (reload the page).

To remove a picture, delete the file (or set `"file": ""`). If the file is missing,
the bubble simply shows no picture.

Only upload pictures you have the right to publish: your own, out of copyright
(in Australia, photos taken before 1955), or with the owner's written permission.
