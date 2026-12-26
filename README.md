# StoneMaker

Layered-filament jade, marble and granite looks for 4-tool printers.

[![Download for Windows](https://img.shields.io/badge/%E2%AC%87%20Download-Windows-2E8B57?style=for-the-badge&logo=windows&logoColor=white)](https://github.com/JonNexus7/StoneMaker/releases/latest/download/StoneMaker-Setup.exe)
[![Support me on Ko-fi](https://img.shields.io/badge/Ko--fi-Support%20StoneMaker-FF5E5B?style=for-the-badge&logo=ko-fi&logoColor=white)](https://ko-fi.com/jons618960)

Download and run the installer ([details](#the-app)). All versions, and a portable zip, are on the [Releases](https://github.com/JonNexus7/StoneMaker/releases) page.

**Print your models so they look carved from jade, marble or granite, using four ordinary filaments.**

<p align="center">
  <img src="docs/images/venus-icy-emerald-vein.jpg" alt="Two 145 mm Venus statues printed with StoneMaker in Icy jade and Emerald vein jade" width="45%">
  <img src="docs/images/venus-jade-turntable.webp" alt="The two jade Venus statues turning" width="45%">
</p>

*A 145 mm Venus in Icy jade (left) and Emerald vein jade (right), printed together on a Snapmaker U1. Model: [Venus](https://www.printables.com/model/589085-venus) by Peter Farell, a remix of Venus by Connections XR, CC BY 4.0.*

![Nine jade looks printed with StoneMaker](docs/images/jade-reference-card.jpg)

## What it's for

Real jade and marble get their look from depth. Light goes into the stone, bounces off what's underneath and comes back out tinted, so you see soft clouds, glowing white patches and veins that seem to sit *under* the surface. A single filament, or a texture painted on the outside, can't do that.

StoneMaker builds that depth into the print. It takes any closed 3D model and splits it into up to four parts, one per filament, layered under the surface the way the real stone is:

- **Jade:** a translucent green skin that varies in depth over a white core, waxy-white patches, and darker green veins underneath.
- **Marble:** a body of white, grey or black with veins that wander through it and fade softly at their edges. Veins bend, branch apart and vary in width, so even a big statue doesn't show regular stripes, and **Vein strength** turns them down toward the near-flawless stone of a fine sculpture. **Statuary** has only a few pale wisps, and soft blue-grey clouds under the white, like Michelangelo's David.
- **Granite:** crystal grains of white, glassy grey and black flakes.

Because translucent filament lets light through, how deep each layer sits shows up as colour and depth in the finished print. You need a printer that can print four filaments in one job. The filaments are ordinary ones: a translucent colour, natural (uncoloured), opaque white, and one accent colour.

**Best on a tool changer** such as the Snapmaker U1 or Prusa Core One INDX. These prints switch filament on almost every layer, often thousands of times in a statue. On a tool changer each switch is quick and wastes only a little filament in the prime tower. On a single-hotend printer with a filament switcher (AMS, MMU and similar), every change means unloading, loading and purging, so the same print takes many times longer and wastes far more filament. It works, but keep to small pieces such as the test domes.

You can use it to:
- turn figurines, busts, vases and jewellery into convincing stone pieces,
- pick from tested presets, or tune your own look with sliders and save it,
- share your look with others as a recipe file or a one-line code.

![Five marble and five granite looks printed with StoneMaker](docs/images/stone-looks.jpg)

*Top row, marble: Carrara, Calacatta, Statuary, Bardiglio and Nero Marquina. Bottom row, granite: Coarse white, Bianco Sardo, Salt and pepper, Fine and Impala. Printed as 40 mm tiles and 26 mm domes.*

<p align="center">
  <img src="docs/images/venus-calacatta-bardiglio.jpg" alt="Two 145 mm Venus statues printed with StoneMaker: Calacatta and Bardiglio" width="45%">
  <img src="docs/images/venus-turntable.webp" alt="The two Venus statues turning" width="45%">
</p>

*The same Venus in Calacatta (left) and Bardiglio (right).*

It is a classical algorithm (noise fields, distance transforms and mesh booleans), not machine learning, so the same recipe always gives the same result.

> **Status: early.** There's a desktop app with sliders and a preview, and a command-line tool. Every preset marked *tested* has been printed on a Snapmaker U1.

## The app

![The StoneMaker app](docs/images/app-screenshot.jpg)

Open a model (or click **Use test dome**), pick a preset (**Browse looks…** shows a photo of each one, printed on a test dome or tile), and adjust it with the sliders. Hover over any setting to see what it does. The preview updates a second or two after each change. It's approximate: it shows the pattern, its scale, and roughly how deep and how white each area will look. In the **Filaments** box, enter what's loaded on each tool of your printer: colour, name and TD, or pick it from the filament library with **Library…** (about 3,000 filaments from FilamentColors.xyz and Polymaker, around 1,100 with TD). StoneMaker remembers two such lists between sessions, one for jade looks and one for marble and granite looks, since you swap spools between them: picking a look switches to its list, and your edits stay with it. For each look it picks the best tool for every role and flags (⚠) any role whose filament differs a lot from what the look was designed with. You can change any role's tool by hand. When you like it, click **Make 3MF**.

The 3D view has a **ViewCube** in the corner, like CAD tools: click a face, edge or corner to swing to that view, or drag the cube to turn the view. There are also **Fit**, **Iso**, **Front**, **Side** and **Top** buttons, and a floor with a 10 mm grid.

**Render…** makes a realistic picture of the stone from the angle you're looking at. Instead of estimating each colour like the preview, it follows light into the layers of filament, where it scatters, picks up colour and comes out somewhere else. On a recent NVIDIA laptop card that takes from a second or two for black marble to about half a minute for white looks, after up to a minute to get a new model or look ready. It needs a graphics card whose driver supports OpenCL, as current NVIDIA, AMD and Intel drivers normally do. You can choose where the light comes from, adjust the contrast and shine without rendering again, and save the picture. Layer lines are only hinted at, and gaps and infill are left out, so a real print looks a little rougher.

<p align="center">
  <img src="docs/images/render-glutinous-jade.jpg" alt="A render, made in StoneMaker, of a Venus statue in Glutinous jade" width="60%">
</p>
<p align="center"><em>Rendered by StoneMaker's in-app rendering engine: the same Venus in Glutinous jade.</em></p>

<p align="center">
  <img src="docs/images/elephant-print-and-render.jpg" alt="A printed Nero Marquina elephant next to StoneMaker's render of it, with the same veins in the same places" width="80%">
</p>
<p align="center"><em>Left: a 100 mm elephant printed in Nero Marquina on a Snapmaker U1. Right: the same model and look, rendered in StoneMaker with the contrast turned up.</em></p>

**Save recipe**, **Open recipe**, **Copy share code** and **Paste share code** save and share your settings (see [Recipes](#recipes-save-and-share-your-settings)).

**Windows:** [download StoneMaker-Setup.exe](https://github.com/JonNexus7/StoneMaker/releases/latest/download/StoneMaker-Setup.exe) and run it. It installs for your user account only (no admin rights needed), adds StoneMaker to the Start menu, and can be removed from **Settings → Apps** like any other app. Windows may warn that the installer is from an unknown publisher, because it isn't code-signed yet: click **More info → Run anyway**. Your settings and filament list are kept when you update or reinstall. Once a day the app asks GitHub whether there's a newer release, and if there is, an **Update available** button appears at the top right (nothing about you is sent; untick the check in **About** to stop it).

Prefer not to install? The Releases page also has **StoneMaker-windows.zip**: right-click it, choose **Properties**, tick **Unblock**, then extract it and run **StoneMaker** from the folder.

The install folder also has **stonemaker-cli**, the command-line tool.

**From Python** (Windows, Mac or Linux): `pip install "stonemaker[gui] @ git+https://github.com/JonNexus7/StoneMaker"`, then run `stonemaker-gui`.

## Install the command-line tool

Python 3.10 to 3.14. (Python 3.15 is too new for now: one of the libraries StoneMaker uses has no ready-made 3.15 package yet.)

```bash
pip install git+https://github.com/JonNexus7/StoneMaker
```

**On Windows**, install Python 3.14 from python.org (tick "Add python.exe to PATH"). Then download this repository with **Code → Download ZIP**, extract it, open a terminal in the extracted folder and run:

```
py -3.14 -m pip install .
py -3.14 -m stonemaker presets
```

Use `py -3.14 -m stonemaker` wherever this README says `stonemaker`. If Windows offers to change "App execution aliases" when you install Python, accept and switch on the Python entries.

A preset that doesn't use a role (for example, Icy has no dark-green veins) makes a file with fewer than four parts. StoneMaker says which part it left out.

## Quick start

```bash
stonemaker presets                                        # list the built-in looks
stonemaker make frog.stl -p jade/icy -o frog-icy.3mf      # make a print file
stonemaker make bust.stl -p marble/nero-marquina --scale 65 -o bust.3mf
```

Open the 3MF in Snapmaker Orca, OrcaSlicer or Bambu Studio. Each part is already assigned to its tool. Your own printer, filament and process profiles are used for everything else.

A 26 mm test dome takes about 30 seconds. Big models take several minutes: an 80 mm tall dragon takes about 6 minutes and needs about 6 GB of memory. If you run out, use a coarser grid, for example `--voxel 0.14`.

## Presets

| Preset | Look |
|---|---|
| `jade/glass` | Clear, glassy skin over white with a few dark-green spots |
| `jade/icy` | Pale, icy and translucent with soft waxy-white areas |
| `jade/glutinous` | Mostly soft waxy white under a thicker clear skin |
| `jade/fine-bean` | Fine-grained, small-scale clouds of jade and white |
| `jade/bean` | Grainier, small speckled clouds with more white |
| `jade/moss-in-snow` | White snow with strong patches of dark-green moss |
| `jade/emerald-vein` | Cloudy jade with long dark-green veins |
| `jade/oil-green` | Deep, even green |
| `jade/celadon` | Even, pale green-grey |
| `marble/bardiglio` | Blue-grey body with lighter veins and thin dark streaks |
| `marble/nero-marquina` | Black body with white veins and soft grey edges |
| `marble/calacatta` | White body with bold grey veins and a black spine |
| `marble/carrara` | White body with soft grey veins, no black |
| `marble/statuary` | Fine statuary marble: clean white, with a few fine veins that surface and sink back into the stone, and faint clouds |
| `granite/fine` | Fine white granite with grey quartz and small black flakes |
| `granite/salt-and-pepper` | White granite evenly peppered with black |
| `granite/bianco-sardo` | Light grey granite: white, pale grey quartz and scattered black |
| `granite/impala` | Dark granite: glassy grey and black with a few white flecks |
| `granite/coarse-white` | Big white and grey crystals with clumped black flakes |

Granites print a thin wall of natural over everything (**Natural wall**, 0.45 mm). It smooths the surface and adds a sheen, at the cost of slightly softer colours. You can set it to 0, but then every grain is a separate island at the surface and the print comes out rough and blobby.

## Filament roles

Presets name **roles**, and you choose the filament for each one in the app's Filaments panel (or with `-f` on the command line).

| Slot | Jade | Marble | Granite |
|---|---|---|---|
| 1 | **skin**: translucent jade green | **dark**: black | **flake**: black |
| 2 | **clear**: natural (uncoloured) | **clear**: natural | **clear**: natural |
| 3 | **core**: opaque white | **core**: opaque white | **core**: opaque white |
| 4 | **accent**: translucent dark green | **accent**: translucent grey | **accent**: translucent grey |

How translucent a filament is matters as much as its colour. That's measured as **TD** (transmission distance): low means opaque, high means see-through.

### Recommended filaments

These are what every preset was tuned and print-tested with, and what the app loads by default:

| Role | Filament | Colour | TD |
|---|---|---|---|
| clear (all looks) | Polymaker Panchroma Translucent PLA, **Translucent Natural** | #E8E6D0 | 21 |
| jade skin | Polymaker Panchroma Translucent PLA, **Translucent Jade** (Extra-Translucent) | #AAF2D6 | 20 |
| jade accent | Polymaker Panchroma Translucent PLA, **Translucent Green** (Extra-Translucent) | #008729 | (a TD meter can't read it) |
| stone accent | Polymaker Panchroma Translucent PLA, **Translucent Grey** | #9199A4 | 11.5 |
| core | any opaque white PLA (tested with Inland and SUNLU basic white) | | 7.5 to 10 |
| dark, flakes | any opaque black PLA | | |

The translucent layers are the part that's hard to substitute: the depth comes from seeing through them, and very few PLAs are this clear. Similarly clear PETG and PCTG exist, but the presets haven't been tried with them, and PLA and PETG shouldn't share a print. Other filaments will work, but expect different results and print a test dome before a big model. In the app, **Defaults** in the Filaments panel puts these back.

#### "Opaque" white isn't fully opaque

The looks ask for an opaque white, but in very thin layers even an opaque filament lets some light through. The marbles make use of that: grey clouds and soft veins sit under one or two 0.2 mm layers of white, so they show through as faint, blurred shadows, as they do in real stone.

How much shows through depends on the white. Filaments sold simply as white PLA vary a lot: with one the clouds may be plain to see, and with another nearly gone. For the best marble results, measure yours with **Calibrate…** (below), and StoneMaker adjusts the depth of the white to suit it. It matters most for Statuary, then Carrara and Calacatta. In the other looks the white is thick enough, or bare enough, that any opaque white works.

### Calibrate your filaments

Printed translucent filament is darker and less clear than its TD suggests, and it varies with the printer and settings. **Calibrate…** in the app's Filaments panel saves a small two-tile coupon printed with your loaded filaments. Print it, photograph both tiles lying flat in soft light (no direct sun or flash), and load the photo: StoneMaker reads the coupon and the preview then shows those filaments as they really print. The recommended Polymaker translucents (jade, natural, green and grey) come already measured this way on a Snapmaker U1.

The stone coupon also measures your white, in steps over black. Whites differ a lot in how well they cover: one 0.2 mm layer of a basic white hides only about half of what is under it, which decides how strongly veins and clouds just below the surface show through. The marbles were tuned with SUNLU White, measured this way. In looks that hide grey clouds or soft veins under the white (Statuary, Carrara, Calacatta), matching to your filaments makes that white cover thicker or thinner to suit yours, once your white is measured. Stone coupons printed before this row was added (marked v3) can still be read; they just don't measure the white.

With your filaments measured, **Match this look to my filaments** (on by default, under Used by this look) keeps each preset looking as it was designed: if your translucent filament is clearer or denser than the one the preset was tuned with, its layers print thicker or thinner (between half and double) so the look keeps the same depth. Colours stay your filaments' own, so a red or blue translucent gives a red or blue version of the same look. Filaments that haven't been measured are left as they are.

### Paint where the look should change

Veins and black flakes land wherever the pattern puts them, which can mean a dark vein across a statue's mouth, and sometimes you want the opposite: a carving like the Jadeite Cabbage, with a waxy white stalk and deep green leaves. Click **Paint** above the preview, pick a brush and drag over the model:

- **Keep clear** (C): plain, with no veins, flakes or spots (granite's main feldspar, marble's body, even jade).
- **White** (W): toward the look's lightest part: granite's white feldspar, the lighter of marble's body and veins (white veins in Nero Marquina), jade's waxy white. Jade can only turn white where the model is thick enough for white under its clear skin, so thin parts such as a small nose stay green.
- **Rich** (R): toward the darkest: black grains in granite, the darker of marble's body and veins, the deepest green jade with its accent spreading through.

**Strength** sets how far the brush goes (the number keys set it, 1 for 10% up to 0 for 100%): at 100% the area is fully plain, white or rich; less goes part of the way, so granite swaps that share of its grains and veins get thinner or wider. Where brushes overlap the last stroke wins, so you can paint white over rich to fix an edge. A ring on the model shows the brush and painted areas are tinted in the brush's colour (blue, amber, magenta), lighter for a weaker brush; the **Erase** brush (E), or Shift-drag with any brush, rubs painting out just under the ring, like an eraser (at less than 100% strength it fades it); **Ctrl + mouse wheel**, as in Orca, or **[** and **]** change the brush size; **right-drag**, or **Alt + drag** on a trackpad, turns the view so you can paint round corners. The pattern frays out naturally just beyond the painted area, and everywhere else stays exactly as it was. The painting belongs to the model, not the look: it's kept for that model and comes back whenever you open it, whichever look you choose.

## Recipes: save and share your settings

A **recipe** is every setting plus the filament for each role, saved as a small `.stone.json` file. The built-in presets are recipes too. Recipes never contain your model or anything painted on it, so sharing one never shares a model.

```bash
# start from a preset, change settings, set your filaments, save it
stonemaker recipe -p jade/moss-in-snow --set nat_share=0.6 \
    -f "accent=4,Polymaker Emerald,#0B7A3B" --name "Snowier moss" --author Jon -o snowier.stone.json

stonemaker make frog.stl -r snowier.stone.json -o frog.3mf

# share it as one line of text you can paste in a forum post
stonemaker share snowier.stone.json
#  SM1:eNpFUU1vgkAQ_StkeuhlQ0ChNN7U0...

# use a code someone posted (or save it as a recipe file)
stonemaker make frog.stl -c "SM1:eNpF..." -o frog.3mf
stonemaker unshare "SM1:eNpF..." -o their-recipe.stone.json
```

Someone else's recipe names *their* filaments. `match` suggests the closest of yours, by colour and TD, and warns when a swap will change the look (for example, an opaque green standing in for a translucent one):

```bash
stonemaker match -c "SM1:eNpF..." -l my-filaments.json
```

`my-filaments.json` is a list like `[{"name": "Inland White", "color": "#FFFFFF", "td": 3.7}, ...]`.

## Printing tips

What worked on a Snapmaker U1 in Snapmaker Orca:

- **Print a sample card first.** Each [release](https://github.com/JonNexus7/StoneMaker/releases/latest) has a jade card and a stone card (`StoneMaker-jade-card.3mf`, `StoneMaker-stone-card.3mf`) with one test dome per look. Printing one with your own filaments shows what every look does on your printer before you commit to a big model.
- **Use the Arachne wall generator.** StoneMaker's 3MF files turn it on for the model by themselves (it shows as the object's own setting in Orca), so this only matters if you change it back or copy the model into another project. The outer skins are only 0.3–0.4 mm thick, thinner than one line from a 0.4 mm nozzle. The Classic generator drops walls that thin, so the layer under the skin shows through in patches and curved surfaces come out rough. Arachne varies the line width to print them.
- **Set the layer height in StoneMaker, not the slicer.** Choose it under **Layer height** before saving (0.2 mm is standard; 0.16, 0.12, 0.1 and 0.08 mm are there too). It goes into the 3MF as the object's own setting (in Orca, look under **Objects**; the **Global** settings still show your profile's layer height, but the object's is used), because on flat tops StoneMaker keeps the boundaries between colours clear of the heights where the slicer cuts each layer; a boundary right on a cut prints as jagged shards of both colours. It allows for a first layer of 0.2 or 0.25 mm. Thinner layers give smoother slopes and fades, but need more tool changes: 0.1 mm takes about twice as many as 0.2 mm. The looks were tuned and test-printed at 0.2 mm. The calibration coupons always print at 0.2 mm, which their steps are made for. With a prime tower, every model on a plate needs the same layer height.
- **Infill is set for each part, so the slicer's global infill isn't used.** The part that fills the middle of the model gets 15% Lightning, which saves filament but leaves the lower parts nearly hollow; the stone layers around it get 100%, so no gaps show through them. For a stiffer print, pick the filling part under **Objects** in Orca (white for most looks, black for Nero Marquina) and change its infill pattern, for example to gyroid. Leave the other parts at 100%.
- **Leave the surface as printed.** Each line of the clear skin is a tiny rounded lens. Under it, the layers of white, grey and clear sit in bands, so the stone changes as you move: milky white seen straight on, deeper and glassier with soft shapes appearing at a slant, like light getting into real marble. Sanding or a clear coat flattens those lenses and the effect with them.
- **Turn off automatic filament backup** (the printer switching to another tool when a spool runs out). Every tool holds a different colour here, so the print would carry on in the wrong one. With it off, the printer should stop and wait for a new spool.
- **Dry every filament first.** Wet filament strings badly through tool changes.
- After opening the 3MF, press **Sync** so the filaments match the tools loaded on the printer, and check that each tool has the right filament profile.
- **Print translucent filaments a little hotter than opaque ones**, roughly 10 °C above what you'd use for the opaque white. Hotter layers fuse more completely, with fewer trapped air gaps, so the translucent parts come out clearer and show more depth. The best temperatures still depend on your filament and printer.
- **Tool changes:** a 20 s preheat with standby at −60 °C removed the pause at each change.
- Spiral z-hop of 0.2 mm on all surfaces, and 0.8 mm retraction.
- Give the prime tower an opaque white wall when white is on most layers, and never mix PLA and PETG on it. Place it beside the model.
- Supports from the build plate only are usually enough.
- StoneMaker places every model at the bed centre. If you load several onto one plate, press **Arrange** (A) before slicing.
- Some fine hairs between parts are normal with this many tool changes. A quick pass with a hot-air gun removes them.
- Judge colours on a white or neutral background, under daylight-balanced light (about 6000 K).
- The preview is matched to prints made with the settings above. Settings that close up the tiny gaps between lines and layers (more flow, slower outer walls, hotter translucent filament) make prints clearer than the preview shows; settings that leave more gaps make them cloudier.

## How it works

1. The model is voxelised (0.1 mm by default) and a distance transform measures how deep each point is below its nearest surface.
2. A pattern (clouds, veins or crystal grains) is evaluated on the surface, and every point inside takes the look of its nearest surface point, so the layering follows any shape.
3. Rules keep thin parts printable. For example, waxy white is only placed where there's room for the clear skin and a real white core behind it. The bed face never gets veins or patches.
4. Each material is meshed with marching cubes and cut against the original model with exact mesh booleans, so the parts fill the model with no gaps or overlaps.

Code layout: `stonemaker/engines/` (jade, marble, granite), `recipe.py` (recipe files, share codes, filament matching), `voxel.py`, `parts.py`, `threemf.py`, `cli.py`.

## Roadmap

- More painting brushes: pull veins or colour toward an area (whiter / greener, gradients), as well as keeping it clear
- Mac and Linux app downloads
- The next round of Calacatta
- Make a sample card of your own looks from inside the app
- An option for the Classic wall generator (skins at least one line wide)
- A slicer plugin

## Credits

- Filament colours and TD values in the filament library come from [FilamentColors.xyz](https://filamentcolors.xyz), licensed CC BY 4.0. The library ships as a snapshot taken when the app was built; **Download latest** in the library window fetches the current list.
- Polymaker filament colours and TD values are courtesy of [Polymaker](https://wiki.polymaker.com/polymaker-products/more-about-our-products/hex-codes-and-transmission-distances), included with their permission. For Polymaker filaments they take priority over community measurements. See [docs/data-permissions.md](docs/data-permissions.md).

- The elephant is by Kirill 1984 ([Printables](https://www.printables.com/model/1162610)), public domain (CC0).
- The Venus statue in the photos and the render is [Venus](https://www.printables.com/model/589085-venus) by Peter Farell (Printables), a remix of Venus by Connections XR (Sketchfab), licensed CC BY 4.0. Only photos of the prints are included here, not the model.

## Licence

GPL-3.0. See [LICENSE](LICENSE). If you share a modified version, you need to share its source too.

If StoneMaker is useful to you, you can support its development on [Ko-fi](https://ko-fi.com/jons618960).
