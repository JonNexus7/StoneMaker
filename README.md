# StoneMaker

StoneMaker is an app that turns 3D models into four-filament prints that look like jade, marble or granite. It's meant for printers with four tools.

[![Download for Windows](https://img.shields.io/badge/%E2%AC%87%20Download-Windows-2E8B57?style=for-the-badge&logo=windows&logoColor=white)](https://github.com/JonNexus7/StoneMaker/releases/latest/download/StoneMaker-Setup.exe)
[![Support me on Ko-fi](https://img.shields.io/badge/Ko--fi-Support%20StoneMaker-FF5E5B?style=for-the-badge&logo=ko-fi&logoColor=white)](https://ko-fi.com/jons618960)

Download and run the installer ([details](#the-app)). All versions, and a portable zip, are on the [Releases](https://github.com/JonNexus7/StoneMaker/releases) page.

<p align="center">
  <img src="docs/images/venus-icy-emerald-vein.jpg" alt="Two 145 mm Venus statues printed with StoneMaker in Icy jade and Emerald vein jade" width="45%">
  <img src="docs/images/venus-jade-turntable.webp" alt="The two jade Venus statues turning" width="45%">
</p>

*A 145 mm Venus in Icy jade (left) and Emerald vein jade (right), printed together on a Snapmaker U1. Model: [Venus](https://www.printables.com/model/589085-venus) by Peter Farell, a remix of Venus by Connections XR, CC BY 4.0.*

![Nine jade looks printed with StoneMaker](docs/images/jade-reference-card.jpg)

## What it does

Light goes a little way into jade and marble before it comes back out, so you see what's under the surface as well as what's on it. StoneMaker copies this with layers of translucent and opaque filament. It splits your model into up to four parts, one for each filament, and arranges them in layers below the surface. A grey vein under half a millimetre of clear plastic looks softer and paler than one at the surface.

- **Jade** is translucent green over a white core. The green gets lighter or darker as its thickness changes, and some looks add white patches or dark green veins.
- **Marble** has a white, grey or black body. The veins fork and join like cracks in rock, and some fade out as they go deeper. You can turn them down with **Vein strength** if you're printing a sculpture and want fewer of them. **Sculptor's white** is meant for figures and faces: it's nearly plain white, with faint blue-grey clouds and a few soft veins that all stay under the surface.
- **Granite** is made of white, grey and black grains.

You need a translucent colour, a clear filament, opaque white and an accent colour. The clear one should be uncoloured and have high optical clarity. Ordinary "natural" PLA often isn't suitable, because a lot of it is a cloudy cream colour. The exact filaments I use are listed [below](#recommended-filaments). Without a clear filament you can still print every look, but it won't have the same depth: marble and granite lose their clear outer layer, and jade's white patches come out solid white.

**You really want a tool changer for this**, such as the Snapmaker U1 or Prusa Core One INDX. The printer changes filament several times on most layers, which adds up to thousands of changes in a statue. A tool changer does each one quickly and wastes only a little filament in the prime tower. A printer with one hotend and an AMS or MMU has to unload, load and purge every time. It works, but it takes many times longer and wastes a lot of filament, so stick to small pieces such as the test domes.

![Five marble and five granite looks printed with StoneMaker](docs/images/stone-looks.jpg)

*Top row, marble: Carrara, Calacatta, Statuary, Bardiglio and Nero Marquina. Bottom row, granite: Coarse white, Bianco Sardo, Salt and pepper, Fine and Impala. Printed as 40 mm tiles and 26 mm domes.*

<p align="center">
  <img src="docs/images/elephant-calacatta.jpg" alt="An elephant printed in Calacatta marble" width="24%">
  <img src="docs/images/elephant-statuary.jpg" alt="The same elephant in Statuary marble" width="24%">
  <img src="docs/images/elephant-sculptors-white.jpg" alt="The same elephant in Sculptor's white marble" width="24%">
  <img src="docs/images/elephant-nero-marquina.jpg" alt="The same elephant in Nero Marquina marble" width="24%">
</p>

*A 100 mm elephant in Calacatta, Statuary, Sculptor's white and Nero Marquina.*

<p align="center">
  <img src="docs/images/venus-marble.jpg" alt="Three Venus statues printed in Carrara, Statuary and Sculptor's white marble" width="60%">
</p>

*Venus in Carrara, Statuary and Sculptor's white.*

There's no machine learning in it. The patterns come from noise functions and geometry, so the same settings always give the same result.

There's also a command-line tool. I've printed every preset on a Snapmaker U1.

## The app

![The StoneMaker app](docs/images/app-screenshot.jpg)

Open a model, or click **Use test dome**, and pick a preset. **Browse looks…** shows a photo of each one printed. Then adjust it with the sliders if you want to; hovering over a setting explains what it does. The preview updates a few seconds after each change. If you then leave it alone, a finer version replaces it once it's ready. It's only approximate, but it shows the pattern, its scale, and roughly how deep and how white each area will be.

In the **Filaments** box, enter what's loaded on each tool: colour, name and TD. You can also pick from the library, which has about 3,000 filaments from FilamentColors.xyz and Polymaker. Around 1,100 of them have a TD. StoneMaker keeps one list for jade and another for marble and granite, because you'll be swapping spools between them, and it switches lists when you pick a look. It chooses a tool for each part of the look and shows a ⚠ if the filament is very different from the one the look was made with. You can change its choices.

When you're happy with it, click **Make 3MF**.

Drag the **ViewCube** in the corner to turn the view, or click one of its faces, edges or corners. The floor has a 10 mm grid.

**Render…** makes a more realistic picture from the angle you're looking at. The preview estimates each colour from the layers under it. The render simulates light going into the filament, scattering around and coming back out, so it takes longer. On my laptop (RTX 5070) the black marble takes a second or two and the white looks take up to half a minute, plus up to a minute of preparation the first time you use a model or look. You need a graphics card with a driver that supports OpenCL. Current NVIDIA, AMD and Intel drivers normally do, but I've only tested NVIDIA. You can choose where the light comes from, and change the contrast and shine without rendering again. It doesn't include infill or the small gaps between lines, and it only hints at layer lines, so expect a real print to look a bit rougher.

<p align="center">
  <img src="docs/images/render-glutinous-jade.jpg" alt="A render, made in StoneMaker, of a Venus statue in Glutinous jade" width="60%">
</p>
<p align="center"><em>The same Venus in Glutinous jade, rendered by StoneMaker's in-app rendering engine.</em></p>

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
| `marble/sculptors-white` | The quietest marble, for figures and faces: white, with faint clouds and a few veins that stay under the white |
| `granite/fine` | Fine white granite with grey quartz and small black flakes |
| `granite/salt-and-pepper` | White granite evenly peppered with black |
| `granite/bianco-sardo` | Light grey granite: white, pale grey quartz and scattered black |
| `granite/impala` | Dark granite: glassy grey and black with a few white flecks |
| `granite/coarse-white` | Big white and grey crystals with clumped black flakes |
| `weathered/stone` | An old garden statue: pale grey, dark in the folds, with rain streaks, fine cracks and pits (draft, not printed yet) |

Granites have a thin wall of clear filament over everything (**Clear wall**, 0.45 mm). It makes the surface smoother and shinier, and the colours a little softer. You can set it to 0. The granite still looks good, but it feels rough, because every grain is a separate island on the surface.

Weathered stone is different from the others because it follows the shape of the model. It finds the folds and creases and makes them darker, so it suits figures with cloth, hair or feathers, and there is not much to see on a plain dome. It only uses black, white and translucent grey, so you don't need a clear filament. A speckled marble PLA in place of the white works too, and gives the stone a fine grain. Turn **Pits** down if you use one. If the folds on a large model come out too narrow, raise **Fold width**.

## Filament roles

Presets name **roles**, and you choose the filament for each one in the app's Filaments panel (or with `-f` on the command line).

| Slot | Jade | Marble, weathered stone | Granite |
|---|---|---|---|
| 1 | **skin**: translucent jade green | **dark**: black | **flake**: black |
| 2 | **clear**: clear, uncoloured | **clear**: clear, uncoloured (marble only) | **clear**: clear, uncoloured |
| 3 | **core**: opaque white | **core**: opaque white | **core**: opaque white |
| 4 | **accent**: translucent dark green | **accent**: translucent grey | **accent**: translucent grey |

How see-through a filament is makes as much difference as its colour. It's measured as **TD** (transmission distance). A low number is opaque and a high number is clear.

### Recommended filaments

I used these to develop and test the presets, and the app loads them by default:

| Role | Filament | Colour | TD |
|---|---|---|---|
| clear (all looks) | Polymaker Panchroma Translucent PLA, **Translucent Natural** | #E8E6D0 | 21 |
| jade skin | Polymaker Panchroma Translucent PLA, **Translucent Jade** (Extra-Translucent) | #AAF2D6 | 20 |
| jade accent | Polymaker Panchroma Translucent PLA, **Translucent Green** (Extra-Translucent) | #008729 | (a TD meter can't read it) |
| stone accent | Polymaker Panchroma Translucent PLA, **Translucent Grey** | #9199A4 | 11.5 |
| core | any opaque white PLA (tested with Inland and SUNLU basic white) | | 7.5 to 10 |
| dark, flakes | any opaque black PLA | | |

The translucent ones are hard to replace, because most PLA isn't clear enough. There is PETG and PCTG that's about as clear, but I haven't tried the presets with either, and PLA and PETG shouldn't be mixed in one print. If you use something else, print a test dome before a big model. **Defaults** in the Filaments panel puts this list back.

#### "Opaque" white isn't fully opaque

Even an opaque filament lets some light through when it's only a layer or two thick. The marbles use this: their grey clouds and soft veins are under one or two 0.2 mm layers of white, and show through as faint shadows.

White PLA varies a lot in how much it lets through. With one brand the clouds may be obvious, and with another you may hardly see them. **Calibrate…** (below) measures yours, and StoneMaker then makes the white thicker or thinner to suit. This makes the most difference to Sculptor's white and Statuary, then Carrara and Calacatta. Any opaque white works for the other looks.

### Calibrate your filaments

Translucent filament comes out darker and less clear when it's printed than its TD suggests, and how much depends on your printer and settings. **Calibrate…** in the Filaments panel saves a small two-tile coupon to print with your own filaments. Photograph both tiles lying flat in soft light, without direct sun or flash, and load the photo. The preview will then use the measured colours. The Polymaker translucents I recommend (jade, clear, green and grey) have already been measured this way.

The stone coupon also measures your white, using steps of white over black. One 0.2 mm layer of a basic white hides only about half of what's under it. The marbles were tuned with SUNLU White. Older stone coupons, marked v3, can still be read but don't have the white steps.

Once your filaments are measured, **Match this look to my filaments** (on by default) changes the layer thicknesses so the look keeps its depth. If your green is clearer than the one I used, for example, it prints thicker. It can go from half to double the original thickness. It doesn't change colours, so a red translucent gives you a red version of the look. Filaments you haven't measured are left alone.

### Paint where the look should change

Sometimes a dark vein lands across a statue's mouth. Or you might want something like the Jadeite Cabbage, with a white stalk and green leaves. Click **Paint** above the preview, pick a brush and drag over the model:

- **Keep clear** (C) removes veins, flakes and spots.
- **White** (W) makes the area as light as the look allows. In Nero Marquina that means white veins. On thin parts of a jade model, such as a nose, the clear layer over the white is made thinner so there's still room for the white.
- **Rich** (R) makes it as dark as the look allows: black grains in granite, dark veins in marble, deep green in jade.
- **Erase** (E) removes painting. Holding Shift with any other brush does the same.

**Strength** sets how far the brush goes. At 100% the area is completely plain, white or rich. Lower strengths go part of the way, so veins get thinner or wider and only some of the granite's grains change. The number keys set it, from 1 for 10% to 0 for 100%. If you paint over the same place twice, the last stroke wins.

**Ctrl + mouse wheel**, or **[** and **]**, changes the brush size. **Right-drag** turns the view (**Alt + drag** on a trackpad). Painted areas are tinted while you work: blue for keep clear, amber for white, magenta for rich.

Painting stays with the model. It comes back when you open that model again, whichever look you choose.

## Recipes: save and share your settings

A **recipe** is a small `.stone.json` file with all the settings and the filament for each role. The presets are recipes too. A recipe never contains your model or your painting.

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

Someone else's recipe has *their* filaments in it. `match` finds the closest ones you have, by colour and TD, and warns you if a swap will change the look, such as an opaque green in place of a translucent one:

```bash
stonemaker match -c "SM1:eNpF..." -l my-filaments.json
```

`my-filaments.json` is a list like `[{"name": "Inland White", "color": "#FFFFFF", "td": 3.7}, ...]`.

## Printing tips

This is what has worked for me on a Snapmaker U1 with Snapmaker Orca.

Before you start:

- Print a sample card first. Each [release](https://github.com/JonNexus7/StoneMaker/releases/latest) has one for jade and one for stone (`StoneMaker-jade-card.3mf` and `StoneMaker-stone-card.3mf`), with a small dome in each look.
- Dry all the filaments. Wet filament strings badly with this many tool changes.
- Turn off automatic filament backup, where the printer switches to another tool when a spool runs out. Every tool has a different colour here. I left it on once and got grey where black should have been.

In StoneMaker:

- Set the layer height here and not in the slicer. It's saved in the 3MF as the object's own setting, so look under **Objects** in Orca; the **Global** tab will still show your profile's height. StoneMaker moves the flat boundaries between colours away from the heights where the slicer cuts each layer, because a boundary right on a cut prints as jagged shards of both colours. This works for a first layer of 0.2 or 0.25 mm.
- I tuned and tested the looks at 0.2 mm. Thinner layers give smoother slopes but need more tool changes, about twice as many at 0.1 mm. The calibration coupons always print at 0.2 mm.

In the slicer:

- Open the 3MF as a project, press **Sync** so the filaments match your printer, and check that each tool has the right profile.
- Keep the Arachne wall generator, which the 3MF turns on for the model. The outer layers are only 0.3 to 0.4 mm thick, less than one normal line from a 0.4 mm nozzle. Classic leaves out walls that thin, so you get patches where the layer underneath shows through.
- The slicer's global infill isn't used, because the 3MF sets it for each part. The part that fills the middle gets 15% Lightning, which saves filament but leaves the lower parts nearly hollow. For a stiffer print, select that part under **Objects** (white for most looks, black for Nero Marquina) and change it to gyroid, for example. Leave the other parts at 100%, or gaps may show.
- Print translucent filaments about 10 °C hotter than your opaque white. The layers fuse better and trap less air, so they come out clearer.
- A 20 s preheat with standby at −60 °C got rid of the pause at each tool change for me. I also use 0.2 mm spiral z-hop on all surfaces and 0.8 mm retraction.
- Put the prime tower beside the model, and give it an opaque white wall if the look has white on most layers. Don't mix PLA and PETG on it.
- StoneMaker puts every model in the centre of the bed, so press **Arrange** (A) if you load several. With a prime tower they all need the same layer height.

Afterwards:

- Don't sand or varnish it. The lines of the clear outer layer act as tiny lenses, and the stone looks milky from the front and glassier from the side. Smoothing the surface takes that away.
- You'll probably get some fine hairs between parts. A quick pass with a hot-air gun removes them.
- Look at the colours against white or grey, in daylight or a lamp of about 6000 K.

The preview is matched to prints made with these settings. More flow or a hotter nozzle will make a print clearer than the preview, and anything that leaves bigger gaps between lines will make it cloudier. Slowing down the outer walls made almost no difference when I tried it on an elephant.

## How it works

1. The model is turned into voxels (0.1 mm by default), and StoneMaker works out how far each one is from the surface.
2. It works out a pattern of clouds, veins or grains. For jade, every point inside the model takes its look from the nearest point on the surface, so the layers follow the shape.
3. Some rules keep it printable. White patches in jade only go where there's room for a clear layer and a white core, for example, and veins that would be too small to print are removed.
4. Each material becomes a mesh, which is cut against the original model so that the parts fit together without gaps or overlaps.

Code layout: `stonemaker/engines/` (jade, marble, granite, weathered), `recipe.py` (recipe files, share codes, filament matching), `voxel.py`, `parts.py`, `threemf.py`, `cli.py`.

## Roadmap

Things I'd like to add, in no particular order:

- Mac and Linux downloads
- Red and pink jade
- Making a sample card from your own looks
- A slicer plugin

## Credits

- Filament colours and TD values in the filament library come from [FilamentColors.xyz](https://filamentcolors.xyz), licensed CC BY 4.0. The library ships as a snapshot taken when the app was built; **Download latest** in the library window fetches the current list.
- Polymaker filament colours and TD values are courtesy of [Polymaker](https://wiki.polymaker.com/polymaker-products/more-about-our-products/hex-codes-and-transmission-distances), included with their permission. For Polymaker filaments they take priority over community measurements. See [docs/data-permissions.md](docs/data-permissions.md).
- The elephant is by Kirill 1984 ([Printables](https://www.printables.com/model/1162610)), public domain (CC0).
- The Venus statue in the photos and the render is [Venus](https://www.printables.com/model/589085-venus) by Peter Farell (Printables), a remix of Venus by Connections XR (Sketchfab), licensed CC BY 4.0. Only photos of the prints are included here, not the model.

## Licence

GPL-3.0, see [LICENSE](LICENSE). If you share a modified version, you have to share its source as well.

I go through a lot of filament testing the looks, so if you like StoneMaker, a coffee on [Ko-fi](https://ko-fi.com/jons618960) helps.
