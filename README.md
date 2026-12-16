# FontNameID

**Version 0.14.0** · [Docs](https://andrewsipe.github.io/FontNameID/)

Every font carries a set of names inside it: the family and style your apps show in their font menus, the full name, the PostScript name, plus copyright, designer and license text. When fonts come from many places, those names are often missing, inconsistent or just wrong.

`fontnameid` fixes them in bulk. Point it at a folder and it can rebuild the names from your filenames, fill in copyright and credits, find and replace text, or clear out junk records, across hundreds of fonts at once.

## What you can do with it

- **Give a folder of fonts consistent names.** Build each font's family and style names from its filename, so your font menus group them properly.
- **Fix a mistake everywhere at once.** Find and replace text in the names, for example to put back accents a filename can't hold.
- **Fill in the credits.** Set the manufacturer, designer, description, license or copyright on every font.
- **Clean up.** Remove leftover Mac and FontSquirrel name records.
- **Check before you change.** `audit` lists fonts whose names don't match their filenames, without touching anything.

## Install

You need [uv](https://docs.astral.sh/uv/), a small tool that installs Python command-line apps:

```bash
uv tool install "git+https://github.com/andrewsipe/FontNameID.git"
```

To update later, run `uv tool upgrade fontnameid`.

## Try it safely

fontnameid changes your fonts in place, and it doesn't keep a backup. Work on a copy of your fonts, and preview first: `-n` shows what would change without changing anything.

```bash
fontnameid batch NamesClean -fp -n -r ~/Fonts/copy     # preview names built from the filenames
fontnameid batch NamesClean -fp -r ~/Fonts/copy        # do it (asks before writing)
```

`-r` includes subfolders. fontnameid asks before it writes unless you add `-y`.

## Common jobs

**Name fonts from their filenames.** `Probe-SemiboldItalic.otf` becomes family “Probe Semibold”, style “Italic”, and so on. Tidy your filenames first; [Filename_Tools](https://github.com/andrewsipe/Filename_Tools) helps.

```bash
fontnameid batch NamesClean -fp -r fonts/
```

**Put back accents or fix a split word.** Filenames are plain text, so “Café” arrives as “Cafe”. Run this after each pass above:

```bash
fontnameid replace -r --ids 1,4,16 fonts/ -F "Probe Cafe" -R "Probe Café" -F "Mega Type" -R "MegaType"
```

**Set the manufacturer, designer or license.**

```bash
fontnameid 8 -man "Acme Type" -r fonts/      # manufacturer
fontnameid 9 -d "Jane Doe" -r fonts/         # designer
```

**Add a copyright and trademark notice** built from each font's own details:

```bash
fontnameid batch --ids 0,7 -r fonts/
```

**See what needs fixing, without changing anything:**

```bash
fontnameid audit -r --expect-fp fonts/
```

The [docs site](https://andrewsipe.github.io/FontNameID/) explains each command and what the names look like.

## Part of a set of font tools

FontNameID is one of a few small tools for collecting and cleaning up fonts. Each does one job, and they're meant to run in this order:

| Tool | What it does |
|---|---|
| [FontCatalyst](https://github.com/andrewsipe/FontCatalyst) | Turns web fonts (WOFF, WOFF2) back into fonts you can install |
| [Filename_Tools](https://github.com/andrewsipe/Filename_Tools) | Tidies filenames into one pattern |
| [FileRenamer](https://github.com/andrewsipe/FileRenamer) | Renames font files from the names inside them, and sets aside duplicates |
| **FontNameID** | Fixes the names inside the fonts |
| [FontFixer](https://github.com/andrewsipe/FontFixer) | Fixes italic, bold and other technical settings |
| [Ebrium](https://github.com/andrewsipe/Ebrium) | Evens out line spacing across a family |

The [run order](https://andrewsipe.github.io/FontCore/run-order.html) page explains why. For variable fonts, [VarFontStudio](https://github.com/andrewsipe/VarFontStudio) is a Mac app for the step after these: planning instances and their names.

## Reference

### Commands

| Command | What it does |
|---|---|
| `fontnameid 0` … `14`, `16`, `17` | Set one name record, by its OpenType nameID |
| `fontnameid batch` | Set several in one pass (`--ids 1,4,16,17`, or a preset such as `NamesClean`) |
| `fontnameid replace` | Find and replace text in the names |
| `fontnameid audit` | Compare the names with what the filenames imply; changes nothing |
| `fontnameid delete` | Remove name records |
| `fontnameid catalog` | Fill in credits from a typographer.com catalog file |

Run `fontnameid <command> -h` for its options. Each ID takes its own option (ID 8 takes `-man`, ID 9 takes `-d`, ID 13 takes `-l`), and another ID's option is refused, so a designer can't end up in the manufacturer field by mistake.

Options most commands share: `-r` include subfolders, `-n` preview only, `-y` skip the confirmation, `-fp` build names from the filename.

### Copyright and trademark

With no text given, the copyright notice reads `Copyright © {year} by {holder}. All rights reserved.` and the trademark `{family} is a trademark of {holder}.`

- **Holder:** the manufacturer and designer (both when they differ, one when they match). `-d` sets it yourself.
- **Year:** `--year`, or `--current-year`, else the font's creation date, its existing copyright year, or this year.
- `-str` sets the exact text instead.

### Filling credits from a catalog

`fontnameid catalog` reads family metadata saved as JSON from typographer.com and writes the manufacturer, designer and description (nameIDs 8, 9 and 10; add `--ids 8,9,10,0,7` for copyright and trademark too). Run it before renaming files. It fills only empty records unless you add `--force`.

```bash
fontnameid catalog fonts/ --library-dir ~/metadata/typographer -n        # match each font to its catalog by filename
fontnameid catalog fonts/ProbeSlab-*.otf --catalog acme-probe-slab -y        # one family, one catalog
```

| Option | What it does |
|---|---|
| `--catalog` | Use one catalog for every file. Without it, each font is matched by filename |
| `--catalog-prefix` | Only match catalogs whose name starts with this (such as `acme`) |
| `--library-dir` | The folder that holds the catalog files |
| `--match-font-names` | Also match by family name when the filename doesn't match |
| `--strict` | Stop if any font has no match |
| `--force` | Overwrite names that are already filled in |

### Coming from the old scripts

Each old script is now a command: `NameID8Replacer.py` is `fontnameid 8`, `NameID_BatchRunner.py` is `fontnameid batch`, and `NameID_Audit.py`, `NameID_Deleter.py`, `NameID_CatalogApply.py` and `NameID_Find-N-Replace.py` are `audit`, `delete`, `catalog` and `replace`.

## Notes

- Fonts keep their original modified date when saved.
- Works with TTF, OTF, WOFF and WOFF2. For a TTX file, compile it to a font first (`ttx Probe-Regular.ttx`), run `fontnameid` on the font, then dump it again if you need the XML.
- To remove it: `uv tool uninstall fontnameid`.

## Development

```bash
uv venv && uv pip install -e ".[test]" && pytest
```

The shared code in `FontCore/` is copied in from [FontCore](https://github.com/andrewsipe/FontCore); change it there, not here. Product notes are in `PRODUCT_REFINEMENT_NOTES.md`.
