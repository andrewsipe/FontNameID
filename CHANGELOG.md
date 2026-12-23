# Changelog

## [0.17.0] - 2026-12-23

FontCore 0.28.0 vendored (see `FontCore/VENDOR.md`).

### Added
- **ID6 (PostScript name):** a variable font also gets a matching prefix for its instance names (ID 25), such as `ProbeVariableItalic`. Without one, the upright and italic files of a family shared a prefix, so their instances could get the same names, in a PDF for example. An older prefix is replaced.

### Changed
- **ID1 (family name):** a font named Slant, Oblique or similar is now linked to its upright, as an Italic is. `Probe-LightSlant` gets the family name "Probe Light", so the Italic button in an app finds it. The full name and the typographic style keep the word. When an upright has several slanted fonts, one is linked: the one named Italic, then the one with a plain word, then the one that leans forward the least. The others keep their full name in ID1. Run whole families together, because the upright must be in the run.
- `fontnameid audit --expect-fp` accepts the linked family name.

## [0.16.0] - 2026-12-23

FontCore 0.27.0 vendored (see `FontCore/VENDOR.md`).

### Changed
- **ID2 (style):** Italic comes from comparing each font with the upright of its family, the same decision FontFixer makes. Before, the slope word in the name decided, so the two tools could keep changing the same font back and forth. With no upright in the run, a font is Italic when it's named Italic and its letters lean 3 degrees or more.
- **ID2 (style):** Bold comes only from the word Bold in the style. The flags and the italic angle stored in the font no longer decide anything.
- **ID2 (style):** the filename's style is always read, so `-fp` isn't needed for ID 2.
- **ID1 (family):** the word Italic stays when ID2 doesn't say Italic. Otherwise the font would have the same names as its upright.
- A batch compares the fonts once, before it writes anything.

### Added
- ID2 lists the fonts that end up with the same family name and style name.

### Fixed
- On Python 3.10 and 3.11, a mistyped short option is refused, as on newer versions. Before, `-d` was read as `-dmr`, which deletes Mac name records.
- On Python 3.10, the Windows English name is read before the Mac one, as on newer versions.

## [0.15.2] - 2026-12-22

FontCore 0.24.0 vendored (see `FontCore/VENDOR.md`).

### Fixed
- **ID2 (style):** a font named Oblique, Slanted, Cursive or another slope word is Italic even when its letters stand upright. Before, only the word Italic did that, and the others needed an italic angle of 2 degrees or more.
- A variable font named Italic stays Italic when its letters stand upright and its upright partner isn't in the run.

## [0.15.1] - 2026-12-22

FontCore 0.23.2 vendored (see `FontCore/VENDOR.md`).

### Fixed
- WOFF2 fonts open on a normal install: the fonttools dependency now includes its WOFF support (brotli). Before, a WOFF2 font failed with a message asking you to install brotli.
- A variable font with a placeholder filename, such as `File 8.ttf`, gets its family from inside the font. Before, its PostScript name became `File-VariableUpright`. A real family in the filename still wins.

## [0.15.0] - 2026-12-16

FontCore 0.23.0 vendored (see `FontCore/VENDOR.md`).

### Removed
- TTX files are no longer read or written. Every command now works on TTF, OTF, WOFF and WOFF2 only. A `.ttx` file is skipped and left as it is. Compile it to a font with `ttx` first. The TTX code was a second copy of every replacer, barely tested, and had already drifted: ID 3 didn't update the names inside CFF fonts' TTX. The `fontnameid[lxml]` extra is gone with it.

## [0.14.0] - 2026-12-16

FontCore 0.22.8 vendored (see `FontCore/VENDOR.md`).

### Removed
- `batch` no longer accepts the undocumented per-ID forms: repeated `--ids` groups (`--ids 8 -man Acme --ids 9 -d Jane`) and `--id8:manufacturer=Acme`. The repeated-group form didn't work. Use the normal flags instead (`batch --ids 8,9 -man Acme -d Jane`). The single commands still accept `--idN:` options.

### Fixed
- `batch Clean`, and any batch that only asks to remove records (`batch -dmr fonts/`), no longer runs every replacer afterward. Without `--ids`, batch runs all replacers only when no removal was asked for.
- `batch LegalClean` removes the license records (IDs 13 and 14). It used to run the ID 14 replacer and remove nothing.
- Answering no or q at batch's first prompt (before removing records) now stops the run. A batch that only removes records now exits with the removal step's code instead of always reporting success.
- A batch where an ID has no value (`--ids 8,9 -man Acme`, with no `-d`) now ends with its summary, listing each skipped ID, instead of a Python error.
- `audit --collect` into the folder being audited no longer deletes the flagged fonts.
- `replace` leaves a Mac name record unchanged, with a warning, when the new text has characters Mac records can't hold. It used to write bytes that read back as garbled text.
- `catalog` reports a font whose Mac name records couldn't be removed and goes on to the next font. It used to say nothing.
- Names built from filenames (`-fp`) get one space, not two, when punctuation comes right before an underscore (`Probe!_Bold`). From FontCore 0.22.7.
- A variable italic whose upright isn't in the run keeps its Italic word when its filename and names say Italic and it leans like the italics its family pairs with uprights in the same folder. A gentle italic of four or five degrees used to measure too flat to stay Italic on its own and was named Upright. Same FontCore decision as FontFixer.

## [0.13.0] - 2026-11-27

FontCore 0.16.0 vendored (see `FontCore/VENDOR.md`).

### Changed
- Upright or Italic for a variable font's names now comes from one decision made for the whole run, before any name is written (FontCore's `core_slope_resolver`; FontFixer and FileRenamer use the same one). The fonts of a run are grouped by name (slope words taken out) and compared: STAT first, then which one's outlines lean more, then the filename, names and flags. nameID 2 and the Upright or Italic in nameIDs 3, 4, 6, 16 and 17 follow that decision, so an Upright file that carries stale Italic flags and names (an Upright file renamed from its Italic partner, say) now gets Regular and Upright instead of "NO CHANGE" on the wrong values.
- A font alone in its family stays Upright unless its outlines are shown to be upright (then stale italic flags no longer name it Italic) or STAT or the other evidence agrees it is Italic. A font the resolver cannot be sure of (unmeasurable outlines, conflicting evidence, three or more files with one name, a free slope axis) is named from its own tables as before. A line at the start of each run says how many pairs were matched and how many fonts were read from their own tables.

## [0.12.2] - 2026-11-26

FontCore 0.11.6 vendored (see `FontCore/VENDOR.md`).

### Fixed
- FontCore 0.11.6: a copy marker on a variable filename (` copy`, ` (2)`, `~001`) is a duplicate marker, not a design variant, so it no longer ends up in ID16 and ID1.

## [0.12.1] - 2026-11-26

FontCore 0.11.4 vendored (see `FontCore/VENDOR.md`).

### Fixed
- 0.12.0 shipped with the previous FontCore copy; this release carries the FontCore 0.11.4 helpers (house stem, ID2 slope, fvar detection) that 0.12.0 describes.

## [0.12.0] - 2026-11-26

FontCore 0.11.4 vendored (see `FontCore/VENDOR.md`).

### Fixed
- A variable font is recognised by its fvar table alone (STAT is no longer required), so fonts without STAT are no longer named as statics. ID2 and the style flags follow the tables' slope decision for a variable font, not the filename: an italic variable font named `Probe-Variable` stays Italic instead of being cleared to Regular. ID6 and ID3 carry the house-form filename stem, so they agree with the name fontrenamer writes whichever tool runs first. No static 'Regular was not added' note on variable fonts.

## [0.11.2] - 2026-11-26

FontCore 0.11.2 vendored: a locked weight word is written only when the filename states it. The name table and `usWeightClass` are no longer read for a weight, and there is no `Weight` placeholder (`Probe-Variable` becomes `Probe-CustomVariableUpright`). A locked `Regular` the filename states is still written.

## [0.11.1] - 2026-11-26

FontCore 0.11.1 vendored: a locked `Regular` is written as a weight word (`ProbeRegular-WidthVariable` is not `Probe-WidthVariable`); `Normal` and `Roman` are not read as weights, and ID2 saying Regular is not evidence of one.

## [0.11.0] - 2026-11-26

FontCore 0.11.0 vendored (see `FontCore/VENDOR.md`).

### Changed
- Variable-font names follow the third form (FontCore `DECISIONS.md`, Area 5): ID16 carries the fixed family spec including a locked weight ("Probe Light Variable"); ID1 adds the free extras; ID17 is the free extras plus the slope (`Upright`, the designer's word, or `Upright Italic`). A font with no weight axis takes its weight word from its names (never Regular, never `usWeightClass`) or the placeholder `Weight`. A font whose every axis is locked is named as a static font.

## [0.10.2] - 2026-11-26

FontCore 0.10.2 vendored: a locked `Regular` weight word is kept (`Probe-VariableRegular` is no longer mistaken for a free weight), and is dropped only when the font has a free weight axis.

## [0.10.1] - 2026-11-26

FontCore 0.10.1 vendored: a design-variant word after Variable (Alt, Cut, Swash) moves into the family part (`Probe-VariableAlt` becomes `ProbeAlt-Variable`); Rotalic, Tiltalic and Corsiva are read as slope words.

## [0.10.0] - 2026-11-26

FontCore 0.10.0 vendored (see `FontCore/VENDOR.md`).

### Changed
- Variable-font names follow the refined rule (FontCore `DECISIONS.md`, Area 5): bare `Variable` is weight plus a free slope; ID17 writes the slope out (`Upright`, the designer's word, or `Upright Italic`); ID1/ID16 carry `Width`, `OpticalSize`, `Custom` and `Collection`; the slope word comes from the named instances first, in the designer's spelling.

## [0.9.1] - 2026-11-25

FontCore 0.9.1 vendored: a variable font with no weight axis and a Regular weight class no longer gets a `Regular` word in its name.

## [0.9.0] - 2026-11-25

FontCore 0.9.0 vendored (see `FontCore/VENDOR.md`).

### Changed
- Variable-font names follow the new convention (FontCore `DECISIONS.md`, Area 5). The font's tables decide whether it is variable, which axes are free and whether the slope is free, italic or upright; the filename supplies the family and the locked optical size, width and weight.
- ID16 is the locked design plus Variable ("Probe Display Condensed Variable"). ID1 adds the free axes ("Probe Variable Width", "Probe Variable 3 Axis") and a locked weight. ID17 is those words plus the slope, with `Upright` for a fixed upright, and `Regular` is no longer used. ID4 is ID16 plus ID17 ("Probe Variable Upright").
- A variable font whose filename has no Variable marker is still treated as variable, and a static font named Variable is not.

## [0.8.0] - 2026-11-25

FontCore 0.8.1 vendored (see `FontCore/VENDOR.md`).

### Changed
- Every run ends with one sentence: "Updated 2, unchanged 4, 1 problem." (a preview says "Would update"). The closing chip turns to a warning when any font had a problem.
- Fonts skipped for a missing filename style are counted as skipped, not unchanged.
- The error list now says why a font failed (for example "Not a TrueType or OpenType font") instead of "Processing failed".

## [0.7.1] - 2026-11-25

FontCore 0.7.0 vendored (see `FontCore/VENDOR.md`).

### Changed
- File collection follows one set of rules: macOS junk (`._*`, `__MACOSX`) and hidden files and folders are skipped, each real file is listed once (a symlink and its target are one file), and a path that does not exist gets a warning. Binary formats are the default; this tool asks for TTX where it handles it. IDs 0 to 17, `delete` and `catalog` still include TTX files.

## [0.7.0] - 2026-11-22

FontCore 0.6.0 vendored (see `FontCore/VENDOR.md`).

### Added
- `fontnameid replace` takes `-o DIR` as a short for `--output-dir DIR` (write changed fonts to DIR instead of the originals).
- A "Heads up" notice: `fontnameid -h` ends with the boxed panel the other font tools show (fonts are changed in place, there is no backup, preview with `-n`), and every command that writes ends its own `-h` with one line saying the same. `audit` only reads, so it has none.

## [0.6.0] - 2026-11-22

FontCore 0.5.0 vendored (see `FontCore/VENDOR.md`).

**Behavior change:** IDs 0 and 7 skip a font that has no manufacturer or designer name instead of writing the word `designer` (see Changed).

### Changed
- IDs 0 (copyright) and 7 (trademark) no longer write the word `designer` as the rights holder when a font has no manufacturer (nameID 8) and no designer (nameID 9) name. That font is now skipped with a warning (`No rights holder: ... Set one with -d TEXT. Left unchanged.`) and counted as unchanged; the other fonts in the run are still processed. `-d TEXT` writes any name, including the word `designer` if you type it. Fonts that have a manufacturer or designer name are unaffected.

## [0.5.0] - 2026-11-22

FontCore 0.4.1 vendored (see `FontCore/VENDOR.md`).

**Behavior change:** IDs 8 to 14 no longer write a placeholder when you give no value (see Changed). Names you do set are written as before.

### Changed
- Install and update instructions use `uv tool install` / `uv tool upgrade` (pipx is no longer mentioned). The README's old pipx section, its wrong package name (`font-nameid`) and the out-of-date "FontCore dependency" section are replaced: FontCore is vendored, so nothing else is installed.
- `fontnameid 8` to `14` no longer write a placeholder when you give no value. Before, `fontnameid 8 -y fonts/` set every manufacturer name to the word `manufacturer` (IDs 9 to 14 wrote `designer`, `description`, `https://vendorurl.com`, ...). Now the command stops with a message naming the flag to use (`-man`, `-d`, `-desc`, `-vu`, `-du`, `-l`, `-lu`) or `-str`, and changes nothing. In `fontnameid batch`, the IDs that have a value still run.
- Help text and messages rewritten for the person at the keyboard (see `COPY_AUDIT.md`): standard flag wording (`include subfolders`, `preview only; change nothing`, `skip the confirmation`), plain descriptions ("Set the manufacturer name (nameID 8)"), plan lines that say "Set ... to ...", counts that read "1 file" / "3 files", and Mac and Windows English name records named the same way everywhere.

### Fixed
- Help that was wrong: the `replace` examples used `-f` and `-r` (the flags are `-F` and `-R`); the `delete` examples named the old script; ID 4's help said Regular is omitted (it is kept); ID 2's help said the style comes from "font metrics" (it comes from the filename style, then the flags, then the angle); the `-fp` help said nothing about what it does.

## [0.4.0] - 2026-11-21

FontCore 0.4.0 vendored (see `FontCore/VENDOR.md`).

### Added
- `--weight-word WORD|none` and `--weight-position last|first` for IDs 1, 2, 4, 16, 17 and `fontnameid batch`: name the weight for a filename style that has none (`none` adds nothing and silences the note). The same choice applies to every ID, so they cannot disagree.

### Changed
- The missing-weight note now points at `--weight-word`.
- FontCore refreshed (unused STAT word lists removed; no change to names).

## [0.3.1] - 2026-11-21

### Fixed
- Vendored FontCore is stamped as 0.3.1 (the 0.3.0 copy was labeled 0.2.4 in `FontCore/VENDOR.md`). No change to what the tool does.

## [0.3.0] - 2026-11-21

**Names change.** Running 0.3.0 on fonts already named by 0.2.x will rewrite some names (in a 1,539-font sample about 19%
of ID4s, 7% of ID1s, 6% of ID2s). A second run changes nothing. Run on copies first. Rules: FontCore `DECISIONS.md`.

### Changed
- **ID2 (style):** from the name first. The word `Italic` makes Italic; the italic angle only adds Italic when the style is
  empty or names a slope (Oblique, Slanted, Backslant, Cursive). A slanted font with a plain upright name (a script) stays
  Regular, with a note. `fsSelection` and `macStyle` flags follow ID2 and are synced even when the name didn't change.
- **ID1:** drops only the exact words Regular, Italic and Bold; every other style word stays. Variable fonts keep `Variable`.
- **ID4:** keeps `Regular` (`Probe Regular`, `Probe Regular Italic`).
- **ID17:** always has a weight word. Regular is added only to an empty, width-only or Italic-only style; with an unknown
  style word the tool leaves the style as is and says so (the word may be the weight).
- Compounds: `Semi Bold` -> `Semibold`, `Semi Condensed` -> `SemiCondensed`, `Semi Mono` -> `SemiMono`.
- Names with spaces split into words correctly (`-fp`), and `-fp` now works in `fontnameid batch`.
- Fonts whose filename has no hyphen are skipped under `-fp` instead of being named from a guess.
- FontCore 0.3.0 vendored.

### Removed
- The regular-equivalent word convention (Normal, Book, Roman as "Regular").

### Added
- `bench/`: a naming test bench (harvest, run on copies, gates for consistency, stability comparison). Font data is not committed.

## [0.2.3] - 2026-11-20

### Changed
- Wording before and during a run (FontCore 0.2.4): the header names the record (`Manufacturer (nameID 8)`); the plan reads
  `Before starting:` / `This will:`; Mac records are always "Mac name records", without platform numbers in status lines;
  the Windows-English delete summary says what is kept.
- Counts read "1 file" / "3 files" instead of "file(s)"; the confirmation asks "Proceed?" once; the summary says
  `Finished`; the Mac-records warning is a single line.

## [0.2.2] - 2026-11-20

### Fixed
- The option list shown before a run now names the real flags (`-n`, `-r`, `-y`; it printed `-dry`, `-R` and `-yes, --confirm`)
  and now lists `-y`, which it never did.
- The compound-modifier warning points at `fontnameid replace` instead of the old `Find-N-Replace` script.
- FontCore refreshed to v0.2.2.

## [0.2.1] - 2026-11-20

### Fixed
- The replacer commands no longer accept abbreviated options. A bare `-d` on an ID other than 9 was being read
  as a prefix of `-dmr`, so `fontnameid 8 -d fonts/` could delete Mac name records and write the placeholder
  default instead of failing. Use the full flag names; wrong flags now exit with "unrecognized arguments".

## [0.2.0] - 2026-11-20

First installable release.

### Changed
- Packaged as `fontnameid`, one command: `fontnameid <id|batch|audit|catalog|delete|replace> ...`.
  The scripts moved into the `fontnameid/` package and keep their names and options.
- FontCore is vendored in `FontCore/` (16 modules, FontCore v0.2.1) instead of a gitignored symlink.
- Python 3.10+ (the code already used 3.10 syntax).
- NameID 8-14 share one implementation (`nameid_string_core.py`); helpers that were copied into every
  replacer live in `nameid_common.py`. Flags, output and file results are unchanged.

### Fixed
- Saves keep `head.modified` (fonts are opened with `recalcTimestamp=False`).
