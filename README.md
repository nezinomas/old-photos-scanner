# Old photos scanner

Scans family photos on a flatbed scanner (made for a Canon CanoScan 8800F on
Windows), a few at a time. It cuts each photo out, straightens it, pairs each
front with its back, numbers them (`0001_front.jpg`, `0001_back.jpg`, ...) and
keeps the untouched full scans as originals.

## What you need

- Windows with the scanner working (if Windows' own "Windows Fax and Scan" or
  the Canon software can scan, this tool can too).
- Python 3.10 or newer from <https://www.python.org/downloads/>. During setup,
  tick "Add python.exe to PATH".
- Nothing else: the scanner's own white lid works, white photo borders
  included.

## Start

Double-click **`scan.bat`**.

The first start takes a minute or two: it creates a private Python environment
in `.venv` and installs the packages. Later starts are quick.

From a terminal you can also run `scan.bat` with options, for example
`scan.bat scan --fronts-only` or `scan.bat --help`.

## How a batch works

1. Lay 3 to 4 photos **face down** on the glass, about 1 cm apart and 1 cm
   from the edges, and close the lid.
2. Choose the batch type. Press `t` to switch between:
   - **with backs**: photos with writing on the back. Backs get scanned too.
   - **fronts only**: nothing is written on the backs. No back scan.
3. Press **Enter**. The fronts are scanned at 600 dpi. A preview opens with a
   red outline and a number on every photo it found. If something is wrong,
   press `r` to scan again.
4. For "with backs" batches: turn every photo over **where it lies**, flipping
   it left to right like a page, so the back faces the glass. Press Enter. The
   backs are scanned at 400 dpi so the handwriting stays readable. The preview
   shows the same numbers on the backs. If they don't match up, fix the photos
   and press `r`.
5. Press Enter to save. Start the next batch.

Press `q` to stop. Numbering continues next time.

## Touch-up

Every saved photo also gets a touched-up copy in `enhanced\`, with the same
file name. The untouched photo in `photos\` and the original full scans
are never changed.

Fronts get, in this order:

1. **Glints from textured paper**: many old prints have a dimpled or silky
   surface that throws tiny white sparkles back at the scanner. These are
   removed; the light in people's eyes is kept.
2. **Dust and spot removal**: small specks from the glass and small white
   flecks are filled in. Tears and big scratches are left alone.
3. **Noise reduction**: smoothing of film grain. **Off by default**, because
   it makes soft or blurry photos look waxy. Turn it on with `--with denoise`.
4. **Colour and levels**: colour prints keep their colours as printed (the
   warm, soft look of old colour paper); only brightness is stretched. Black-and-white
   prints with light yellowing become neutral grey, which also takes out
   coloured stains; brown, sepia or red toned prints keep their tone, made even. Washed-out or very
   dark prints get their mid-tones brought back to a normal brightness.
5. **Contrast**: a little more contrast in the mid-tones; highlights don't burn out.
6. **Sharpening**: light.
7. **Upright**: if faces are found turned sideways or upside down, the photo is
   turned so they're upright. The face detection model (about 230 KB) is
   downloaded once into `models\` the first time.

Backs get dust removal, the paper evened out to near white (stains and
yellowing taken out, the ink keeps its colour) and the writing darkened so
faded pencil and ink read better, and light sharpening. If the lines of
writing run up and down, the back is turned a quarter turn anticlockwise. It
can't tell which way the writing goes without reading it, so a few may end up
upside down.

Options (for `scan`, `process` and `enhance`):

- `--strength 0.5` gentler, `--strength 1.5` stronger.
- `--skip denoise,rotate` leaves out steps. The steps are `glare`, `dust`, `denoise`,
  `color`, `contrast`, `sharpen`, `rotate` and `cast`.
- `--with denoise` turns on noise reduction.
- `--with cast` takes half of an overall colour cast out of colour prints
  (e.g. a print gone red because its blue-green dye faded). Off by default,
  because old colour prints usually look right as printed. For one photo:
  `.\scan.bat enhance 34 --force --with cast`.
- `--no-enhance`: no touched-up copies at all.

To redo the copies with other settings, for example all of them a bit
gentler: `scan.bat enhance --force --strength 0.7`. For only some photos:
`scan.bat enhance 12 13 --force --skip rotate`. Without `--force` it only
makes copies that are missing.

## Where the files go

By default `Pictures\OldPhotosArchive` in your user folder. Change it with
`scan.bat --archive D:\Photos\Archive`, or set the `PHOTOSCAN_ARCHIVE`
environment variable.

```
OldPhotosArchive\
  photos\0001_front.jpg       straightened photo, JPEG quality 95
  photos\0001_back.jpg
  enhanced\0001_front.jpg     touched-up copy (see Touch-up)
  enhanced\0001_back.jpg
  manifest.csv                one row per photo (opens in Excel)
  raw\batch_0001\front.png    the original full scans, never changed
  raw\batch_0001\back.png
  raw\batch_0001\*_preview.jpg
  raw\batch_0001\batch.json   all details of the batch
  state.json                  next number to use
  _current\                   previews of the batch in progress (can be ignored)
```

`manifest.csv` has empty `year` and `notes` columns you can fill in. The
`status` column says `ok`, `front only`, `back missing` or `back without front`.

The whole archive folder is ready to copy or sync to the web server later.

## Faces only

For other projects that need just the faces, double-click **`faces.bat`**.
Lay photos face down as usual and press Enter. Each photo is cut out, touched
up and turned upright, and every face in it is saved as a file of its own.
A preview sheet of the faces opens; press Enter to save them, `r` to scan
again or `d` to throw them away. Nothing goes into the family archive and
the full scans are not kept.

The faces go to `Pictures\Faces` (change with `--out D:\Faces` or the
`PHOTOSCAN_FACES` environment variable), numbered `0001.jpg`, `0002.jpg`, ...
on from the highest number already there. `faces.csv` says which photo each
face came from and where in it.

To take faces from photos already scanned, give the files or folders:
`faces.bat C:\Users\me\Pictures\OldPhotosArchive\photos`. Add `--cut` if the
files are whole scanner-bed scans with several photos on each.

Options:

- `--margin 0.6`: room around the face, as a share of the face size. `0.2`
  is just the face, `1.5` takes in the shoulders.
- `--min-face-px 80`: smaller faces are skipped (in a 600 dpi scan, 80 px is
  a face about 3.4 mm wide).
- `--no-enhance`: cut the faces from the untouched photo. The touch-up
  options (`--strength`, `--skip`, `--with`) work as above.
- `--format .png`, `--dpi 600`, `--no-preview` as for `scan`.

## Other commands

| Command | What it does |
|---|---|
| `scan.bat devices` | List the scanners Windows can see |
| `scan.bat enhance` | Make touched-up copies of scanned photos (see Touch-up) |
| `scan.bat redo 4` | Cut batch 4 out again from its original scans with the current settings, keeping the same photo numbers (and the year/notes you typed). Add `--sensitivity 2` if a border was cut off. If it now finds more photos (two that were taken as one), the extra ones get new numbers. If it finds fewer (one photo had been cut in pieces), it stops; run it again with `--fewer` to drop the leftover numbers. |
| `scan.bat info` | Show all scanner settings (for troubleshooting) |
| `scan.bat process front.tif back.tif` | Split and pair scans made with another program (Canon software, etc.). Add `--front-dpi 600 --back-dpi 400` if the files don't record their dpi. Leave out the back file for fronts only. Add `--dry-run DIR` to only make previews. |

Useful options for `scan`:

- `--front-dpi 600 --back-dpi 400`: scan resolution.
- `--fronts-only`: start in "fronts only" mode.
- `--sensitivity 2`: if photos or white borders are missed (default 1.5).
  Use `1` if dust is picked up.
- `--format .png` or `.tif`: lossless cut-out photos instead of JPEG.
- `--flip mirror`: if you turn the whole group over at once instead of each
  photo where it lies.
- `--no-preview`: don't open preview pictures.

## If the scanner doesn't work from this tool

The tool uses WIA, the standard Windows scanner interface. If `scan.bat devices`
finds nothing, scan with the Canon software instead (full glass, colour,
600 dpi fronts and 400 dpi backs, saved as TIFF or PNG) and run
`scan.bat process front.tif back.tif` on each pair of scans.

## All options

`scan.bat` with nothing after it is the same as `scan.bat scan`. `faces.bat`
is the same as `scan.bat faces`. Any command shows its options with
`--help`, for example `scan.bat redo --help`.

### For every command of scan.bat

Put it before the command, for example `scan.bat --archive D:\Archive enhance`.

| Option | Default | What it does |
|---|---|---|
| `--archive FOLDER` | `Pictures\OldPhotosArchive`, or `PHOTOSCAN_ARCHIVE` | The archive folder to scan into and work on (`faces` doesn't use it) |

### Finding photos on a scan

For `scan`, `process`, `redo` and `faces`.

| Option | Default | What it does |
|---|---|---|
| `--sensitivity N` | 1.5 | Raise (e.g. 2) if photos or white borders are missed or cut off; lower (e.g. 1) if dust is taken for a photo |
| `--min-size-cm N` | 2 | Ignore anything smaller than this |
| `--format .jpg\|.png\|.tif` | `.jpg` | File type for the saved photos (or faces). JPEG is quality 95; PNG and TIFF lose nothing |

For `scan`, `process` and `redo` only:

| Option | Default | What it does |
|---|---|---|
| `--flip inplace\|mirror` | `inplace` | How photos are turned over for the back scan: each one where it lies (`inplace`) or the whole group at once (`mirror`) |

### Touch-up

For `scan`, `process`, `redo`, `enhance` and `faces`. See Touch-up above for the steps.

| Option | Default | What it does |
|---|---|---|
| `--no-enhance` | off | Make no touched-up copies. For `faces`: cut the faces from the untouched photo |
| `--strength N` | 1 | 0.5 gentler, 1.5 stronger |
| `--skip STEPS` | none | Leave out steps, comma-separated: `glare`, `dust`, `denoise`, `color`, `contrast`, `sharpen`, `rotate`, `cast` |
| `--with STEPS` | none | Turn on steps that are off by default: `denoise`, `cast` |

### scan.bat scan (interactive scanning)

| Option | Default | What it does |
|---|---|---|
| `--front-dpi N` | 600 | Resolution for fronts |
| `--back-dpi N` | 400 | Resolution for backs |
| `--fronts-only` | off | Start in "fronts only" mode (switch any time with `t`) |
| `--device ID` | first scanner | Which scanner to use (ids from `scan.bat devices`) |
| `--no-preview` | off | Don't open the preview pictures |

Plus finding photos and touch-up options.

### scan.bat process FRONT [BACK] (scans made with another program)

| Option | Default | What it does |
|---|---|---|
| `FRONT` | (required) | The front scan file |
| `BACK` | none | The back scan file; leave out for fronts only |
| `--front-dpi N` | from the file | Resolution of the front file, if the file doesn't record it |
| `--back-dpi N` | from the file | Resolution of the back file, if the file doesn't record it |
| `--bed-width-cm N` | the scan's width | Only for `--flip mirror` when the scan is not the full width of the glass |
| `--dry-run FOLDER` | off | Only write previews to FOLDER; nothing is saved to the archive |

Plus finding photos and touch-up options.

### scan.bat enhance [NUMBERS] (touched-up copies)

| Option | Default | What it does |
|---|---|---|
| `NUMBERS` | all without a copy | Photo numbers, e.g. `12 13` |
| `--force` | off | Redo copies that already exist |

Plus touch-up options.

### scan.bat redo BATCHES (cut batches out again)

| Option | Default | What it does |
|---|---|---|
| `BATCHES` | (required) | Batch numbers, e.g. `4 7` (see `raw\batch_NNNN`) |
| `--fewer` | off | Accept fewer photos than before (one had been cut in pieces) and drop the leftover numbers |

Plus finding photos and touch-up options.

### scan.bat devices, scan.bat info

| Option | Default | What it does |
|---|---|---|
| `--device ID` | first scanner | `info` only: which scanner to describe |

### faces.bat [FILES] (faces only)

| Option | Default | What it does |
|---|---|---|
| `FILES` | scan instead | Photo files or folders to take faces from instead of scanning |
| `--out FOLDER` | `Pictures\Faces`, or `PHOTOSCAN_FACES` | Where the faces go |
| `--margin N` | 0.6 | Room around each face, as a share of the face size: 0.2 just the face, 1.5 takes in the shoulders |
| `--min-face-px N` | 80 | Skip faces narrower than this many pixels (80 px is about 3.4 mm at 600 dpi) |
| `--dpi N` | 600 | Scan resolution; also used for files that don't record theirs |
| `--cut` | off | The files are whole scanner-bed scans: cut the photos out first |
| `--device ID` | first scanner | Which scanner to use |
| `--no-preview` | off | Don't open the preview sheet of the faces found |

Plus `--sensitivity`, `--min-size-cm`, `--format` and touch-up options.

## For developers

```
.venv\Scripts\python -m pip install pytest
.venv\Scripts\python -m pytest tests
```

The tests use made-up scans and don't need a scanner.

- `photoscan/wia.py`: talks to the scanner
- `photoscan/detect.py`: finds and straightens photos
- `photoscan/pairing.py`: matches fronts with backs
- `photoscan/enhance.py`: touch-up (dust, colour, contrast, upright)
- `photoscan/faces.py`: faces only (finding, cropping, the faces folder)
- `photoscan/pipeline.py`, `archive.py`: saving files and the manifest
- `photoscan/cli.py`: the interactive program

## License

MIT, see [LICENSE](LICENSE).
