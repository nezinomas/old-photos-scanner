"""Command line: `python -m photoscan [scan|process|enhance|redo|faces|devices|info]`."""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from .archive import Archive, default_archive_dir, read_image, write_image
from . import enhance as enh
from . import faces as fc
from .pipeline import (Side, detect_backs, detect_side, enhance_archive, plan_pairs,
                       preview_images, redo_batch, refine_fronts, save_batch)

STEPS = ("glare", "dust", "denoise", "color", "contrast", "sharpen", "rotate", "cast")


def _enhance_options(args) -> "enh.Options | None":
    if not getattr(args, "enhance", True):
        return None
    skip = {x.strip() for x in (args.skip or "").split(",") if x.strip()}
    bad = skip - set(STEPS)
    if bad:
        raise SystemExit(f"unknown step(s) for --skip: {', '.join(sorted(bad))}; "
                         f"choose from {', '.join(STEPS)}")
    extra = {x.strip() for x in (getattr(args, "with_", None) or "").split(",") if x.strip()}
    bad = extra - set(STEPS)
    if bad:
        raise SystemExit(f"unknown step(s) for --with: {', '.join(sorted(bad))}")
    defaults = enh.Options()
    flags = {k: (getattr(defaults, k) or k in extra) and k not in skip for k in STEPS}
    return enh.Options(**flags, strength=args.strength)


def _open(path: Path) -> None:
    """Show a file in the default viewer (Windows), quietly ignore elsewhere."""
    try:
        if hasattr(os, "startfile"):
            os.startfile(str(path))  # type: ignore[attr-defined]
    except OSError:
        pass


def _ask(prompt: str, choices: str) -> str:
    """Ask until the answer is Enter ('') or one of `choices`."""
    while True:
        try:
            a = input(prompt).strip().lower()
        except EOFError:
            return "q"
        if a == "" or (a and a[0] in choices):
            return a[:1]
        print(f"  Please press Enter or one of: {', '.join(choices)}")


def _summary(pairs) -> str:
    ok = sum(1 for f, b, _ in pairs if f is not None and b is not None)
    nf = sum(1 for f, b, _ in pairs if f is not None and b is None)
    nb = sum(1 for f, b, _ in pairs if f is None)
    s = f"{ok} paired"
    if nf:
        s += f", {nf} front(s) without a back"
    if nb:
        s += f", {nb} back(s) without a front"
    return s


def cmd_scan(args) -> int:
    from .wia import Scanner, ScannerError

    archive = Archive(args.archive)
    print(f"Archive folder: {archive.root}")
    try:
        scanner = Scanner(args.device)
    except ScannerError as e:
        print(f"ERROR: {e}")
        return 2
    except Exception as e:
        print(f"ERROR talking to the scanner: {e}")
        return 2
    bed_w = scanner.bed_w_in
    print(f"Scanner bed: {bed_w * 2.54:.1f} x {scanner.bed_h_in * 2.54:.1f} cm")
    print(f"Fronts at {args.front_dpi} dpi, backs at {args.back_dpi} dpi, flip mode: {args.flip}")
    tmp = archive.root / "_current"
    tmp.mkdir(exist_ok=True)

    def do_scan(label: str, dpi: int, front: Side | None = None) -> Side | None:
        print(f"  scanning {label} at {dpi} dpi ...", flush=True)
        t = time.time()
        try:
            img = scanner.scan(dpi)
        except Exception as e:
            print(f"  ERROR: scan failed: {e}")
            return None
        print(f"  done in {time.time() - t:.0f}s, finding photos ...", flush=True)
        if front is not None:
            return detect_backs(front, img, dpi, bed_w, args.flip, args.sensitivity,
                                args.min_size_cm / 2.54)
        return detect_side(img, dpi, args.sensitivity, args.min_size_cm / 2.54)

    with_backs = args.backs
    while True:
        print()
        print("=" * 64)
        print(f"Batch {archive.next_batch}  (next photo number {archive.next_photo:04d})")
        print("Lay photos FACE DOWN on the glass, about 1 cm apart and 1 cm from")
        print("the edges. Cover them with the black sheet, close the lid.")
        while True:
            kind = ("WITH BACKS (writing on the back, backs get scanned too)" if with_backs
                    else "FRONTS ONLY (nothing written on the backs)")
            print(f"Batch type: {kind}")
            a = _ask("Press Enter to scan the FRONTS, t = switch batch type, q = quit: ", "tq")
            if a == "t":
                with_backs = not with_backs
                continue
            break
        if a == "q":
            break

        front = do_scan("fronts", args.front_dpi)
        if front is None:
            continue
        while True:
            fp, _ = preview_images(front, None, [(i, None, None) for i in range(len(front.regions))],
                                   archive.next_photo)
            write_image(tmp / "front_preview.jpg", fp, quality=80)
            if args.preview:
                _open(tmp / "front_preview.jpg")
            print(f"  found {len(front.regions)} photo(s). Preview: {tmp / 'front_preview.jpg'}")
            a = _ask("  Enter = looks right, r = scan fronts again, q = quit: ", "rq")
            if a == "r":
                front = do_scan("fronts", args.front_dpi) or front
                continue
            break
        if a == "q":
            break

        back = None
        if not with_backs:
            pairs = plan_pairs(front, None, bed_w, args.flip)
            rows = save_batch(archive, front, None, pairs, bed_w, args.flip,
                              photo_ext=args.format, source="scanner",
                              enhance=_enhance_options(args))
            print("  saved photos " + ", ".join(r["id"] for r in rows) + " (fronts only)")
            continue
        print()
        print("Now turn each photo over WHERE IT LIES (flip it left to right, like a")
        print("page), so its back faces the glass. Cover with the black sheet again.")
        a = _ask("Press Enter to scan the BACKS, s = skip backs for this batch, q = quit: ", "sq")
        if a == "q":
            break
        if a != "s":
            back = do_scan("backs", args.back_dpi, front)
            if back is not None:
                front = refine_fronts(front, back, bed_w, args.flip, args.sensitivity,
                                      args.min_size_cm / 2.54)
            while True:
                pairs = plan_pairs(front, back, bed_w, args.flip)
                fp, bp = preview_images(front, back, pairs, archive.next_photo)
                if bp is not None:
                    write_image(tmp / "back_preview.jpg", bp, quality=80)
                    if args.preview:
                        _open(tmp / "back_preview.jpg")
                if back is None:
                    print("  the backs could not be scanned")
                else:
                    print(f"  {_summary(pairs)}. Preview: {tmp / 'back_preview.jpg'}")
                if any(f is None or b is None for f, b, _ in pairs):
                    print("  ! Not every photo found its pair. Check that each photo was")
                    print("    flipped in place and none touch each other, then rescan.")
                a = _ask("  Enter = save, r = scan backs again, d = discard batch: ", "rd")
                if a == "r":
                    back = do_scan("backs", args.back_dpi, front) or back
                    front = refine_fronts(front, back, bed_w, args.flip, args.sensitivity,
                                          args.min_size_cm / 2.54)
                    continue
                break
            if a == "d":
                print("  batch discarded")
                continue
        pairs = plan_pairs(front, back, bed_w, args.flip)
        rows = save_batch(archive, front, back, pairs, bed_w, args.flip,
                          photo_ext=args.format, source="scanner",
                          enhance=_enhance_options(args))
        ids = ", ".join(r["id"] for r in rows)
        print(f"  saved photos {ids}")
    print("Bye. Your scans are in", archive.root)
    return 0


def cmd_process(args) -> int:
    """Use scans made with another program (e.g. Canon's own software)."""
    archive = Archive(args.archive)
    fimg, fdpi = read_image(Path(args.front))
    fdpi = args.front_dpi or fdpi
    if not fdpi:
        print("ERROR: front file has no dpi recorded; pass --front-dpi")
        return 2
    front = detect_side(fimg, fdpi, args.sensitivity, args.min_size_cm / 2.54)
    back = None
    if args.back:
        bimg, bdpi = read_image(Path(args.back))
        bdpi = args.back_dpi or bdpi
        if not bdpi:
            print("ERROR: back file has no dpi recorded; pass --back-dpi")
            return 2
    bed_w = args.bed_width_cm / 2.54 if args.bed_width_cm else fimg.shape[1] / fdpi
    if args.back:
        back = detect_backs(front, bimg, bdpi, bed_w, args.flip, args.sensitivity,
                            args.min_size_cm / 2.54)
        front = refine_fronts(front, back, bed_w, args.flip, args.sensitivity,
                              args.min_size_cm / 2.54)
    pairs = plan_pairs(front, back, bed_w, args.flip)
    print(f"Found {len(front.regions)} front(s)"
          + (f", {len(back.regions)} back(s): {_summary(pairs)}" if back else ""))
    if args.dry_run:
        out = Path(args.dry_run)
        out.mkdir(parents=True, exist_ok=True)
        fp, bp = preview_images(front, back, pairs, archive.next_photo)
        write_image(out / "front_preview.jpg", fp, quality=85)
        if bp is not None:
            write_image(out / "back_preview.jpg", bp, quality=85)
        print(f"Dry run: previews written to {out}, nothing saved to the archive")
        return 0
    rows = save_batch(archive, front, back, pairs, bed_w, args.flip,
                      photo_ext=args.format, source=f"files: {args.front}, {args.back}",
                      enhance=_enhance_options(args))
    print("Saved photos " + ", ".join(r["id"] for r in rows) + f" in {archive.photos}")
    return 0


def cmd_enhance(args) -> int:
    """Make (or remake with --force) touched-up copies of photos already scanned."""
    archive = Archive(args.archive)
    opt = _enhance_options(args)
    if opt is None:
        print("Nothing to do (--no-enhance)")
        return 0
    only = {f"{int(x):04d}" for x in args.ids} if args.ids else None
    n = enhance_archive(archive, opt, force=args.force, only=only)
    print(f"Enhanced {n} file(s) into {archive.enhanced}")
    return 0


def cmd_redo(args) -> int:
    """Cut saved batches out again from their original scans, same numbers."""
    archive = Archive(args.archive)
    rc = 0
    for n in args.batches:
        try:
            rows = redo_batch(archive, int(n), args.sensitivity, args.min_size_cm / 2.54,
                              args.format, _enhance_options(args),
                              allow_fewer=args.fewer)
        except (OSError, ValueError, KeyError) as e:
            print(f"Batch {n}: {e}")
            rc = 1
            continue
        sizes = ", ".join(f"{r['id']} {r.get('width_cm', '?')}x{r.get('height_cm', '?')} cm"
                          for r in rows)
        print(f"Batch {n} redone: {sizes}")
    return rc


def _face_photos(args, detector, opt):
    """(source, photo label, image, dpi) for each photo in the files given."""
    from .detect import extract
    files = []
    for f in args.files:
        p = Path(f)
        if p.is_dir():
            files += sorted(x for x in p.iterdir()
                            if x.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
        else:
            files.append(p)
    for p in files:
        try:
            img, dpi = read_image(p)
        except Exception as e:
            print(f"  {p.name}: could not read ({e})")
            continue
        dpi = dpi or args.dpi
        if args.cut:
            side = detect_side(img, dpi, args.sensitivity, args.min_size_cm / 2.54)
            for i, r in enumerate(side.regions, 1):
                yield str(p), str(i), fc.prepare(extract(img, r), dpi, detector, opt), dpi
        else:
            yield str(p), "", fc.prepare(img, dpi, detector, opt), dpi


def _cut_faces(args, photos) -> list:
    """Faces found in each photo: [(source, photo, image, dpi, faces)]."""
    found = []
    for source, photo, img, dpi in photos:
        faces = fc.find_faces(img, args.detector, args.min_face_px)
        found.append((source, photo, img, dpi, faces))
    return found


def _save_faces(folder, args, found) -> list:
    saved = []
    for source, photo, img, dpi, faces in found:
        saved += folder.save(img, faces, args.margin, dpi, source, photo)
    return saved


def cmd_faces(args) -> int:
    """Scan photos (or read files) and keep only the faces, one file each."""
    folder = fc.FaceFolder(args.out, args.format)
    print(f"Faces folder: {folder.root}")
    args.detector = enh.FaceDetector.get()
    if args.detector is None:
        print("ERROR: face detection is not available")
        return 2
    opt = _enhance_options(args)

    if args.files:
        n = 0
        for item in _face_photos(args, args.detector, opt):
            found = _cut_faces(args, [item])
            saved = _save_faces(folder, args, found)
            n += len(saved)
            label = Path(item[0]).name + (f" photo {item[1]}" if item[1] else "")
            print(f"  {label}: {len(saved)} face(s)"
                  + (f" ({saved[0][0]} - {saved[-1][0]})" if saved else ""))
        print(f"Saved {n} face(s) in {folder.root}")
        return 0

    from .detect import extract
    from .wia import Scanner, ScannerError
    try:
        scanner = Scanner(args.device)
    except ScannerError as e:
        print(f"ERROR: {e}")
        return 2
    except Exception as e:
        print(f"ERROR talking to the scanner: {e}")
        return 2
    sheet_path = folder.root / "_preview.jpg"

    def do_scan():
        print(f"  scanning at {args.dpi} dpi ...", flush=True)
        t = time.time()
        try:
            img = scanner.scan(args.dpi)
        except Exception as e:
            print(f"  ERROR: scan failed: {e}")
            return None
        print(f"  done in {time.time() - t:.0f}s, finding photos and faces ...", flush=True)
        side = detect_side(img, args.dpi, args.sensitivity, args.min_size_cm / 2.54)
        stamp = datetime.now().strftime("scan %Y-%m-%d %H:%M:%S")
        photos = [(stamp, str(i), fc.prepare(extract(img, r), args.dpi, args.detector, opt), args.dpi)
                  for i, r in enumerate(side.regions, 1)]
        return _cut_faces(args, photos)

    while True:
        print()
        print("=" * 64)
        print("Lay photos FACE DOWN on the glass, about 1 cm apart and 1 cm from")
        print("the edges, and close the lid.")
        a = _ask("Press Enter to scan, q = quit: ", "q")
        if a == "q":
            break
        found = do_scan()
        while found is not None:
            crops = [(f"{photo}.{i}", img[y0:y1, x0:x1])
                     for _, photo, img, _, faces in found
                     for i, f in enumerate(faces, 1)
                     for x0, y0, x1, y1 in [fc.face_box(f, img.shape, args.margin)]]
            write_image(sheet_path, fc.contact_sheet(crops), quality=85)
            if args.preview:
                _open(sheet_path)
            print(f"  {len(found)} photo(s), {len(crops)} face(s). Preview: {sheet_path}")
            a = _ask("  Enter = save the faces, r = scan again, d = discard: ", "rd")
            if a == "r":
                found = do_scan() or found
                continue
            if a == "d":
                print("  discarded")
            else:
                saved = _save_faces(folder, args, found)
                if saved:
                    print(f"  saved {saved[0][0]} - {saved[-1][0]}")
            break
    print("Bye. The faces are in", folder.root)
    return 0


def cmd_devices(args) -> int:
    from .wia import list_scanners

    found = list_scanners()
    if not found:
        print("No WIA scanners found.")
        return 1
    for s in found:
        print(f"{s['name']}\n    id: {s['id']}")
    return 0


def cmd_info(args) -> int:
    from .wia import describe

    print(describe(args.device))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="photoscan", description=__doc__)
    p.add_argument("--archive", type=Path, default=default_archive_dir(),
                   help="archive folder (default: %(default)s, or PHOTOSCAN_ARCHIVE)")
    sub = p.add_subparsers(dest="cmd")

    def common(sp):
        sp.add_argument("--flip", choices=["inplace", "mirror"], default="inplace",
                        help="how photos are turned over between scans (default: inplace)")
        sp.add_argument("--sensitivity", type=float, default=1.5,
                        help="raise (e.g. 2) if photo edges are missed, lower (e.g. 1) "
                             "if dust is found (default 1.5)")
        sp.add_argument("--min-size-cm", type=float, default=2.0,
                        help="ignore things smaller than this (default 2 cm)")
        sp.add_argument("--format", choices=[".jpg", ".png", ".tif"], default=".jpg",
                        help="file type for cut-out photos (default .jpg, quality 95)")
        enhance_opts(sp)

    def enhance_opts(sp, no_enhance_help="don't make touched-up copies in enhanced/"):
        sp.add_argument("--no-enhance", dest="enhance", action="store_false",
                        help=no_enhance_help)
        sp.add_argument("--strength", type=float, default=1.0,
                        help="touch-up strength: 0.5 gentler, 1.5 stronger (default 1)")
        sp.add_argument("--skip", metavar="STEPS",
                        help="comma-separated touch-up steps to leave out: " + ",".join(STEPS))
        sp.add_argument("--with", dest="with_", metavar="STEPS",
                        help="touch-up steps that are off by default to turn on (denoise, cast)")

    s = sub.add_parser("scan", help="interactive scanning (default)")
    s.add_argument("--front-dpi", type=int, default=600)
    s.add_argument("--back-dpi", type=int, default=400)
    s.add_argument("--fronts-only", dest="backs", action="store_false",
                   help="start with fronts-only batches (switch any time with t)")
    s.add_argument("--device", help="WIA device id (see 'devices'); default: first scanner")
    s.add_argument("--no-preview", dest="preview", action="store_false",
                   help="don't open preview pictures automatically")
    common(s)
    s.set_defaults(func=cmd_scan)

    pr = sub.add_parser("process", help="split and pair scans made with another program")
    pr.add_argument("front")
    pr.add_argument("back", nargs="?")
    pr.add_argument("--front-dpi", type=float)
    pr.add_argument("--back-dpi", type=float)
    pr.add_argument("--bed-width-cm", type=float,
                    help="only for --flip mirror when the scan is not the full bed width")
    pr.add_argument("--dry-run", metavar="DIR", help="only write previews to DIR")
    common(pr)
    pr.set_defaults(func=cmd_process)

    e = sub.add_parser("enhance", help="make touched-up copies of scanned photos")
    e.add_argument("ids", nargs="*", help="photo numbers (default: all without a copy yet)")
    e.add_argument("--force", action="store_true", help="redo copies that already exist")
    enhance_opts(e)
    e.set_defaults(func=cmd_enhance)

    rd = sub.add_parser("redo", help="cut saved batches out again from their original scans")
    rd.add_argument("batches", nargs="+", help="batch numbers (see raw\\batch_NNNN)")
    rd.add_argument("--fewer", action="store_true",
                    help="accept fewer photos than before (one had been cut in pieces)")
    common(rd)
    rd.set_defaults(func=cmd_redo)

    fa = sub.add_parser("faces", help="keep only the faces: scan photos (or read files) "
                                      "and save each face as a file of its own")
    fa.add_argument("files", nargs="*",
                    help="photo files or folders to take faces from instead of scanning")
    fa.add_argument("--out", type=Path, default=fc.default_faces_dir(),
                    help="folder for the faces (default: %(default)s, or PHOTOSCAN_FACES)")
    fa.add_argument("--margin", type=float, default=0.6,
                    help="room around each face, as a share of the face size (default 0.6)")
    fa.add_argument("--min-face-px", type=float, default=80,
                    help="skip faces narrower than this many pixels (default 80)")
    fa.add_argument("--dpi", type=int, default=600,
                    help="scan resolution; also used for files that record none (default 600)")
    fa.add_argument("--cut", action="store_true",
                    help="the files are whole scanner-bed scans: cut the photos out first")
    fa.add_argument("--sensitivity", type=float, default=1.5,
                    help="photo edge sensitivity, as for scan (default 1.5)")
    fa.add_argument("--min-size-cm", type=float, default=2.0,
                    help="ignore things smaller than this (default 2 cm)")
    fa.add_argument("--format", choices=[".jpg", ".png", ".tif"], default=".jpg",
                    help="file type for the faces (default .jpg, quality 95)")
    fa.add_argument("--device", help="WIA device id (see 'devices'); default: first scanner")
    fa.add_argument("--no-preview", dest="preview", action="store_false",
                    help="don't open the preview of the faces found")
    enhance_opts(fa, "cut the faces from the untouched photo, without touch-up")
    fa.set_defaults(func=cmd_faces)

    d = sub.add_parser("devices", help="list scanners")
    d.set_defaults(func=cmd_devices)
    i = sub.add_parser("info", help="show scanner properties (troubleshooting)")
    i.add_argument("--device")
    i.set_defaults(func=cmd_info)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not any(a in ("scan", "process", "enhance", "redo", "faces", "devices", "info", "-h", "--help") for a in argv):
        i = 0  # put "scan" after the global --archive option, if given
        while i < len(argv) and argv[i].startswith("--archive"):
            i += 1 if "=" in argv[i] else 2
        argv.insert(i, "scan")
    args = parser.parse_args(argv)
    return args.func(args)
