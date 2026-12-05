"""Turn one front scan + one back scan into numbered, paired photo files."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import __version__
from .archive import Archive, read_image, write_image
from . import enhance as enh
from .detect import Region, draw_preview, extract, find_photos
from .pairing import pair


@dataclass
class Side:
    img: np.ndarray
    dpi: float
    regions: list[Region] = field(default_factory=list)


def detect_side(img: np.ndarray, dpi: float, sensitivity: float = 1.5,
                min_size_in: float = 0.8) -> Side:
    return Side(img, dpi, find_photos(img, dpi, min_size_in=min_size_in, sensitivity=sensitivity))


def _fit(front: Side, back: Side, bed_w_in: float, mode: str) -> float:
    """How badly the backs match the fronts (0 = perfect): size differences in
    inches plus a penalty for every photo left without a partner."""
    total = 0.0
    for fi, bi, _ in pair(front.regions, front.dpi, back.regions, back.dpi, bed_w_in, mode):
        if fi is None or bi is None:
            total += 2.0
            continue
        f = front.regions[fi].in_inches(front.dpi)
        b = back.regions[bi].in_inches(back.dpi)
        fs, bs = sorted((f["width"], f["height"])), sorted((b["width"], b["height"]))
        total += abs(fs[0] - bs[0]) + abs(fs[1] - bs[1])
    return total


def detect_backs(front: Side, img: np.ndarray, dpi: float, bed_w_in: float, mode: str,
                 sensitivity: float = 1.5, min_size_in: float = 0.8) -> Side:
    """Find the backs, using the fronts as a guide.

    Plain white backs on the white scanner lid are hard to see, so if the backs
    don't come out the same size as their fronts, detection is retried at
    higher sensitivities and the result that matches the fronts best is kept.
    """
    best, best_fit = None, None
    for factor in (1.0, 1.4, 1.8):
        side = detect_side(img, dpi, sensitivity * factor, min_size_in)
        fit = _fit(front, side, bed_w_in, mode)
        if best_fit is None or fit < best_fit - 0.05:
            best, best_fit = side, fit
        if best_fit < 0.15 * max(1, len(front.regions)):
            break
    return best


def refine_fronts(front: Side, back: Side, bed_w_in: float, mode: str,
                  sensitivity: float = 1.5, min_size_in: float = 0.8) -> Side:
    """The other way round: if a front came out smaller than its back (a white
    border lost against the white lid), look again more carefully and keep
    whichever result matches the backs best."""
    best, best_fit = front, _fit(front, back, bed_w_in, mode)
    if best_fit < 0.15 * max(1, len(front.regions)):
        return front
    for factor in (1.4, 1.8, 2.4):
        side = detect_side(front.img, front.dpi, sensitivity * factor, min_size_in)
        fit = _fit(side, back, bed_w_in, mode)
        if fit < best_fit - 0.05:
            best, best_fit = side, fit
    return best


def plan_pairs(front: Side, back: Side | None, bed_w_in: float, mode: str):
    if back is None:
        return [(i, None, None) for i in range(len(front.regions))]
    return pair(front.regions, front.dpi, back.regions, back.dpi, bed_w_in, mode)


def preview_images(front: Side, back: Side | None, pairs, first_id: int, ids=None):
    """Previews labelled with the ids the photos will get."""
    f_labels = [""] * len(front.regions)
    b_labels = [""] * (len(back.regions) if back else 0)
    ids = ids or [first_id + k for k in range(len(pairs))]
    for (fi, bi, _), n in zip(pairs, ids):
        label = f"{n:04d}"
        if fi is not None:
            f_labels[fi] = label
        if bi is not None:
            b_labels[bi] = label + ("" if fi is not None else "?")
    fp = draw_preview(front.img, front.regions, front.dpi, f_labels)
    bp = draw_preview(back.img, back.regions, back.dpi, b_labels) if back else None
    return fp, bp


def save_batch(
    archive: Archive,
    front: Side,
    back: Side | None,
    pairs,
    bed_w_in: float,
    mode: str,
    photo_ext: str = ".jpg",
    source: str = "scanner",
    log=print,
    enhance: "enh.Options | None" = None,
    redo: dict | None = None,
) -> list[dict]:
    """Save a batch. With `redo` (the batch's old batch.json) the batch keeps
    its number, photo numbers and date, and its original scans aren't rewritten."""
    if redo is None:
        batch_no = archive.next_batch
        first_id = archive.next_photo
        now = datetime.now().isoformat(timespec="seconds")
    else:
        batch_no = int(redo["batch"])
        first_id = int(redo["photos"][0]["id"])
        now = redo["scanned_at"]
    # Photo numbers: new ones count up; a redone batch keeps its old numbers and
    # any extra photo found (e.g. two that had been taken as one) gets a new one.
    if redo is None:
        ids = [first_id + k for k in range(len(pairs))]
    else:
        old_ids = [int(p["id"]) for p in redo["photos"]]
        extra = len(pairs) - len(old_ids)
        ids = old_ids[:len(pairs)] + [archive.next_photo + k for k in range(max(0, extra))]
    bdir = archive.batch_dir(batch_no)
    bdir.mkdir(parents=True, exist_ok=True)

    if redo is None:
        log(f"  saving original scans to {bdir}")
        write_image(bdir / "front.png", front.img)
        if back is not None:
            write_image(bdir / "back.png", back.img)
    fp, bp = preview_images(front, back, pairs, first_id, ids)
    write_image(bdir / "front_preview.jpg", fp, quality=85)
    if bp is not None:
        write_image(bdir / "back_preview.jpg", bp, quality=85)

    rows, photos_meta = [], []
    for (fi, bi, cost), pid in zip(pairs, ids):
        name = f"{pid:04d}"
        row = {"id": name, "batch": batch_no,
               "batch_type": "with backs" if back is not None else "fronts only", "front_dpi": front.dpi,
               "back_dpi": back.dpi if back else "", "scanned_at": now,
               "year": "", "notes": "", "front": "", "back": ""}
        meta = {"id": name}
        if fi is not None:
            r = front.regions[fi]
            fname = f"{name}_front{photo_ext}"
            crop = extract(front.img, r)
            write_image(archive.photos / fname, crop, front.dpi)
            if enhance is not None:
                meta["front_enhance"] = enhance_one(archive, fname, crop, front.dpi,
                                                    "front", enhance, log)
            row.update(front=f"photos/{fname}",
                       width_cm=round(r.width / front.dpi * 2.54, 1),
                       height_cm=round(r.height / front.dpi * 2.54, 1),
                       skew_deg=round(r.angle, 1))
            meta["front"] = {"file": fname, "region": r.to_dict()}
        if bi is not None:
            r = back.regions[bi]
            bname = f"{name}_back{photo_ext}"
            crop = extract(back.img, r)
            write_image(archive.photos / bname, crop, back.dpi)
            if enhance is not None:
                meta["back_enhance"] = enhance_one(archive, bname, crop, back.dpi,
                                                   "back", enhance, log)
            row["back"] = f"photos/{bname}"
            meta["back"] = {"file": bname, "region": r.to_dict()}
            if fi is None:
                row.update(width_cm=round(r.width / back.dpi * 2.54, 1),
                           height_cm=round(r.height / back.dpi * 2.54, 1))
        if fi is not None and (bi is not None or back is None):
            row["status"] = "ok" if back is not None else "front only"
        elif fi is not None:
            row["status"] = "back missing"
        else:
            row["status"] = "back without front"
        meta["status"] = row["status"]
        meta["pair_cost"] = cost
        rows.append(row)
        photos_meta.append(meta)

    info = {
        "batch": batch_no,
        "scanned_at": now,
        "source": source,
        "tool_version": __version__,
        "batch_type": "with backs" if back is not None else "fronts only",
        "flip_mode": mode,
        "bed_width_in": bed_w_in,
        "front": {"file": "front.png", "dpi": front.dpi,
                  "size_px": [int(front.img.shape[1]), int(front.img.shape[0])]},
        "back": ({"file": "back.png", "dpi": back.dpi,
                  "size_px": [int(back.img.shape[1]), int(back.img.shape[0])]}
                 if back is not None else None),
        "photos": photos_meta,
    }
    (bdir / "batch.json").write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                     encoding="utf-8")
    if redo is None:
        archive.append_manifest(rows)
        archive.commit_batch(batch_no, len(rows))
    else:
        info["redone_at"] = datetime.now().isoformat(timespec="seconds")
        (bdir / "batch.json").write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
        archive.update_manifest(rows)
        extra = len(pairs) - len(redo["photos"])
        if extra > 0:
            archive.use_photo_numbers(extra)
    return rows


def redo_batch(archive: Archive, batch_no: int, sensitivity: float = 1.5,
               min_size_in: float = 0.8, photo_ext: str = ".jpg",
               enhance: "enh.Options | None" = None, log=print,
               allow_fewer: bool = False) -> list[dict]:
    """Cut a saved batch out again from its original scans (e.g. after a
    better detection), keeping the same photo numbers. If it now gives fewer
    photos (one photo had been cut in pieces), allow_fewer drops the
    numbers left over."""
    bdir = archive.batch_dir(batch_no)
    old = json.loads((bdir / "batch.json").read_text(encoding="utf-8"))
    fimg, _ = read_image(bdir / old["front"]["file"])
    front = detect_side(fimg, old["front"]["dpi"], sensitivity, min_size_in)
    back = None
    bed_w, mode = old["bed_width_in"], old["flip_mode"]
    if old.get("back"):
        bimg, _ = read_image(bdir / old["back"]["file"])
        back = detect_backs(front, bimg, old["back"]["dpi"], bed_w, mode, sensitivity, min_size_in)
        front = refine_fronts(front, back, bed_w, mode, sensitivity, min_size_in)
    pairs = plan_pairs(front, back, bed_w, mode)
    if len(pairs) < len(old["photos"]) and not allow_fewer:
        raise ValueError(f"batch {batch_no} now gives {len(pairs)} photos instead of "
                         f"{len(old['photos'])}; nothing changed. If a photo had been "
                         f"cut in pieces, run redo again with --fewer")
    for p in old["photos"]:  # remove the old cut-outs (names may change, e.g. a lost back)
        for side in ("front", "back"):
            if side in p:
                for folder in (archive.photos, archive.enhanced):
                    (folder / p[side]["file"]).unlink(missing_ok=True)
    rows = save_batch(archive, front, back, pairs, bed_w, mode, photo_ext=photo_ext,
                      source=old.get("source", "scanner"), log=log, enhance=enhance,
                      redo=old)
    dropped = [p["id"] for p in old["photos"][len(pairs):]]
    if dropped:
        archive.drop_photos(dropped)
        log(f"Batch {batch_no}: removed {', '.join(dropped)} (year/notes typed there are gone)")
    return rows


def enhance_one(archive: Archive, name: str, img: np.ndarray, dpi: float, side: str,
                opt: "enh.Options", log=print) -> dict:
    """Write a touched-up copy of one photo to enhanced/; return what was done."""
    if side == "front":
        res = enh.enhance_front(img, dpi, opt, enh.FaceDetector.get(log) if opt.rotate else None)
    else:
        res = enh.enhance_back(img, dpi, opt)
    write_image(archive.enhanced / name, res.image, dpi)
    return {"steps": res.steps, "rotation": res.rotation, "monochrome": res.monochrome}


def enhance_archive(archive: Archive, opt: "enh.Options", force: bool = False,
                    only: set[str] | None = None, log=print) -> int:
    """(Re)make enhanced copies for photos already in the archive."""
    done = 0
    for path in sorted(archive.photos.iterdir()):
        stem = path.stem  # 0001_front
        if "_" not in stem or path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
            continue
        pid, side = stem.split("_", 1)
        if only and pid not in only:
            continue
        if side not in ("front", "back"):
            continue
        out = archive.enhanced / path.name
        if out.exists() and not force:
            continue
        img, dpi = read_image(path)
        info = enhance_one(archive, path.name, img, dpi or 600.0, side, opt, log)
        log(f"  {path.name}: {', '.join(info['steps'])}")
        done += 1
    return done
