"""Turn one front scan + one back scan into numbered, paired photo files."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import __version__
from .archive import Archive, write_image
from .detect import Region, draw_preview, extract, find_photos
from .pairing import pair


@dataclass
class Side:
    img: np.ndarray
    dpi: float
    regions: list[Region] = field(default_factory=list)


def detect_side(img: np.ndarray, dpi: float, sensitivity: float = 1.0,
                min_size_in: float = 0.8) -> Side:
    return Side(img, dpi, find_photos(img, dpi, min_size_in=min_size_in, sensitivity=sensitivity))


def plan_pairs(front: Side, back: Side | None, bed_w_in: float, mode: str):
    if back is None:
        return [(i, None, None) for i in range(len(front.regions))]
    return pair(front.regions, front.dpi, back.regions, back.dpi, bed_w_in, mode)


def preview_images(front: Side, back: Side | None, pairs, first_id: int):
    """Previews labelled with the ids the photos will get."""
    f_labels = [""] * len(front.regions)
    b_labels = [""] * (len(back.regions) if back else 0)
    n = first_id
    for fi, bi, _ in pairs:
        label = f"{n:04d}"
        if fi is not None:
            f_labels[fi] = label
        if bi is not None:
            b_labels[bi] = label + ("" if fi is not None else "?")
        n += 1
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
) -> list[dict]:
    batch_no = archive.next_batch
    bdir = archive.batch_dir(batch_no)
    bdir.mkdir(parents=True, exist_ok=True)
    now = datetime.now().isoformat(timespec="seconds")

    log(f"  saving original scans to {bdir}")
    write_image(bdir / "front.png", front.img)
    if back is not None:
        write_image(bdir / "back.png", back.img)
    fp, bp = preview_images(front, back, pairs, archive.next_photo)
    write_image(bdir / "front_preview.jpg", fp, quality=85)
    if bp is not None:
        write_image(bdir / "back_preview.jpg", bp, quality=85)

    rows, photos_meta = [], []
    pid = archive.next_photo
    for fi, bi, cost in pairs:
        name = f"{pid:04d}"
        row = {"id": name, "batch": batch_no,
               "batch_type": "with backs" if back is not None else "fronts only", "front_dpi": front.dpi,
               "back_dpi": back.dpi if back else "", "scanned_at": now,
               "year": "", "notes": "", "front": "", "back": ""}
        meta = {"id": name}
        if fi is not None:
            r = front.regions[fi]
            fname = f"{name}_front{photo_ext}"
            write_image(archive.photos / fname, extract(front.img, r), front.dpi)
            row.update(front=f"photos/{fname}",
                       width_cm=round(r.width / front.dpi * 2.54, 1),
                       height_cm=round(r.height / front.dpi * 2.54, 1),
                       skew_deg=round(r.angle, 1))
            meta["front"] = {"file": fname, "region": r.to_dict()}
        if bi is not None:
            r = back.regions[bi]
            bname = f"{name}_back{photo_ext}"
            write_image(archive.photos / bname, extract(back.img, r), back.dpi)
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
        pid += 1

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
    archive.append_manifest(rows)
    archive.commit_batch(batch_no, len(rows))
    return rows
