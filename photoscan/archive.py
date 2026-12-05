"""Where scans and cut-out photos are stored, and the manifest that lists them.

<archive>/
    state.json                 next photo id and batch number
    manifest.csv               one row per photo, all batches
    photos/0001_front.jpg      cut out and straightened
    photos/0001_back.jpg
    enhanced/0001_front.jpg    touched-up copy (contrast, colour, dust, upright)
    raw/batch_0001/front.png   untouched full-bed scans (originals)
    raw/batch_0001/back.png
    raw/batch_0001/front_preview.jpg, back_preview.jpg
    raw/batch_0001/batch.json  everything about this batch
"""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MANIFEST_FIELDS = [
    "id",
    "batch",
    "batch_type",
    "front",
    "back",
    "status",
    "front_dpi",
    "back_dpi",
    "width_cm",
    "height_cm",
    "skew_deg",
    "scanned_at",
    "year",
    "notes",
]


def default_archive_dir() -> Path:
    env = os.environ.get("PHOTOSCAN_ARCHIVE")
    if env:
        return Path(env)
    return Path.home() / "Pictures" / "OldPhotosArchive"


def write_image(path: Path, img: np.ndarray, dpi: float | None = None, quality: int = 95) -> None:
    """Save BGR image; works with non-ASCII paths on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg", ".tif", ".tiff"):
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        kw = {"dpi": (dpi, dpi)} if dpi else {}
        if ext in (".jpg", ".jpeg"):
            pil.save(path, quality=quality, subsampling=0, **kw)
        else:
            pil.save(path, compression="tiff_lzw", **kw)
        return
    params = [cv2.IMWRITE_PNG_COMPRESSION, 3] if ext == ".png" else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"could not encode {path}")
    buf.tofile(str(path))


def read_image(path: Path) -> tuple[np.ndarray, float | None]:
    """Read an image as BGR plus its dpi if the file records one."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"could not read image {path}")
    dpi = None
    try:
        with Image.open(path) as im:
            d = im.info.get("dpi")
            if d and float(d[0]) > 1:
                dpi = float(d[0])
    except Exception:
        pass
    return img, dpi


class Archive:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.photos = self.root / "photos"
        self.raw = self.root / "raw"
        self.enhanced = self.root / "enhanced"
        self.manifest = self.root / "manifest.csv"
        self.state_file = self.root / "state.json"
        self.photos.mkdir(parents=True, exist_ok=True)
        self.raw.mkdir(parents=True, exist_ok=True)
        self.state = self._load_state()

    def _load_state(self) -> dict:
        if self.state_file.exists():
            return json.loads(self.state_file.read_text(encoding="utf-8"))
        # Recover from existing files if state.json was lost.
        ids = [int(p.name[:4]) for p in self.photos.glob("[0-9][0-9][0-9][0-9]_*")]
        batches = [int(p.name.split("_")[1]) for p in self.raw.glob("batch_*") if p.is_dir()]
        return {
            "next_photo": max(ids, default=0) + 1,
            "next_batch": max(batches, default=0) + 1,
        }

    def _save_state(self) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_file)

    @property
    def next_batch(self) -> int:
        return int(self.state["next_batch"])

    @property
    def next_photo(self) -> int:
        return int(self.state["next_photo"])

    def batch_dir(self, n: int) -> Path:
        return self.raw / f"batch_{n:04d}"

    def append_manifest(self, rows: list[dict]) -> None:
        new = not self.manifest.exists()
        # utf-8-sig so Excel shows Lithuanian letters correctly.
        with open(self.manifest, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            for r in rows:
                w.writerow(r)

    def update_manifest(self, rows: list[dict]) -> None:
        """Replace rows (by id) in the manifest, keeping year and notes typed in."""
        with open(self.manifest, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or MANIFEST_FIELDS)
            existing = list(reader)
        new = {r["id"]: r for r in rows}
        for i, old in enumerate(existing):
            if old["id"] in new:
                r = dict(new.pop(old["id"]))
                r["year"], r["notes"] = old.get("year", ""), old.get("notes", "")
                existing[i] = {**old, **{k: r.get(k, "") for k in MANIFEST_FIELDS}}
        existing.extend(new.values())
        for k in MANIFEST_FIELDS:
            if k not in fields:
                fields.append(k)
        tmp = self.manifest.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(existing)
        os.replace(tmp, self.manifest)

    def drop_photos(self, ids: list[str]) -> None:
        """Remove photos from the manifest (after a redo found fewer photos).
        If they were the last numbers given out, those numbers are reused."""
        with open(self.manifest, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or MANIFEST_FIELDS)
            kept = [r for r in reader if r["id"] not in set(ids)]
        tmp = self.manifest.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(kept)
        os.replace(tmp, self.manifest)
        top = max((int(r["id"]) for r in kept), default=0)
        if all(int(i) > top for i in ids) and self.next_photo == max(int(i) for i in ids) + 1:
            self.state["next_photo"] = top + 1
            self._save_state()

    def use_photo_numbers(self, n: int) -> None:
        self.state["next_photo"] = self.next_photo + n
        self._save_state()

    def commit_batch(self, batch_no: int, photos_used: int) -> None:
        self.state["next_batch"] = batch_no + 1
        self.state["next_photo"] = self.next_photo + photos_used
        self.state["updated"] = datetime.now().isoformat(timespec="seconds")
        self._save_state()
