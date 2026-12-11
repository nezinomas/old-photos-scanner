"""Faces only: cut every face out of a photo into a file of its own.

For projects that need faces, not the family archive: nothing here touches
the archive, and the faces go to a folder of their own with a faces.csv
saying where each one came from.
"""
from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import enhance as enh
from .archive import write_image

CSV_FIELDS = ["file", "source", "photo", "face", "score", "x", "y", "width", "height", "saved"]


def default_faces_dir() -> Path:
    env = os.environ.get("PHOTOSCAN_FACES")
    if env:
        return Path(env)
    return Path.home() / "Pictures" / "Faces"


@dataclass
class Face:
    x: float
    y: float
    w: float
    h: float
    score: float


def find_faces(img: np.ndarray, detector, min_px: float = 80, max_side: int = 1600) -> list[Face]:
    """Upright faces at least `min_px` wide, left to right."""
    out = []
    for f in detector.detect(img, max_side):
        eye_y = (f[5] + f[7]) / 2
        mouth_y = (f[11] + f[13]) / 2
        if eye_y >= mouth_y or f[2] < min_px:
            continue
        out.append(Face(*(float(v) for v in f[:4]), float(f[14])))
    return sorted(out, key=lambda a: (a.x, a.y))


def face_box(face: Face, shape, margin: float = 0.6) -> tuple[int, int, int, int]:
    """Square (x0, y0, x1, y1) around the face with `margin` of the face size
    on each side, a little more above for the hair, kept inside the image."""
    H, W = shape[:2]
    side = max(face.w, face.h) * (1 + 2 * margin)
    cx = face.x + face.w / 2
    cy = face.y + face.h / 2 - 0.1 * face.h
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def upright(img: np.ndarray, detector) -> np.ndarray:
    return enh.rotate(img, enh.upright_by_faces(img, detector))


def prepare(img: np.ndarray, dpi: float, detector, opt: "enh.Options | None") -> np.ndarray:
    """Touch up (if `opt`) and turn the photo so its faces are upright."""
    if opt is not None:
        return enh.enhance_front(img, dpi, opt, detector if opt.rotate else None).image
    return upright(img, detector)


class FaceFolder:
    """The output folder: 0001.jpg, 0002.jpg, ... and faces.csv."""

    def __init__(self, root: Path, ext: str = ".jpg"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ext = ext
        self.csv = self.root / "faces.csv"
        nums = [int(m.group(1)) for p in self.root.iterdir()
                if (m := re.fullmatch(r"(\d{4,})\.\w+", p.name))]
        self.next = max(nums, default=0) + 1

    def save(self, img: np.ndarray, faces: list[Face], margin: float, dpi: float | None,
             source: str, photo: str) -> list[tuple[str, np.ndarray]]:
        rows, saved = [], []
        now = datetime.now().isoformat(timespec="seconds")
        for i, f in enumerate(faces, 1):
            x0, y0, x1, y1 = face_box(f, img.shape, margin)
            crop = img[y0:y1, x0:x1]
            name = f"{self.next:04d}{self.ext}"
            write_image(self.root / name, crop, dpi)
            self.next += 1
            saved.append((name, crop))
            rows.append({"file": name, "source": source, "photo": photo, "face": i,
                         "score": f"{f.score:.2f}", "x": int(f.x), "y": int(f.y),
                         "width": int(f.w), "height": int(f.h), "saved": now})
        if rows:
            new = not self.csv.exists()
            with open(self.csv, "a", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
                if new:
                    w.writeheader()
                w.writerows(rows)
        return saved


def contact_sheet(crops: list[tuple[str, np.ndarray]], size: int = 200, cols: int = 6) -> np.ndarray:
    """Thumbnails of the faces with their file names, for a quick look."""
    if not crops:
        sheet = np.full((size, size * 2, 3), 255, np.uint8)
        cv2.putText(sheet, "no faces", (20, size // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (0, 0, 255), 2)
        return sheet
    cols = min(cols, len(crops))
    rows = (len(crops) + cols - 1) // cols
    sheet = np.full((rows * (size + 30), cols * size, 3), 255, np.uint8)
    for k, (name, c) in enumerate(crops):
        s = size / max(c.shape[:2])
        t = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        r, q = divmod(k, cols)
        y, x = r * (size + 30), q * size
        sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
        cv2.putText(sheet, name, (x + 5, y + size + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 1)
    return sheet
