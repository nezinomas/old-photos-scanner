"""Find individual photos on a flatbed scan, and cut them out straight.

The scan is analysed at a low working resolution (WORK_DPI). The background
colour is estimated from a thin strip along the edges of the scan (that is the
scanner lid, or the black sheet laid over the photos). Everything that differs
clearly from it, or that has a strong edge, is treated as "photo". Each blob is
fitted with the smallest rotated rectangle, which gives both position and skew.

A dark background (black paper over the photos) makes this far more reliable,
especially for photos with white borders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import cv2
import numpy as np

WORK_DPI = 50


@dataclass
class Region:
    """A detected photo, in full-resolution pixel coordinates of its scan."""

    cx: float
    cy: float
    width: float  # along the photo's own x axis, after deskew
    height: float
    angle: float  # degrees the photo is rotated on the glass, in [-45, 45)
    corners: list  # [[x, y] * 4] ordered top-left, top-right, bottom-right, bottom-left

    def in_inches(self, dpi: float) -> dict:
        return {
            "cx": round(self.cx / dpi, 3),
            "cy": round(self.cy / dpi, 3),
            "width": round(self.width / dpi, 3),
            "height": round(self.height / dpi, 3),
            "angle": round(self.angle, 2),
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d["corners"] = [[round(x, 1), round(y, 1)] for x, y in self.corners]
        for k in ("cx", "cy", "width", "height", "angle"):
            d[k] = round(d[k], 2)
        return d


def _order_corners(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Order 4 rectangle corners TL, TR, BR, BL and return the skew angle in [-45, 45)."""
    pts = np.asarray(pts, dtype=np.float64)
    c = pts.mean(axis=0)
    e = pts[1] - pts[0]
    a = math.degrees(math.atan2(e[1], e[0]))
    a = ((a + 45.0) % 90.0) - 45.0
    r = math.radians(-a)
    rot = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
    q = (pts - c) @ rot.T  # now axis-aligned
    s = q[:, 0] + q[:, 1]
    d = q[:, 0] - q[:, 1]
    tl, br = int(np.argmin(s)), int(np.argmax(s))
    tr, bl = int(np.argmax(d)), int(np.argmin(d))
    return pts[[tl, tr, br, bl]], a


def find_photos(
    img: np.ndarray,
    dpi: float,
    min_size_in: float = 0.8,
    sensitivity: float = 1.5,
    pad_in: float = 0.02,
    return_mask: bool = False,
):
    """Return a list of Region for each photo found on the scan `img` (BGR)."""
    scale = WORK_DPI / float(dpi)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0)
    h, w = small.shape[:2]

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = max(2, int(0.12 * WORK_DPI))
    sides = [
        lab[:b].reshape(-1, 3),
        lab[-b:].reshape(-1, 3),
        lab[:, :b].reshape(-1, 3),
        lab[:, -b:].reshape(-1, 3),
    ]
    bg = np.median(np.concatenate(sides), axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    # Lid noise, judged by the cleanest sides: a photo pushed against an edge
    # of the glass must not make the lid look noisy.
    side_noise = sorted(
        float(np.percentile(np.linalg.norm(side - bg, axis=1), 90)) for side in sides
    )
    noise = side_noise[1]
    thr = max(10.0, noise * 2.0 + 6.0) / sensitivity
    mask = (dist > thr).astype(np.uint8) * 255

    # Edges help with photos whose border is close to the background colour.
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, int(40 / sensitivity), int(110 / sensitivity))
    mask = cv2.bitwise_or(mask, edges)

    raw = mask.copy()  # before gaps get closed; used to tell touching photos apart
    k = max(3, int(0.08 * WORK_DPI) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Fill holes so each photo becomes one solid blob.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(mask)
    cv2.drawContours(solid, contours, -1, 255, thickness=cv2.FILLED)
    # Remove dust, hairs and thin scratches on the glass.
    ko = max(3, int(0.2 * WORK_DPI) | 1)
    solid = cv2.morphologyEx(
        solid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (ko, ko))
    )

    solid = split_touching(solid, raw, min_size_in * WORK_DPI)

    contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_px = min_size_in * WORK_DPI
    regions: list[Region] = []
    inv = 1.0 / scale
    pad = pad_in * dpi
    for cnt in contours:
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(cnt)
        if min(rw, rh) < min_px:
            continue
        # A photo should fill most of its rectangle; skip odd shapes (lint, tape).
        if cv2.contourArea(cnt) < 0.6 * rw * rh:
            continue
        box = cv2.boxPoints(((cx, cy), (rw, rh), ang)) * inv
        corners, skew = _order_corners(box)
        width = float(np.linalg.norm(corners[1] - corners[0])) + 2 * pad
        height = float(np.linalg.norm(corners[3] - corners[0])) + 2 * pad
        ccx, ccy = corners.mean(axis=0)
        corners = cv2.boxPoints(((ccx, ccy), (width, height), skew))
        corners, skew = _order_corners(corners)
        region = Region(float(ccx), float(ccy), width, height, float(skew), corners.tolist())
        regions.append(trim_to_photo(img, region, bg, thr, dpi))

    regions = reading_order(regions, dpi)
    if return_mask:
        return regions, solid
    return regions


def _with_size(r: Region, left: float, top: float, right: float, bottom: float) -> Region:
    """Region shrunk by the given amounts (pixels) on each side of the photo."""
    w = r.width - left - right
    h = r.height - top - bottom
    a = math.radians(r.angle)
    ux, uy = math.cos(a), math.sin(a)  # photo's x axis on the glass
    vx, vy = -math.sin(a), math.cos(a)  # photo's y axis
    dx, dy = (left - right) / 2, (top - bottom) / 2
    cx = r.cx + ux * dx + vx * dy
    cy = r.cy + uy * dx + vy * dy
    corners, skew = _order_corners(cv2.boxPoints(((cx, cy), (w, h), r.angle)))
    return Region(float(cx), float(cy), float(w), float(h), float(skew), corners.tolist())


def trim_to_photo(img: np.ndarray, region: Region, bg_lab: np.ndarray, thr: float,
                  dpi: float, keep_in: float = 0.01, max_in: float = 0.5) -> Region:
    """Shave off strips of empty lid along each edge of a detected region.

    Detection works at low resolution and closes small gaps, so a region can
    carry a few millimetres of lid on some sides. Here each side is moved
    inwards, at full resolution, while the strip there is (almost) all lid
    colour."""
    crop = extract(img, region)
    if crop.size == 0:
        return region
    s = 100.0 / dpi  # check at 100 dpi: fast and still 0.25 mm steps
    small = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    photo = np.linalg.norm(lab - bg_lab, axis=2) > thr
    h, w = photo.shape
    limit = int(max_in * 100)

    def run(lines) -> int:
        n = 0
        for line in lines:
            if n >= limit or line.mean() > 0.06:
                break
            n += 1
        return n

    top = run(photo[i] for i in range(h))
    bottom = run(photo[h - 1 - i] for i in range(h))
    left = run(photo[:, i] for i in range(w))
    right = run(photo[:, w - 1 - i] for i in range(w))
    if top + bottom >= h - 2 or left + right >= w - 2:
        return region
    keep = keep_in * 100
    to_px = 1.0 / s
    shave = [max(0.0, v - keep) * to_px for v in (left, top, right, bottom)]
    if not any(shave):
        return region
    return _with_size(region, *shave)


def _fill(mask: np.ndarray) -> float:
    pts = cv2.findNonZero(mask)
    if pts is None:
        return 0.0
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
    return float(mask.sum()) / max(rw * rh, 1.0)


GAP_MAX = 0.1  # share of a cut line that may look like photo


def _best_cut(blob: np.ndarray, raw: np.ndarray, min_px: float):
    """Straight cut (axis, position) through a gap in the scan that splits a
    blob into two well-filled rectangles; None if there is no such cut."""
    area = float(blob.sum())
    h, w = blob.shape
    best, best_waste = None, None
    for axis in (0, 1):
        b = blob if axis == 0 else blob.T
        r = (raw if axis == 0 else raw.T) > 0
        n = b.shape[0]
        # A gap row: across the blob, almost nothing looks like photo (on it
        # or next to it). Real gaps measure ~0; a photo with a large white
        # area (a ceiling, a wall) still has 20% or more along any line.
        rmin = r.copy()
        rmin[1:] &= r[:-1]
        rmin[:-1] &= r[1:]
        inside = b.sum(axis=1)
        photo = (rmin & (b > 0)).sum(axis=1)
        prof = inside.astype(np.float32)
        raw_frac = (r & (b > 0)).sum(axis=1) / np.maximum(inside, 1)
        gap = np.zeros(n, bool)
        for cut in range(int(min_px), n - int(min_px)):
            gap[cut] = inside[cut] > 0 and photo[cut] <= GAP_MAX * inside[cut]
        for cut in np.flatnonzero(gap):
            pa, pb = prof[:cut], prof[cut:]
            waste = pa.max() * (pa > 0).sum() + pb.max() * (pb > 0).sum() - area
            if best_waste is None or waste < best_waste:
                # Cut where the scan looks most like empty lid nearby, rather
                # than along one photo's light border.
                near = range(max(0, cut - 6), min(n, cut + 7))
                frac = [(raw_frac[k], abs(k - cut), k) for k in near if inside[k] > 0]
                best, best_waste = (axis, min(frac)[2]), waste
    return best


def _line_photo(blob: np.ndarray, raw: np.ndarray, axis: int) -> np.ndarray:
    """Per line across the blob: share that looks like photo."""
    b = (blob if axis == 0 else blob.T) > 0
    r = (raw if axis == 0 else raw.T) > 0
    return (r & b).sum(axis=1) / np.maximum(b.sum(axis=1), 1)


def _crisp_gap(blob: np.ndarray, raw: np.ndarray, axis: int, pos: int) -> bool:
    """The gap at pos is short and both sides are photo right up to it."""
    frac = _line_photo(blob, raw, axis)
    n = len(frac)
    lo = hi = pos
    while lo > 0 and frac[lo - 1] <= GAP_MAX:
        lo -= 1
    while hi < n - 1 and frac[hi + 1] <= GAP_MAX:
        hi += 1
    if hi - lo > 12:  # wider than ~6 mm at 50 dpi: not two photos touching
        return False
    before = frac[max(0, lo - 3):lo]
    after = frac[hi + 1:hi + 4]
    return len(before) > 0 and len(after) > 0 and before.max() >= 0.9 and after.max() >= 0.9


def split_touching(solid: np.ndarray, raw: np.ndarray, min_px: float) -> np.ndarray:
    """Separate photos that ended up as one blob because they lay too close.

    A blob is cut along a line where the scan shows a real gap (almost no
    photo across it), if that leaves two well-filled rectangles.
    A torn corner has no gap, so it isn't mistaken for two photos."""
    out = solid.copy()
    for _ in range(6):  # each round cuts each odd-shaped blob once
        n, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=4)
        changed = False
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if min(w, h) < min_px:
                continue
            blob = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
            # Two photos of the same width lying end to end make an almost
            # perfect rectangle, so a well-filled blob may still be two; but
            # then the gap must be crisp, with photo right up to both sides
            # (a blank white back can show "gaps" inside itself).
            crisp_only = _fill(blob) >= 0.9
            cut = _best_cut(blob, raw[y:y + h, x:x + w], min_px)
            if cut is None:
                continue
            axis, pos = cut
            if crisp_only and not _crisp_gap(blob, raw[y:y + h, x:x + w], axis, pos):
                continue
            parts = (blob[:pos], blob[pos:]) if axis == 0 else (blob[:, :pos], blob[:, pos:])
            if min(_fill(p) for p in parts) < 0.8:
                continue
            if axis == 0:
                out[y + pos - 1:y + pos + 1, x:x + w] = 0
            else:
                out[y:y + h, x + pos - 1:x + pos + 1] = 0
            changed = True
        if not changed:
            break
    return out


def reading_order(regions: list[Region], dpi: float) -> list[Region]:
    """Sort top-to-bottom in rows, then left-to-right."""
    if not regions:
        return regions
    rs = sorted(regions, key=lambda r: r.cy)
    rows: list[list[Region]] = [[rs[0]]]
    for r in rs[1:]:
        row = rows[-1]
        row_cy = sum(x.cy for x in row) / len(row)
        row_h = max(x.height for x in row)
        if abs(r.cy - row_cy) < max(row_h, r.height) * 0.5:
            row.append(r)
        else:
            rows.append([r])
    return [r for row in rows for r in sorted(row, key=lambda x: x.cx)]


def extract(img: np.ndarray, region: Region) -> np.ndarray:
    """Cut out one photo and rotate it straight."""
    corners = np.array(region.corners, dtype=np.float32)
    w = int(round(region.width))
    h = int(round(region.height))
    H, W = img.shape[:2]
    if abs(region.angle) < 0.15:
        x0 = int(round(region.cx - w / 2))
        y0 = int(round(region.cy - h / 2))
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(W, x0 + w), min(H, y0 + h)
        return img[y0c:y1c, x0c:x1c].copy()
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(
        img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def draw_preview(img: np.ndarray, regions: list[Region], dpi: float, labels=None,
                 preview_dpi: float = 75) -> np.ndarray:
    """Small JPEG-able picture of the scan with numbered outlines."""
    s = preview_dpi / float(dpi)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    thick = max(2, int(preview_dpi / 25))
    for i, r in enumerate(regions):
        pts = (np.array(r.corners) * s).astype(np.int32)
        cv2.polylines(small, [pts], True, (0, 0, 255), thick)
        label = str(labels[i]) if labels else str(i + 1)
        org = (int(r.cx * s) - 20 * len(label), int(r.cy * s) + 20)
        cv2.putText(small, label, org, cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 8)
        cv2.putText(small, label, org, cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 3)
    return small
