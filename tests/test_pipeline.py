"""Offline tests on synthetic scans (no scanner needed). Run: python -m pytest tests"""
from __future__ import annotations

import csv
import json
import math

import cv2
import numpy as np
import pytest

from photoscan.archive import Archive
from photoscan.detect import extract, find_photos
from photoscan.pairing import pair
from photoscan.pipeline import Side, detect_side, plan_pairs, save_batch

BED_W, BED_H = 8.5, 11.7
# (cx, cy, w, h, angle) in inches / degrees
LAYOUT = [
    (2.2, 2.6, 3.5, 2.5, 3.0),
    (6.3, 2.8, 2.5, 3.5, -4.0),
    (2.3, 7.5, 3.5, 5.0, 1.5),
    (6.2, 8.0, 3.0, 4.2, -0.0),
]


def _photo(w_px, h_px, seed, white_border=True, back=False):
    rng = np.random.default_rng(seed)
    if back:
        img = np.full((h_px, w_px, 3), (215, 225, 230), np.uint8)  # yellowed paper
        for y in range(h_px // 6, h_px - h_px // 6, max(8, h_px // 12)):
            cv2.line(img, (w_px // 8, y), (int(w_px * rng.uniform(0.4, 0.85)), y), (90, 60, 40), 2)
        return img
    small = rng.integers(40, 200, size=(6, 6, 3), dtype=np.uint8)
    img = cv2.resize(small, (w_px, h_px), interpolation=cv2.INTER_CUBIC)
    if white_border:
        b = max(3, w_px // 20)
        img[:b], img[-b:], img[:, :b], img[:, -b:] = 235, 235, 235, 235
    return img


def make_scan(dpi, bg, back=False, jitter=0.0, mode="inplace", seed=0):
    rng = np.random.default_rng(seed + 100)
    W, H = int(BED_W * dpi), int(BED_H * dpi)
    scan = np.full((H, W, 3), bg, np.uint8)
    scan = np.clip(scan.astype(np.int16) + rng.integers(-4, 5, scan.shape), 0, 255).astype(np.uint8)
    for k, (cx, cy, w, h, ang) in enumerate(LAYOUT):
        if back:
            cx += rng.uniform(-jitter, jitter)
            cy += rng.uniform(-jitter, jitter)
            ang = -ang + rng.uniform(-2, 2)
            if mode == "mirror":
                cx = BED_W - cx
        pw, ph = int(w * dpi), int(h * dpi)
        ph_img = _photo(pw, ph, seed=k, back=back)
        src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
        dst = cv2.boxPoints(((cx * dpi, cy * dpi), (pw, ph), ang)).astype(np.float32)
        # boxPoints order differs by version: map via our own ordering instead
        from photoscan.detect import _order_corners

        dst, _ = _order_corners(dst)
        m = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        warped = cv2.warpPerspective(ph_img, m, (W, H))
        mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), m, (W, H))
        scan[mask > 128] = warped[mask > 128]
    # a bit of dust
    for _ in range(30):
        x, y = rng.integers(0, W), rng.integers(0, H)
        cv2.circle(scan, (int(x), int(y)), 1, (60, 60, 60) if bg[0] > 128 else (200, 200, 200), -1)
    return scan


@pytest.mark.parametrize("bg", [(15, 15, 15), (245, 245, 245)], ids=["black", "white-lid"])
def test_detect_count_and_angle(bg):
    dpi = 100
    scan = make_scan(dpi, bg)
    regions = find_photos(scan, dpi)
    assert len(regions) == 4
    expected = sorted(LAYOUT, key=lambda t: (round(t[1] / 3), t[0]))
    for r, (cx, cy, w, h, ang) in zip(regions, expected):
        assert abs(r.cx / dpi - cx) < 0.1 and abs(r.cy / dpi - cy) < 0.1
        # On a white lid a white photo border can be lost; a black sheet avoids that.
        tol = 0.15 if bg[0] < 128 else 0.35
        assert abs(sorted((r.width, r.height))[0] / dpi - min(w, h)) < tol
        assert abs(r.angle - ang) < 1.0 or abs(abs(r.angle - ang) - 90) < 1.0
        crop = extract(scan, r)
        assert crop.shape[0] > 0 and crop.shape[1] > 0


@pytest.mark.parametrize("mode", ["inplace", "mirror"])
def test_pairing(mode):
    fdpi, bdpi = 100, 75
    front = find_photos(make_scan(fdpi, (15, 15, 15)), fdpi)
    back = find_photos(make_scan(bdpi, (15, 15, 15), back=True, jitter=0.3, mode=mode), bdpi)
    assert len(front) == len(back) == 4
    pairs = pair(front, fdpi, back, bdpi, BED_W, mode)
    for fi, bi, cost in pairs:
        assert fi is not None and bi is not None
        f, b = front[fi].in_inches(fdpi), back[bi].in_inches(bdpi)
        bx = BED_W - b["cx"] if mode == "mirror" else b["cx"]
        assert math.hypot(f["cx"] - bx, f["cy"] - b["cy"]) < 0.6


def test_missing_back_is_reported():
    dpi = 80
    front = find_photos(make_scan(dpi, (15, 15, 15)), dpi)
    back = find_photos(make_scan(dpi, (15, 15, 15), back=True), dpi)[:3]
    pairs = pair(front, dpi, back, dpi, BED_W)
    assert sum(1 for f, b, _ in pairs if b is None) == 1
    assert len(pairs) == 4


def test_save_batch(tmp_path):
    fdpi, bdpi = 100, 75
    arch = Archive(tmp_path / "archive")
    for batch in (1, 2):
        front = detect_side(make_scan(fdpi, (15, 15, 15), seed=batch), fdpi)
        back = detect_side(make_scan(bdpi, (15, 15, 15), back=True, jitter=0.2, seed=batch), bdpi)
        pairs = plan_pairs(front, back, BED_W, "inplace")
        rows = save_batch(arch, front, back, pairs, BED_W, "inplace", log=lambda *a: None)
        assert [r["status"] for r in rows] == ["ok"] * 4
    files = sorted(p.name for p in (tmp_path / "archive" / "photos").iterdir())
    assert files[0] == "0001_back.jpg" and files[-1] == "0008_front.jpg" and len(files) == 16
    with open(tmp_path / "archive" / "manifest.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [r["id"] for r in rows] == [f"{i:04d}" for i in range(1, 9)]
    info = json.loads((tmp_path / "archive" / "raw" / "batch_0002" / "batch.json").read_text("utf-8"))
    assert info["photos"][0]["id"] == "0005"
    # state survives a restart
    assert Archive(tmp_path / "archive").next_photo == 9


def test_fronts_only_batch(tmp_path):
    dpi = 100
    arch = Archive(tmp_path / "archive")
    front = detect_side(make_scan(dpi, (15, 15, 15)), dpi)
    rows = save_batch(arch, front, None, plan_pairs(front, None, BED_W, "inplace"),
                      BED_W, "inplace", log=lambda *a: None)
    assert [r["status"] for r in rows] == ["front only"] * 4
    assert {r["batch_type"] for r in rows} == {"fronts only"}
    assert not list((tmp_path / "archive" / "photos").glob("*_back.jpg"))
    info = json.loads((tmp_path / "archive" / "raw" / "batch_0001" / "batch.json").read_text("utf-8"))
    assert info["batch_type"] == "fronts only" and info["back"] is None


def test_save_batch_makes_enhanced_copies(tmp_path):
    from photoscan.enhance import Options
    from photoscan.pipeline import enhance_archive

    fdpi, bdpi = 100, 75
    arch = Archive(tmp_path / "archive")
    front = detect_side(make_scan(fdpi, (15, 15, 15)), fdpi)
    back = detect_side(make_scan(bdpi, (15, 15, 15), back=True, jitter=0.2), bdpi)
    opt = Options(rotate=False)
    save_batch(arch, front, back, plan_pairs(front, back, BED_W, "inplace"), BED_W, "inplace",
               log=lambda *a: None, enhance=opt)
    enhanced = sorted(p.name for p in arch.enhanced.iterdir())
    assert len(enhanced) == 8 and enhanced[0] == "0001_back.jpg"
    info = json.loads((arch.batch_dir(1) / "batch.json").read_text("utf-8"))
    assert "contrast" in info["photos"][0]["front_enhance"]["steps"]
    # redo only photo 2
    assert enhance_archive(arch, opt, force=True, only={"0002"}, log=lambda *a: None) == 2


def test_faint_backs_on_white_lid_are_found_using_fronts():
    from photoscan.pipeline import detect_backs

    dpi = 100
    front = detect_side(make_scan(dpi, (15, 15, 15)), dpi)
    # Backs: nearly white paper on a white lid, writing only in the lower half.
    W, H = int(BED_W * dpi), int(11.7 * dpi)
    scan = np.full((H, W, 3), 243, np.uint8)
    for r in front.regions:
        cv2.fillPoly(scan, [np.array(r.corners, np.int32)], (234, 238, 240))
        x, y = int(r.cx - r.width / 3), int(r.cy + r.height / 8)
        for k in range(3):
            cv2.line(scan, (x, y + 25 * k), (x + int(r.width / 2), y + 25 * k), (150, 90, 60), 2)
    back = detect_backs(front, scan, dpi, BED_W, "inplace")
    pairs = plan_pairs(front, back, BED_W, "inplace")
    assert all(f is not None and b is not None for f, b, _ in pairs)
    for fi, bi, _ in pairs:
        fw = sorted((front.regions[fi].width, front.regions[fi].height))
        bw = sorted((back.regions[bi].width, back.regions[bi].height))
        assert abs(fw[1] - bw[1]) / dpi < 0.3


def test_front_with_faint_border_found_using_backs():
    from photoscan.pipeline import refine_fronts

    dpi = 100
    back = detect_side(make_scan(dpi, (15, 15, 15), back=True), dpi)
    # Fronts: a dark picture with a wide border almost the colour of the lid.
    W, H = int(BED_W * dpi), int(11.7 * dpi)
    scan = np.full((H, W, 3), 243, np.uint8)
    for r in back.regions:
        cv2.fillPoly(scan, [np.array(r.corners, np.int32)], (237, 239, 240))
        x0, y0 = int(r.cx - r.width / 2 + 20), int(r.cy - r.height / 2 + 20)
        cv2.rectangle(scan, (x0, y0), (x0 + int(r.width) - 40, y0 + int(r.height * 0.6)),
                      (60, 60, 60), -1)
    front = Side(scan, dpi, find_photos(scan, dpi, sensitivity=1.0))
    assert any(abs(sorted((f.width, f.height))[1] - sorted((b.width, b.height))[1]) > 30
               for f, b in zip(front.regions, back.regions))  # borders lost at first
    better = refine_fronts(front, back, BED_W, "inplace")
    for fi, bi, _ in plan_pairs(better, back, BED_W, "inplace"):
        f, b = better.regions[fi], back.regions[bi]
        assert abs(sorted((f.width, f.height))[1] - sorted((b.width, b.height))[1]) / dpi < 0.3


def test_redo_batch_keeps_numbers_and_notes(tmp_path):
    from photoscan.enhance import Options
    from photoscan.pipeline import redo_batch

    fdpi, bdpi = 100, 75
    arch = Archive(tmp_path / "archive")
    for seed in (1, 2):
        front = detect_side(make_scan(fdpi, (15, 15, 15), seed=seed), fdpi)
        back = detect_side(make_scan(bdpi, (15, 15, 15), back=True, seed=seed), bdpi)
        save_batch(arch, front, back, plan_pairs(front, back, BED_W, "inplace"), BED_W,
                   "inplace", log=lambda *a: None)
    # someone types a year into the manifest
    text = arch.manifest.read_text("utf-8-sig").splitlines()
    text[6] = text[6].replace(",,", ",1972,", 1) if text[6].endswith(",,") else text[6]
    arch.manifest.write_text("\n".join(text) + "\n", encoding="utf-8-sig")
    rows = redo_batch(arch, 2, enhance=Options(rotate=False), log=lambda *a: None)
    assert [r["id"] for r in rows] == ["0005", "0006", "0007", "0008"]
    with open(arch.manifest, encoding="utf-8-sig") as f:
        man = list(csv.DictReader(f))
    assert [r["id"] for r in man] == [f"{i:04d}" for i in range(1, 9)]
    assert man[5]["year"] == "1972"
    assert Archive(tmp_path / "archive").next_photo == 9
    assert (arch.enhanced / "0005_front.jpg").exists()


def test_photos_lying_too_close_are_split_but_torn_photo_is_not():
    dpi = 100
    scan = np.full((1170, 850, 3), 243, np.uint8)
    rng = np.random.default_rng(5)
    def photo(x0, y0, w, h):
        tex = cv2.resize(rng.integers(40, 200, (6, 6, 3), dtype=np.uint8), (w, h),
                         interpolation=cv2.INTER_CUBIC)
        scan[y0:y0 + h, x0:x0 + w] = tex
    photo(200, 50, 450, 650)   # tall photo
    photo(100, 712, 650, 420)  # wide photo just 3 mm below it
    regions = find_photos(scan, dpi)
    sizes = sorted((r.width / dpi, r.height / dpi) for r in regions)
    assert len(sizes) == 2
    for got, want in zip(sizes, [(4.5, 6.5), (6.5, 4.2)]):
        assert abs(got[0] - want[0]) < 0.15 and abs(got[1] - want[1]) < 0.15

    torn = np.full((1170, 850, 3), 243, np.uint8)
    scan = torn
    photo(150, 200, 550, 700)
    scan[650:900, 550:700] = 243  # a corner torn off
    regions = find_photos(scan, dpi)
    assert len(regions) == 1


def test_redo_gives_extra_photo_a_new_number(tmp_path):
    from photoscan.pipeline import redo_batch

    dpi = 100
    arch = Archive(tmp_path / "archive")
    scan = make_scan(dpi, (15, 15, 15))
    front = detect_side(scan, dpi)
    # pretend the first save only found 3 of the 4 photos
    pairs = plan_pairs(front, None, BED_W, "inplace")[:3]
    save_batch(arch, front, None, pairs, BED_W, "inplace", log=lambda *a: None)
    front2 = detect_side(make_scan(dpi, (15, 15, 15), seed=7), dpi)
    save_batch(arch, front2, None, plan_pairs(front2, None, BED_W, "inplace"), BED_W,
               "inplace", log=lambda *a: None)  # batch 2: photos 0004-0007
    rows = redo_batch(arch, 1, log=lambda *a: None)
    assert [r["id"] for r in rows] == ["0001", "0002", "0003", "0008"]
    assert Archive(tmp_path / "archive").next_photo == 9
    with open(arch.manifest, encoding="utf-8-sig") as f:
        assert [r["id"] for r in csv.DictReader(f)][-1] == "0008"


def test_redo_with_fewer_photos_drops_leftover_numbers(tmp_path):
    from photoscan.pipeline import redo_batch

    dpi = 100
    arch = Archive(tmp_path / "archive")
    scan = make_scan(dpi, (15, 15, 15))
    front = detect_side(scan, dpi)
    pairs = plan_pairs(front, None, BED_W, "inplace")
    # pretend the first save cut one photo into two: same photo saved twice
    save_batch(arch, front, None, pairs + pairs[:1], BED_W, "inplace", log=lambda *a: None)
    assert Archive(tmp_path / "archive").next_photo == 6
    with pytest.raises(ValueError):
        redo_batch(arch, 1, log=lambda *a: None)
    rows = redo_batch(arch, 1, log=lambda *a: None, allow_fewer=True)
    assert [r["id"] for r in rows] == ["0001", "0002", "0003", "0004"]
    arch2 = Archive(tmp_path / "archive")
    assert arch2.next_photo == 5  # 0005 is given out again
    with open(arch.manifest, encoding="utf-8-sig") as f:
        assert [r["id"] for r in csv.DictReader(f)] == ["0001", "0002", "0003", "0004"]
    assert not (arch.photos / "0005_front.jpg").exists()
