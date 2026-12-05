"""Tests for the automatic touch-up (no scanner or face model needed)."""
from __future__ import annotations

import cv2
import numpy as np

from photoscan import enhance as enh

DPI = 300


def _photo(seed=1, w=900, h=600):
    rng = np.random.default_rng(seed)
    small = rng.integers(30, 220, size=(5, 5, 3), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def test_dust_specks_are_removed():
    img = np.full((600, 900, 3), 128, np.uint8)
    rng = np.random.default_rng(0)
    pts = [(int(x), int(y)) for x, y in zip(rng.integers(20, 880, 40), rng.integers(20, 580, 40))]
    dirty = img.copy()
    for i, p in enumerate(pts):
        cv2.circle(dirty, p, 1, (250, 250, 250) if i % 2 else (10, 10, 10), -1)
    clean, n = enh.remove_dust(dirty, DPI)
    assert n >= 35
    assert np.abs(clean.astype(int) - img).max() < 40


def test_dust_keeps_large_detail():
    img = np.full((600, 900, 3), 128, np.uint8)
    cv2.circle(img, (450, 300), 40, (20, 20, 20), -1)  # an eye-sized/bigger dark area
    cv2.line(img, (100, 100), (800, 120), (240, 240, 240), 2)  # a long thin line
    out, _ = enh.remove_dust(img, DPI)
    assert out[300, 450, 0] < 40 and out[110, 450, 0] > 200


def test_bw_print_loses_yellow_tint():
    gray = cv2.cvtColor(_photo(), cv2.COLOR_BGR2GRAY)
    tinted = cv2.merge([(gray * 0.93).astype(np.uint8), (gray * 0.97).astype(np.uint8), gray])
    assert enh.is_monochrome(tinted) and enh.toning_strength(tinted) < enh.TONED
    out, mono = enh.fix_color(tinted)
    assert mono
    b, g, r = cv2.split(out.astype(int))
    assert np.abs(b - r).max() <= 1


def test_brown_toned_print_keeps_its_tone():
    gray = cv2.cvtColor(_photo(), cv2.COLOR_BGR2GRAY).astype(np.float32)
    toned = cv2.merge([gray * 0.70, gray * 0.85, gray]).astype(np.uint8)  # sepia/brown
    assert enh.is_monochrome(toned) and enh.toning_strength(toned) >= enh.TONED
    out, mono = enh.fix_color(toned)
    assert mono
    assert enh.toning_strength(out) > 0.6 * enh.toning_strength(toned)


def test_color_photo_keeps_its_colours():
    img = _photo(3)
    warm = np.clip(img.astype(int) * [0.7, 0.85, 1.0] + [0, 10, 40], 0, 255).astype(np.uint8)
    assert not enh.is_monochrome(warm)
    out, mono = enh.fix_color(warm)
    assert not mono
    def ab(x):
        lab = cv2.cvtColor(x, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
        return lab[:, 1:].mean(0)
    assert np.abs(ab(out) - ab(warm)).max() < 2


def test_front_pipeline_runs_and_keeps_size():
    img = _photo(5, 1200, 800)
    res = enh.enhance_front(img, DPI, enh.Options())
    assert res.image.shape == img.shape and res.rotation == 0
    assert "sharpen" in res.steps and "denoise" not in res.steps
    res = enh.enhance_front(img, DPI, enh.Options(denoise=True))
    assert "denoise" in res.steps


class FakeDetector:
    """Pretends faces are only found when the image is wider than tall."""
    def faces(self, img):
        return [0.9, 0.9] if img.shape[1] > img.shape[0] else []


def test_upright_by_faces():
    tall = np.zeros((900, 600, 3), np.uint8)
    assert enh.upright_by_faces(tall, FakeDetector()) == 90
    wide = np.zeros((600, 900, 3), np.uint8)
    assert enh.upright_by_faces(wide, FakeDetector()) == 0
    assert enh.upright_by_faces(tall, None) == 0


def _handwriting(w=900, h=600):
    img = np.full((h, w, 3), (215, 225, 230), np.uint8)
    rng = np.random.default_rng(2)
    for y in range(100, h - 100, 60):
        x = 80
        while x < w - 150:
            ww = int(rng.integers(30, 90))
            cv2.putText(img, "abc"[: max(1, ww // 30)], (x, y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
                        1.2, (90, 70, 50), 2)
            x += ww + 25
    return img


def test_back_text_direction():
    back = _handwriting()
    assert not enh.text_lines_vertical(back)
    assert enh.text_lines_vertical(cv2.rotate(back, cv2.ROTATE_90_CLOCKWISE))
    blank = np.full((600, 900, 3), 225, np.uint8)
    assert not enh.text_lines_vertical(blank)
    res = enh.enhance_back(cv2.rotate(back, cv2.ROTATE_90_CLOCKWISE), DPI)
    assert res.rotation == 270 and res.image.shape[1] > res.image.shape[0]


def test_dust_removal_keeps_light_in_the_eyes():
    img = np.full((600, 900, 3), 200, np.uint8)
    cv2.circle(img, (450, 300), 25, (60, 60, 60), -1)  # iris
    cv2.circle(img, (450, 300), 10, (15, 15, 15), -1)  # pupil
    cv2.circle(img, (455, 295), 2, (250, 250, 250), -1)  # catchlight
    out, _ = enh.remove_dust(img, DPI)
    assert out[295, 455, 0] > 200


def test_back_paper_is_evened_out():
    back = _handwriting()
    back[:, :450] = (back[:, :450].astype(int) - 25).clip(0, 255).astype(np.uint8)  # stain
    out = enh.flatten_paper(back, DPI)
    paper = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)[20:60]
    assert abs(int(paper[:, :400].mean()) - int(paper[:, 500:].mean())) < 6


def test_glare_glints_removed_eye_light_kept():
    dpi = 600
    img = np.full((400, 400, 3), 90, np.uint8)
    rng = np.random.default_rng(1)
    for _ in range(300):  # thin bright glints
        x, y = (int(v) for v in rng.integers(10, 390, 2))
        cv2.line(img, (x, y), (x + 4, y + 1), (230, 230, 230), 1)
    cv2.circle(img, (200, 200), 4, (250, 250, 250), -1)  # catchlight, ~0.3 mm
    out = enh.remove_glare(img, dpi)
    mask = np.ones(img.shape[:2], bool)
    cv2.circle(mask.view(np.uint8), (200, 200), 8, 0, -1)
    assert (img[mask][:, 0] > 150).sum() > 500
    assert (out[mask][:, 0] > 150).sum() < 50
    assert out[200, 200, 0] > 200


def test_faded_print_mid_tones_darkened_normal_left_alone():
    t = np.linspace(0, 1, 900, dtype=np.float32)
    faded = np.tile((60 + 190 * t ** 0.3)[None, :, None], (300, 1, 3)).astype(np.uint8)
    out = enh.fix_exposure(faded)
    assert np.median(out) < np.median(faded) - 10
    assert out.max() >= faded.max() - 6  # whites stay white
    normal = np.tile((255 * t)[None, :, None], (300, 1, 3)).astype(np.uint8)
    assert np.array_equal(enh.fix_exposure(normal), normal)


def test_back_paper_tint_removed_ink_colour_kept():
    back = _handwriting()  # yellowish paper, brown-blue ink
    out = enh.flatten_paper(back, DPI)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(int)
    paper = lab[20:60, 20:200]
    assert np.abs(paper[..., 1:] - 128).mean() < 3


def test_sunny_print_with_real_shadows_only_darkened_a_little():
    # Bright scene (median light) but a third of it is dark: not washed out.
    t = np.linspace(0, 1, 900, dtype=np.float32)
    sunny = np.tile(np.where(t < 0.3, 40 + 100 * t, 200 + 40 * t)[None, :, None], (300, 1, 3)).astype(np.uint8)
    out = enh.fix_exposure(sunny)
    dark = sunny[:, :200]
    assert np.median(out[:, :200]) > np.median(dark) * 0.75  # shadows not crushed (was ~0.3)


def test_cast_reduced_only_when_asked():
    img = _photo(3)
    red = np.clip(img.astype(int) * [0.75, 0.85, 1.0] + [0, 0, 30], 0, 255).astype(np.uint8)
    def bias(x):
        m = x.reshape(-1, 3).mean(0)
        return m[2] - m[0]
    assert bias(enh.reduce_cast(red, 0.5)) < bias(red) * 0.8
    res = enh.enhance_front(red, DPI, enh.Options(rotate=False))
    assert "cast" not in res.steps
    res = enh.enhance_front(red, DPI, enh.Options(rotate=False, cast=True))
    assert "cast" in res.steps
