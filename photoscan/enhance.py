"""Gentle automatic touch-up for cut-out photos.

Only ever writes copies (enhanced/...); the untouched photos and raw scans stay.

Fronts:  glints from textured paper -> dust/spot removal -> light noise reduction -> colour/levels fix
         (black & white prints get their yellow/green tint removed) ->
         a little more contrast -> light sharpening -> turn upright by faces.
Backs:   paper evened out to near white and writing darkened, so faded pencil
         and ink read better; turned so lines of writing run horizontally.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
BUSY_LIMIT = 8  # above this local variation a speck is treated as real detail
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass
class Options:
    glare: bool = True
    dust: bool = True
    denoise: bool = False  # off: makes soft photos look waxy (use --with denoise)
    color: bool = True
    contrast: bool = True
    sharpen: bool = True
    rotate: bool = True
    cast: bool = False  # off: colour prints keep their colours (use --with cast)
    strength: float = 1.0  # 0.5 = gentler, 1.5 = stronger


@dataclass
class Result:
    image: np.ndarray
    steps: list = field(default_factory=list)
    rotation: int = 0  # degrees clockwise applied
    monochrome: bool = False


def _px(dpi: float, mm: float) -> int:
    return max(1, int(round(dpi * mm / 25.4)))


# ---------------------------------------------------------------- dust ----

def remove_dust(img: np.ndarray, dpi: float, strength: float = 1.0) -> tuple[np.ndarray, int]:
    """Inpaint small isolated specks (dust, lint, white flecks). Returns (image, count)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = _px(dpi, 0.5) | 1  # specks up to ~0.5 mm
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    thr = 45 / max(strength, 0.1)
    mask = ((bright > thr) | (dark > thr)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    max_area = _px(dpi, 0.5) ** 2
    # How busy the picture is around each point, with the specks themselves
    # smoothed away. Specks on smooth areas (sky, walls, skin, paper) are dust;
    # in busy areas they are often real detail, like the light in an eye.
    smooth = cv2.medianBlur(gray, k if k <= 255 else 255)
    win = _px(dpi, 2.0) | 1
    mean = cv2.blur(smooth.astype(np.float32), (win, win))
    sq = cv2.blur(smooth.astype(np.float32) ** 2, (win, win))
    busy = np.sqrt(np.maximum(sq - mean * mean, 0))
    keep = np.zeros(n, np.uint8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        # Small and compact: real detail (eyes, lettering) tends to be larger or linear.
        if area > max_area or max(w, h) > 2 * k:
            continue
        cy, cx = y + h // 2, x + w // 2
        if busy[cy, cx] > BUSY_LIMIT:
            continue
        keep[i] = 255
    spots = keep[labels]
    count = int(np.count_nonzero(keep))
    if count == 0:
        return img, 0
    spots = cv2.dilate(spots, np.ones((3, 3), np.uint8))
    return cv2.inpaint(img, spots, 3, cv2.INPAINT_TELEA), count


# -------------------------------------------------------------- glare ----

def remove_glare(img: np.ndarray, dpi: float, strength: float = 1.0) -> np.ndarray:
    """Remove the tiny bright glints that textured (pearl, silk, 'dimpled')
    photo paper throws back at the scanner lamp.

    Glints are thinner than ~0.2 mm; a grey-level opening removes everything
    that bright and thin, while larger highlights such as the light in an eye
    survive. Only pixels that the opening made clearly darker are replaced."""
    k = max(3, int(round(dpi * 0.22 / 25.4)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, se)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    go = cv2.cvtColor(opened, cv2.COLOR_BGR2GRAY).astype(np.float32)
    w = np.clip((g - go - 6.0 / strength) / 14.0, 0, 1)
    w = cv2.dilate(w, np.ones((3, 3), np.uint8))  # cover each glint's soft edge too
    w = cv2.GaussianBlur(w, (0, 0), 0.8)[..., None]
    return (img * (1 - w) + opened * w).astype(np.uint8)


# ------------------------------------------------------------- colour ----

def is_monochrome(img: np.ndarray) -> bool:
    """True for black & white prints, even yellowed, toned or stained ones.

    In a black & white print any colour comes from toning or ageing, and it
    follows brightness (e.g. yellowish highlights, neutral shadows). So colour
    is compared only between pixels of similar brightness; a colour photo
    varies a lot there, a monochrome one hardly at all."""
    small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    l, a, b = lab.T
    bins = (l // 16).astype(int)
    ra, rb = np.zeros_like(a), np.zeros_like(b)
    for k in np.unique(bins):
        m = bins == k
        ra[m] = a[m] - np.median(a[m])
        rb[m] = b[m] - np.median(b[m])
    r = np.hypot(ra, rb)
    # A faded colour photo may be mostly beige, but some of it (a red carpet,
    # flowers) still differs clearly; stains and toning don't cover that much.
    if float(np.percentile(r, 75)) >= 5.0 or float((r > 12).mean()) >= 0.03:
        return False
    # Stains and toning shift colour in one direction (towards yellow, brown
    # or red). Even a faded colour print (soft Soviet-era colours) still
    # varies in more than one direction: sky blue next to red brick.
    mid = (l > 50) & (l < 210)
    if mid.sum() < 100:
        return True
    minor = float(np.sqrt(max(0.0, np.linalg.eigvalsh(np.cov(np.vstack([ra[mid], rb[mid]])))[0])))
    return minor < MONO_SPREAD


MONO_SPREAD = 1.7  # colour spread across the main direction; B&W prints stay below


def _stretch(ch: np.ndarray, lo_pct: float, hi_pct: float,
             lo_to: float = 6.0, hi_to: float = 250.0) -> np.ndarray:
    """Levels: map the darkest/lightest few pixels to near black/white.
    Stops short of pure black and white so highlights don't burn out."""
    lo, hi = np.percentile(ch, (lo_pct, hi_pct))
    if hi - lo < 10:
        return ch
    # Halve the distance to black rather than force it: a soft old print
    # whose darkest tone is a deep grey would look harsh with crushed blacks.
    lo_to = max(lo_to, float(lo) * 0.5)
    out = lo_to + (ch.astype(np.float32) - lo) * ((hi_to - lo_to) / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


MAX_DARKEN = 1.15  # strongest gamma used to darken a too-bright print


def fix_exposure(img: np.ndarray, lo: float = 0.35, hi: float = 0.68) -> np.ndarray:
    """Faded (washed-out) or very dark prints: bring the mid-tones back into a
    normal range with a gamma curve. Normal prints are left alone."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    med = float(np.median(l)) / 255.0
    if lo <= med <= hi or med <= 0.02 or med >= 0.98:
        return img
    target = hi if med > hi else lo
    # Brighten dark prints freely. Darken only a little when the print has
    # real shadows: then a bright median is a sunny scene, not a fault, and
    # darkening crushes the shadows (faces go dark and blotchy). A print with
    # hardly any shadow left (a quarter of it light grey) is washed out.
    washed_out = float(np.percentile(l, 25)) / 255.0 > 0.5
    gamma = float(np.clip(np.log(target) / np.log(med), 0.6,
                          1.4 if washed_out else MAX_DARKEN))
    t = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip((t ** gamma) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([cv2.LUT(l, lut), a, b]), cv2.COLOR_LAB2BGR)


def _tone_curve(l: np.ndarray, a: np.ndarray, b: np.ndarray):
    """Median colour (a, b) of a monochrome print at each brightness level."""
    small = lambda x: cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA).ravel()
    ls, as_, bs = small(l).astype(np.float32), small(a).astype(np.float32), small(b).astype(np.float32)
    ca, cb = np.full(256, 128.0, np.float32), np.full(256, 128.0, np.float32)
    centers, va, vb = [], [], []
    for lo in range(0, 256, 16):
        m = (ls >= lo) & (ls < lo + 16)
        if m.sum() > 50:
            centers.append(lo + 8)
            va.append(np.median(as_[m]))
            vb.append(np.median(bs[m]))
    if centers:
        x = np.arange(256)
        ca, cb = np.interp(x, centers, va), np.interp(x, centers, vb)
    return ca.astype(np.float32), cb.astype(np.float32)


def toning_strength(img: np.ndarray) -> float:
    """How strongly a monochrome print is toned (sepia, brown, red); in Lab units."""
    lab = cv2.cvtColor(cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
    l, a, b = [c.astype(np.float32).ravel() for c in cv2.split(lab)]
    mid = (l > 60) & (l < 200)
    if mid.sum() < 100:
        return 0.0
    return float(np.hypot(np.median(a[mid]) - 128, np.median(b[mid]) - 128))


TONED = 11.0  # above this a monochrome print is treated as deliberately toned


def fix_color(img: np.ndarray, strength: float = 1.0) -> tuple[np.ndarray, bool]:
    """Auto levels and colour.

    Black & white prints: a light yellowing becomes neutral grey; a real
    toning (sepia, brown, red) is kept but made even, so stains disappear.
    Colour prints: colours are kept as printed; only the brightness range
    is stretched."""
    if is_monochrome(img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        tone = toning_strength(img)
        l2 = _stretch(l, 0.3, 99.9)
        if tone >= TONED:
            ca, cb = _tone_curve(l, a, b)
            # Colour follows the original brightness, so the tone stays the same.
            a2 = cv2.LUT(l, np.clip(ca, 0, 255).astype(np.uint8))
            b2 = cv2.LUT(l, np.clip(cb, 0, 255).astype(np.uint8))
        else:
            a2 = np.full_like(a, 128)
            b2 = np.full_like(b, 128)
        out = cv2.cvtColor(cv2.merge([l2, a2, b2]), cv2.COLOR_LAB2BGR)
        return fix_exposure(out), True

    # Colour prints keep their colours as printed: the warm, soft look of
    # old (often Soviet-era) colour paper is part of the photo. Only the
    # brightness range is stretched.
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    w = min(1.0, strength)
    l2 = cv2.addWeighted(_stretch(l, 0.3, 99.9), w, l, 1 - w, 0)
    out = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
    return fix_exposure(out), False


def reduce_cast(img: np.ndarray, amount: float = 0.5) -> np.ndarray:
    """Take part of an overall colour cast out of a colour print (e.g. the
    red of a print whose blue-green dye has faded). The lightest and darkest
    parts are moved part of the way to neutral; amount 1.0 = fully neutral."""
    f = img.astype(np.float32)
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hi_t, lo_t = np.percentile(lum, (98.5, 1.0))
    white = np.median(f[lum >= hi_t], axis=0)
    black = np.median(f[lum <= lo_t], axis=0)
    amount = float(np.clip(amount, 0.0, 1.0))
    target_w = white * (1 - amount) + white.mean() * amount
    target_b = black * (1 - amount) + black.mean() * amount
    scale = (target_w - target_b) / np.maximum(white - black, 10)
    return np.clip((f - black) * scale + target_b, 0, 255).astype(np.uint8)


def denoise(img: np.ndarray, dpi: float, strength: float = 1.0) -> np.ndarray:
    """Light grain reduction; also tones down the dimpled texture of silk-finish paper."""
    h = 5.0 * strength
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


def global_contrast(img: np.ndarray, amount: float = 0.08) -> np.ndarray:
    """A little more contrast in the mid-tones (gentle S-curve).

    Black and white stay where they are, so nothing burns out. (Local contrast
    methods like CLAHE make paper texture and grain stand out.)"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    t = np.arange(256, dtype=np.float32) / 255.0
    k = min(0.9, amount * 3)
    curve = t - k * np.sin(2 * np.pi * t) / (2 * np.pi)
    lut = np.clip(curve * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([cv2.LUT(l, lut), a, b]), cv2.COLOR_LAB2BGR)


def flatten_paper(img: np.ndarray, dpi: float, strength: float = 1.0) -> np.ndarray:
    """For backs: even out the paper (stains, yellowing) to near white and
    darken the writing, keeping the ink's colour."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    k = _px(dpi, 2.0) | 1  # wider than a pen stroke
    bg = cv2.morphologyEx(l, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k)
    flat = l.astype(np.float32) / np.maximum(bg.astype(np.float32), 1) * 245
    flat = 255 - (255 - flat) * (1 + 0.6 * strength)
    l = np.clip(flat, 0, 255).astype(np.uint8)
    # Take the yellow/brown tint out of the paper but keep the ink's colour:
    # the lighter a pixel, the more of its colour is removed.
    keep = np.clip((235.0 - flat) / 60.0, 0.15, 1.0)
    a = (128 + (a.astype(np.float32) - 128) * keep).astype(np.uint8)
    b = (128 + (b.astype(np.float32) - 128) * keep).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def sharpen(img: np.ndarray, dpi: float, amount: float = 0.6) -> np.ndarray:
    # A wide radius sharpens features without picking out paper texture and grain.
    sigma = max(0.8, 2.4 * dpi / 600.0)
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


# ------------------------------------------------------------- rotate ----

def rotate(img: np.ndarray, degrees_cw: int) -> np.ndarray:
    return {
        0: lambda x: x,
        90: lambda x: cv2.rotate(x, cv2.ROTATE_90_CLOCKWISE),
        180: lambda x: cv2.rotate(x, cv2.ROTATE_180),
        270: lambda x: cv2.rotate(x, cv2.ROTATE_90_COUNTERCLOCKWISE),
    }[degrees_cw % 360](img)


class FaceDetector:
    """OpenCV YuNet face detector; the model (~230 KB) is downloaded once."""

    _instance = None
    _failed = False

    def __init__(self, model: Path):
        self.det = cv2.FaceDetectorYN.create(str(model), "", (320, 320), 0.8, 0.3, 50)

    @classmethod
    def get(cls, log=print):
        if cls._instance is not None or cls._failed:
            return cls._instance
        model = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
        try:
            if not model.exists() or model.stat().st_size < 100_000:
                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                log("  downloading face detection model (one time) ...")
                tmp = model.with_suffix(".part")
                urllib.request.urlretrieve(YUNET_URL, tmp)
                if tmp.stat().st_size < 100_000:
                    raise IOError("download incomplete")
                tmp.replace(model)
            cls._instance = cls(model)
        except Exception as e:
            log(f"  note: face detection unavailable ({e}); photos won't be auto-rotated")
            cls._failed = True
        return cls._instance

    def detect(self, img: np.ndarray, max_side: int = 800) -> np.ndarray:
        """YuNet rows (box, 5 landmarks, score) in `img` pixels; looks at a copy
        shrunk to `max_side` (larger finds smaller faces but is slower)."""
        h, w = img.shape[:2]
        s = min(1.0, max_side / max(h, w))
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, found = self.det.detect(small)
        if found is None:
            return np.zeros((0, 15), np.float32)
        found = found.copy()
        found[:, :14] /= s
        return found

    def faces(self, img: np.ndarray) -> list[float]:
        """Scores of upright faces found (eyes above mouth)."""
        scores = []
        for f in self.detect(img):
            eye_y = (f[5] + f[7]) / 2
            mouth_y = (f[11] + f[13]) / 2
            if eye_y < mouth_y:
                scores.append(float(f[14]))
        return scores


def upright_by_faces(img: np.ndarray, detector) -> int:
    """Clockwise rotation (0/90/180/270) that makes faces upright; 0 if unsure."""
    if detector is None:
        return 0
    totals = {}
    for deg in (0, 90, 180, 270):
        sc = detector.faces(rotate(img, deg))
        totals[deg] = (len(sc), sum(sc))
    best = max(totals, key=lambda d: (totals[d][1], -d))
    n0, s0 = totals[0]
    nb, sb = totals[best]
    if best == 0 or nb == 0:
        return 0
    # Only turn when clearly better than as-is.
    if n0 == 0 or (nb >= n0 + 1 and sb > 1.5 * s0):
        return best
    return 0


def text_lines_vertical(img: np.ndarray) -> bool:
    """True if handwriting on a back runs top-to-bottom (photo lies sideways)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = 600.0 / max(gray.shape)
    gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 25, 15)
    m = max(5, int(0.05 * min(ink.shape)))
    ink = ink[m:-m, m:-m]  # ignore the photo's edge
    if ink.mean() < 255 * 0.004:
        return False  # (almost) nothing written
    # Smear ink along each direction; written lines join up along their own direction.
    horiz = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, 15), np.uint8))
    vert = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((15, 1), np.uint8))
    rows_var = np.var(horiz.mean(axis=1))
    cols_var = np.var(vert.mean(axis=0))
    return cols_var > 1.6 * rows_var


# --------------------------------------------------------------- main ----

def enhance_front(img: np.ndarray, dpi: float, opt: Options = Options(), detector=None) -> Result:
    r = Result(img)
    s = opt.strength
    if opt.glare:
        r.image = remove_glare(r.image, dpi, s)
        r.steps.append("glare")
    if opt.dust:
        r.image, n = remove_dust(r.image, dpi, s)
        r.steps.append(f"dust:{n}")
    if opt.denoise:
        r.image = denoise(r.image, dpi, s)
        r.steps.append("denoise")
    if opt.color:
        toned = toning_strength(r.image) >= TONED
        r.image, r.monochrome = fix_color(r.image, s)
        r.steps.append(("bw-toned" if toned else "bw-neutral") if r.monochrome else "color")
    if opt.cast and not r.monochrome:
        r.image = reduce_cast(r.image, 0.5 * s)
        r.steps.append("cast")
    if opt.contrast:
        r.image = global_contrast(r.image, 0.05 * s)
        r.steps.append("contrast")
    if opt.sharpen:
        r.image = sharpen(r.image, dpi, 0.25 * s)
        r.steps.append("sharpen")
    if opt.rotate and detector is not None:
        r.rotation = upright_by_faces(r.image, detector)
        if r.rotation:
            r.image = rotate(r.image, r.rotation)
            r.steps.append(f"rotate:{r.rotation}")
    return r


def enhance_back(img: np.ndarray, dpi: float, opt: Options = Options()) -> Result:
    r = Result(img)
    if opt.dust:
        r.image, n = remove_dust(r.image, dpi, opt.strength)
        r.steps.append(f"dust:{n}")
    if opt.contrast or opt.color:
        r.image = flatten_paper(r.image, dpi, opt.strength)
        r.steps.append("contrast")
    if opt.sharpen:
        r.image = sharpen(r.image, dpi, 0.25 * opt.strength)
        r.steps.append("sharpen")
    if opt.rotate and text_lines_vertical(r.image):
        # Which way the writing runs can't be told without reading it. On the
        # family's photos it usually runs bottom-to-top, so turn anticlockwise.
        r.rotation = 270
        r.image = rotate(r.image, 270)
        r.steps.append("rotate:270")
    return r
