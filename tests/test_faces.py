import csv

import numpy as np

from photoscan.faces import Face, FaceFolder, face_box, find_faces


class FakeDetector:
    """Returns YuNet-shaped rows: box, right eye, left eye, nose, mouth corners, score."""

    def __init__(self, rows):
        self.rows = np.array(rows, np.float32).reshape(-1, 15)

    def detect(self, img, max_side=800):
        return self.rows


def row(x, y, w, h, score=0.9, upside_down=False):
    eye, mouth = (y + 0.7 * h, y + 0.3 * h) if upside_down else (y + 0.3 * h, y + 0.7 * h)
    return [x, y, w, h, x + 0.3 * w, eye, x + 0.7 * w, eye, x + 0.5 * w, y + 0.5 * h,
            x + 0.35 * w, mouth, x + 0.65 * w, mouth, score]


def test_find_faces_keeps_upright_big_enough_left_to_right():
    det = FakeDetector([row(500, 100, 100, 120), row(100, 100, 100, 120),
                        row(300, 100, 40, 50), row(700, 100, 100, 120, upside_down=True)])
    faces = find_faces(np.zeros((800, 1000, 3), np.uint8), det, min_px=80)
    assert [f.x for f in faces] == [100, 500]


def test_face_box_is_square_with_margin_and_clipped():
    f = Face(400, 400, 100, 120, 0.9)
    x0, y0, x1, y1 = face_box(f, (1000, 1000, 3), margin=0.5)
    assert x1 - x0 == y1 - y0 == 240
    assert y0 < 400 - 60  # more room above the face for the hair
    edge = face_box(Face(0, 0, 100, 120, 0.9), (1000, 1000, 3), margin=0.5)
    assert edge[0] == 0 and edge[1] == 0


def test_face_folder_numbers_continue_and_csv_appends(tmp_path):
    img = np.full((600, 600, 3), 128, np.uint8)
    faces = [Face(100, 100, 100, 100, 0.9), Face(350, 100, 100, 100, 0.8)]
    saved = FaceFolder(tmp_path).save(img, faces, 0.6, 600, "a.jpg", "")
    assert [n for n, _ in saved] == ["0001.jpg", "0002.jpg"]
    saved = FaceFolder(tmp_path).save(img, faces[:1], 0.6, 600, "b.jpg", "2")
    assert [n for n, _ in saved] == ["0003.jpg"]
    with open(tmp_path / "faces.csv", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    assert [(r["file"], r["source"], r["face"]) for r in rows] == [
        ("0001.jpg", "a.jpg", "1"), ("0002.jpg", "a.jpg", "2"), ("0003.jpg", "b.jpg", "1")]
