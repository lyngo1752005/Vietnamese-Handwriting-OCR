import numpy as np
import cv2

from modules.preprocessing import (
    auto_orient_image,
    deskew_image,
    xoay_anh_theo_goc,
)


def _make_text_bars_image(width: int, height: int, angle_deg: float = 0.0, add_corner_blob: bool = False):
    img = np.full((height, width, 3), 245, dtype=np.uint8)

    bar_layer = np.full((height, width, 3), 245, dtype=np.uint8)
    for y in range(height // 6, int(height * 0.8), max(45, height // 8)):
        x1 = int(width * 0.1)
        x2 = int(width * 0.88)
        for x in range(x1, x2, 34):
            cv2.rectangle(bar_layer, (x, y), (min(x + 22, x2), y + 14), (20, 20, 20), -1)

    if abs(angle_deg) > 1e-6:
        mat = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle_deg, 1.0)
        img = cv2.warpAffine(
            bar_layer,
            mat,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
    else:
        img = bar_layer

    if add_corner_blob:
        cv2.circle(img, (width - 90, height - 90), 140, (60, 70, 90), -1)

    return img


def test_deskew_keeps_wide_landscape_image_horizontal():
    img = _make_text_bars_image(1600, 500, angle_deg=0.0)
    out = deskew_image(img)
    assert out.shape == img.shape
    assert out.shape[1] > out.shape[0]


def test_deskew_straightens_small_tilt_on_wide_image_without_90deg_rotation():
    img = _make_text_bars_image(1600, 500, angle_deg=4.0)
    out = deskew_image(img)
    assert out.shape == img.shape

    # So sánh độ phẳng theo trục ngang: sau khi deskew, phương sai hình chiếu ngang tăng lên
    def horiz_variance(bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        ink = (gray < 180).astype(np.float32)
        proj = ink.sum(axis=1)
        return float(np.var(proj))

    assert horiz_variance(out) > horiz_variance(img)


def test_deskew_portrait_with_dark_corner_blob_stays_portrait():
    img = _make_text_bars_image(600, 1400, angle_deg=0.0, add_corner_blob=True)
    out = deskew_image(img)
    assert out.shape == img.shape
    assert out.shape[0] > out.shape[1]


def test_xoay_anh_theo_goc_dimensions_and_pixels():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[0:20, 0:20] = (0, 0, 255)  # đánh dấu góc trên-trái

    r0 = xoay_anh_theo_goc(img, 0)
    assert r0.shape == (100, 200, 3)
    assert tuple(r0[5, 5]) == (0, 0, 255)

    r90 = xoay_anh_theo_goc(img, 90)  # CCW -> góc trên-trái sang dưới-trái
    assert r90.shape == (200, 100, 3)
    assert tuple(r90[195, 5]) == (0, 0, 255)

    r180 = xoay_anh_theo_goc(img, 180)  # góc trên-trái sang dưới-phải
    assert r180.shape == (100, 200, 3)
    assert tuple(r180[95, 195]) == (0, 0, 255)

    r270 = xoay_anh_theo_goc(img, 270)  # CW -> góc trên-trái sang trên-phải
    assert r270.shape == (200, 100, 3)
    assert tuple(r270[5, 95]) == (0, 0, 255)


class _DummyPred:
    def __init__(self, label: str, score: float):
        self.json = {"res": {"label_names": [label], "scores": [score]}}


class _DummyOrientationModel:
    def __init__(self, label: str, score: float):
        self._label = label
        self._score = score

    def predict(self, input):
        return [_DummyPred(self._label, self._score)]


def test_auto_orient_image_applies_rotation_when_confident():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    out, angle = auto_orient_image(img, min_confidence=0.75, model=_DummyOrientationModel("90", 0.92))
    assert angle == 90
    assert out.shape == (200, 100, 3)


def test_auto_orient_image_skips_rotation_when_low_confidence():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    out, angle = auto_orient_image(img, min_confidence=0.75, model=_DummyOrientationModel("90", 0.55))
    assert angle == 0
    assert out.shape == (100, 200, 3)
