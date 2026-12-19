
import cv2
import numpy as np


class SkewCorrector:
    def correct(self, image):
        if image is None or image.size == 0:
            raise ValueError("Anh dau vao khong hop le")

        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if len(image.shape) == 3
            else image.copy()
        )

        _, binary = cv2.threshold(
            gray, 180, 255, cv2.THRESH_BINARY_INV
        )

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (40, 1)
        )

        horizontal = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, kernel
        )

        text = cv2.subtract(binary, horizontal)
        points = cv2.findNonZero(text)

        if points is None or len(points) < 10:
            return image

        points = points.reshape(-1, 2)

        vx, vy, x0, y0 = cv2.fitLine(
            points.astype(np.float32),
            cv2.DIST_L2,
            0, 0.01, 0.01
        )

        angle = float(np.degrees(np.arctan2(vy[0], vx[0])))

        # Khong xoay neu goc nghieng qua nho
        if abs(angle) < 0.3:
            return image

        height, width = image.shape[:2]

        center = (width / 2, height / 2)

        matrix = cv2.getRotationMatrix2D(
            center, angle, 1.0
        )

        corrected = cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )

        return corrected
