
import cv2
import numpy as np


class OpenCVLineDetector:

    def __init__(
        self,
        threshold=None,
        min_line_height=5,
        merge_gap=5
    ):
        self.threshold = threshold
        self.min_line_height = min_line_height
        self.merge_gap = merge_gap

    def _find_regions(self, active_rows):
        """Tim cac vung lien tiep co chua van ban."""

        regions = []
        start = None

        for y, active in enumerate(active_rows):

            if active and start is None:
                start = y

            elif not active and start is not None:
                regions.append((start, y))
                start = None

        if start is not None:
            regions.append((start, len(active_rows)))

        return regions

    def _merge_regions(self, regions, gap):
        """Gop cac vung co khoang cach nho."""

        merged = []

        for y1, y2 in regions:

            if not merged:
                merged.append([y1, y2])

            elif y1 - merged[-1][1] <= gap:
                merged[-1][1] = y2

            else:
                merged.append([y1, y2])

        return merged

    def _split_tall_region(
        self,
        text_binary,
        y1,
        y2,
        width,
        image_height
    ):
        """Tach lai vung cao bat thuong thanh cac dong nho."""

        region = text_binary[y1:y2, :]

        if region.size == 0:
            return [(y1, y2)]

        # Tinh hinh chieu rieng cho vung dang xu ly
        projection = np.sum(
            region > 0,
            axis=1
        ).astype(np.float32)

        # Lam muot nhe de giam nhieu
        projection = cv2.GaussianBlur(
            projection.reshape(-1, 1),
            (1, 3),
            0
        ).flatten()

        # Nguong thap hon de tim khoang cach giua cac dong
        split_threshold = max(
            20,
            int(projection.max() * 0.55)
        )

        active_rows = projection >= split_threshold

        # Tim cac vung nho ben trong vung lon
        regions = self._find_regions(active_rows)
        
        # Loai bo cac vung qua nho
        min_height = max(
            8,
            int(image_height * 0.005)
        )

        regions = [
            (start, end)
            for start, end in regions
            if end - start >= min_height
        ]

        # Gop cac vung co khoang cach rat nho
        regions = self._merge_regions(
            regions,
            gap=2
        )

        # Neu khong tach duoc thanh nhieu dong thi giu nguyen
        if len(regions) <= 1:
            return [(y1, y2)]

        # Chuyen toa do tu vung con sang toa do anh goc
        absolute_regions = [
            (y1 + start, y1 + end)
            for start, end in regions
        ]

        return absolute_regions

    def detect(self, image):

        if image is None or image.size == 0:
            raise ValueError("Anh dau vao khong hop le")

        # 1. Chuyen anh sang grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )
        else:
            gray = image.copy()

        height, width = gray.shape

        # 2. Lam muot anh
        gray = cv2.GaussianBlur(
            gray,
            (3, 3),
            0
        )

        # 3. Nhi phan hoa thich ung
        block_size = min(31, min(height, width))

        if block_size % 2 == 0:
            block_size -= 1

        if block_size < 3:
            raise ValueError("Anh qua nho de xu ly OCR")

        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            10
        )

        # 4. Loai bo duong ke ngang
        kernel_width = max(30, width // 20)

        horizontal_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (kernel_width, 1)
        )

        horizontal_lines = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            horizontal_kernel
        )

        text_binary = cv2.subtract(
            binary,
            horizontal_lines
        )

        # 5. Tinh hinh chieu tren toan anh
        projection = np.sum(
            text_binary > 0,
            axis=1
        ).astype(np.float32)

        projection = cv2.GaussianBlur(
            projection.reshape(-1, 1),
            (1, 9),
            0
        ).flatten()

        # 6. Tim cac vung van ban lan dau
        if self.threshold is not None:
            row_threshold = self.threshold
        else:
            row_threshold = max(
                20,
                int(width * 0.11)
            )

        active_rows = projection >= row_threshold

        regions = self._find_regions(active_rows)

        # 7. Loc vung qua nho
        min_height = max(
            self.min_line_height,
            int(height * 0.005)
        )

        regions = [
            (y1, y2)
            for y1, y2 in regions
            if y2 - y1 >= min_height
        ]

        # 8. Gop cac vung gan nhau
        regions = self._merge_regions(
            regions,
            self.merge_gap
        )

        if not regions:
            return []

        # 9. Xac dinh chieu cao trung vi cua cac vung
        region_heights = [
            y2 - y1
            for y1, y2 in regions
        ]

        median_height = float(
            np.median(region_heights)
        )

        # Vung cao hon muc nay se duoc kiem tra tach lan hai
        tall_threshold = max(
            60,
            median_height * 1.8
        )

        final_regions = []

        for y1, y2 in regions:

            region_height = y2 - y1

            if region_height > tall_threshold:

                sub_regions = self._split_tall_region(
                    text_binary,
                    y1,
                    y2,
                    width,
                    height
                )

                final_regions.extend(sub_regions)

            else:
                final_regions.append((y1, y2))

        # 10. Cat anh theo tung dong
        line_crops = []

        padding = max(
            8,
            int(height * 0.01)
        )

        for i, (y1, y2) in enumerate(final_regions):

            top_limit = 0
            bottom_limit = height

            if i > 0:
                top_limit = (
                    final_regions[i - 1][1] + y1
                ) // 2

            if i < len(final_regions) - 1:
                bottom_limit = (
                    y2 + final_regions[i + 1][0]
                ) // 2

            top = max(
                top_limit,
                y1 - padding
            )

            bottom = min(
                bottom_limit,
                y2 + padding
            )

            line_crop = image[top:bottom, :]

            if line_crop.size > 0:
                line_crops.append(line_crop)

        return line_crops
