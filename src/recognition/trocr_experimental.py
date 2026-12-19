
import torch
import cv2

from PIL import Image
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel
)


class ExperimentalTrOCRRecognizer:
    def __init__(self):
        self.model_name = "microsoft/trocr-base-handwritten"
        self.device = torch.device("cpu")

        print("Dang tai TrOCR Processor...")
        self.processor = TrOCRProcessor.from_pretrained(
            self.model_name
        )

        print("Dang tai TrOCR Model...")
        self.model = VisionEncoderDecoderModel.from_pretrained(
            self.model_name
        )

        self.model.to(self.device)
        self.model.eval()

        print("TrOCR Experimental da san sang!")

    def recognize(self, line_image):
        if line_image is None or line_image.size == 0:
            raise ValueError("Anh dong khong hop le")

        # OpenCV doc anh theo BGR, can chuyen sang RGB
        if len(line_image.shape) == 3:
            rgb_image = cv2.cvtColor(
                line_image,
                cv2.COLOR_BGR2RGB
            )
        else:
            rgb_image = cv2.cvtColor(
                line_image,
                cv2.COLOR_GRAY2RGB
            )

        pil_image = Image.fromarray(rgb_image)

        pixel_values = self.processor(
            images=pil_image,
            return_tensors="pt"
        ).pixel_values

        pixel_values = pixel_values.to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                pixel_values,
                max_new_tokens=128
            )

        text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]

        return text.strip()
