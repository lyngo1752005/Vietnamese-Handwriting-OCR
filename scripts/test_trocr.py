
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

MODEL_NAME = "microsoft/trocr-base-handwritten"
IMAGE_PATH = "data/raw/1.jpg"

print("Dang tai mo hinh...")
processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

print("Dang doc anh...")
image = Image.open(IMAGE_PATH).convert("RGB")

pixel_values = processor(
    images=image,
    return_tensors="pt"
).pixel_values.to(device)

print("Dang nhan dien...")
with torch.no_grad():
    generated_ids = model.generate(
        pixel_values,
        max_new_tokens=128
    )

text = processor.batch_decode(
    generated_ids,
    skip_special_tokens=True
)[0]

print("\n===== KET QUA TROCR =====")
print(text)
print("=========================")
