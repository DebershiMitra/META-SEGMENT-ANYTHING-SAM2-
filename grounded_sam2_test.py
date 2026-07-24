import json
import cv2
import numpy as np
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# =====================================================
# PATHS
# =====================================================

CHECKPOINT = r"D:\SAM2\sam2\checkpoints\sam2.1_hiera_large.pt"

CONFIG = r"D:\SAM2\sam2\sam2\configs\sam2.1\sam2.1_hiera_l.yaml"

IMAGE_PATH = r"D:\SAM2\sam2\test_images\CR107_NVR2_ch10_20260612100035_20260612103012_frame_00006175_uid_e91cc07c403c.jpg"

JSON_PATH = r"D:\Grounding_DINO\outputs\detections.json"

OUTPUT_MASK_DIR = r"D:\SAM2\sam2\masks"

OUTPUT_OVERLAY_DIR = r"D:\SAM2\sam2\overlays"

# =====================================================

image_bgr = cv2.imread(IMAGE_PATH)
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

sam2_model = build_sam2(
    CONFIG,
    CHECKPOINT,
    device="cpu"
)

predictor = SAM2ImagePredictor(sam2_model)

predictor.set_image(image_rgb)

with open(JSON_PATH, "r") as f:
    data = json.load(f)

for idx, det in enumerate(data["detections"]):

    label = det["label"]

    x1, y1, x2, y2 = det["bbox"]

    box = np.array(
        [x1, y1, x2, y2],
        dtype=np.float32
    )

    masks, scores, logits = predictor.predict(
        box=box,
        multimask_output=False
    )

    mask = masks[0]

    mask_uint8 = (mask * 255).astype(np.uint8)

    mask_path = f"{OUTPUT_MASK_DIR}\\mask_{idx}.png"

    cv2.imwrite(mask_path, mask_uint8)

    overlay = image_bgr.copy()

    overlay[mask > 0] = [0,255,0]

    overlay_path = (
        f"{OUTPUT_OVERLAY_DIR}\\overlay_{idx}.jpg"
    )

    cv2.imwrite(
        overlay_path,
        overlay
    )

    print(
        f"Saved {label}"
    )

print("DONE")