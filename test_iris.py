import cv2
import numpy as np
import iris
from iris.io.dataclasses import IRImage

# Load image
img_path = "Chimeric_Dataset/training/Person_001/iris_right.jpg"
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    print("Could not load image.")
    exit(1)

print(f"Loaded image shape: {img.shape}")

# Create IRImage
ir_img = IRImage(img_data=img, image_id="Person_001_R", eye_side="right")

# Run pipeline
pipeline = iris.IRISPipeline()
output = pipeline.run(ir_img)

print("Pipeline Output keys:", output.keys())
print("Error:", output.get("error"))

template = output.get("iris_template")
if template:
    print(f"Template type: {type(template)}")
    print(f"Iris codes (length={len(template.iris_codes)}):")
    for idx, c in enumerate(template.iris_codes):
        print(f"  Code {idx} shape: {c.shape}, dtype: {c.dtype}, unique: {np.unique(c)}")
    print(f"Mask codes (length={len(template.mask_codes)}):")
    for idx, m in enumerate(template.mask_codes):
        print(f"  Mask {idx} shape: {m.shape}, dtype: {m.dtype}, unique: {np.unique(m)}")
    print(f"Iris code version: {template.iris_code_version}")
else:
    print("No template extracted.")
