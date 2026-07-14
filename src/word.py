import cv2
import numpy as np
from matplotlib import pyplot as plt

# Step 1: Load PBM image
image = cv2.imread("corpus1.pbm", cv2.IMREAD_GRAYSCALE)

if image is None:
    print("❌ Error: 'corpus1.pbm' not found!")
    exit()

# Step 2: Invert for processing
inverted = cv2.bitwise_not(image)

# Step 3: Adaptive threshold
thresh = cv2.adaptiveThreshold(
    inverted, 255,
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY,
    15, -2
)

# Step 4: Extract matras using horizontal kernel
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 1))
matras = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

# Step 5: Subtract matras from thresholded text
text_wo_matras = cv2.subtract(thresh, matras)

# Step 6: Invert final result to black text on white
final_result = cv2.bitwise_not(text_wo_matras)

# Step 7: Display all three images
plt.figure(figsize=(15, 6))

plt.subplot(1, 3, 1)
plt.title("Original")
plt.imshow(image, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title("Extracted Matras")
plt.imshow(cv2.bitwise_not(matras), cmap='gray')  # black on white
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title("Text without Matras")
plt.imshow(final_result, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()

# Optional: Save the result
cv2.imwrite("text_without_matras.pbm", final_result) 