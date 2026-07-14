import cv2
import numpy as np
from matplotlib import pyplot as plt

# Step 1: Load the PBM image
image = cv2.imread("corpus1.pbm", cv2.IMREAD_GRAYSCALE)

# Step 2: Invert the image (PBM format usually has white text on black)
inverted = cv2.bitwise_not(image)

# Step 3: Apply adaptive thresholding
thresh = cv2.adaptiveThreshold(
    inverted, 255, 
    cv2.ADAPTIVE_THRESH_MEAN_C, 
    cv2.THRESH_BINARY, 
    15, -2
)

# Step 4: Use a horizontal kernel to extract matras
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 1))
matras = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

# Step 5: Invert the result to get black matras on white background
final_result = cv2.bitwise_not(matras)

# Step 6: Show and optionally save
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.title("Matras")
plt.imshow(final_result, cmap='gray')

plt.subplot(1, 2, 2)
plt.title("Original")
plt.imshow(image, cmap='gray')

plt.tight_layout()
plt.show()

# Optional: Save result
cv2.imwrite("matras_black_on_white.pbm", final_result)