import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the PBM image
image_path = "corpus1.pbm"  # Update path if needed
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# Convert to binary (if not already)
_, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

# Define structuring elements
kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 7))
kernel_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# Apply Erosion
eroded_rect = cv2.erode(binary, kernel_rect, iterations=1)
eroded_ellipse = cv2.erode(binary, kernel_ellipse, iterations=1)

# Display results
titles = ['Original Image', 'Eroded with (2x7) Rectangular', 'Eroded with (5x5) Elliptical']
images = [binary, eroded_rect, eroded_ellipse]

plt.figure(figsize=(12, 4))
for i in range(3):
    plt.subplot(1, 3, i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')
plt.tight_layout()
plt.show()