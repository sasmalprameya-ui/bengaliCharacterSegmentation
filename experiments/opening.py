import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the PBM image
image_path = "corpus1.pbm"  # Update path if needed
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# Convert to binary (if needed)
_, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

# Define structuring elements
kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 7))
kernel_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# Apply Opening (Erosion followed by Dilation)
opened_rect = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_rect)
opened_ellipse = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_ellipse)

# Display results
titles = ['Original Image', 'Opening with (2x7) Rectangular', 'Opening with (5x5) Elliptical']
images = [binary, opened_rect, opened_ellipse]

plt.figure(figsize=(12, 4))
for i in range(3):
    plt.subplot(1, 3, i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')
plt.tight_layout()
plt.show()