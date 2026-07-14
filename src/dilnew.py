import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread("corpus1.pbm", cv2.IMREAD_GRAYSCALE)
_, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

# Invert: text becomes white, background becomes black
binary = cv2.bitwise_not(binary)

# Structuring elements
kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 7))
kernel_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))

# Dilation
dilated_rect = cv2.dilate(binary, kernel_rect, iterations=1)
dilated_ellipse = cv2.dilate(binary, kernel_ellipse, iterations=1)

# Invert back for display
dilated_rect = cv2.bitwise_not(dilated_rect)
dilated_ellipse = cv2.bitwise_not(dilated_ellipse)

# Display
images = [image, dilated_rect, dilated_ellipse]
titles = ["Original", "Dilated (2x7 Rect)", "Dilated (5x5 Ellipse)"]

plt.figure(figsize=(12, 4))
for i in range(3):
    plt.subplot(1, 3, i + 1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')
plt.tight_layout()
plt.show()