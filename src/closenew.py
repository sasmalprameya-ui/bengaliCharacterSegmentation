import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread("corpus1.pbm", cv2.IMREAD_GRAYSCALE)
_, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
binary = cv2.bitwise_not(binary)

kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 7))
kernel_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

closed_rect = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_rect)
closed_ellipse = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_ellipse)

closed_rect = cv2.bitwise_not(closed_rect)
closed_ellipse = cv2.bitwise_not(closed_ellipse)

images = [image, closed_rect, closed_ellipse]
titles = ["Original", "Closing (2x7 Rect)", "Closing (5x5 Ellipse)"]

plt.figure(figsize=(12, 4))
for i in range(3):
    plt.subplot(1, 3, i + 1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')
plt.tight_layout()
plt.show()