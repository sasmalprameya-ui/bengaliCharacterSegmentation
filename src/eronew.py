import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread("corpus1.pbm", cv2.IMREAD_GRAYSCALE)
_, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
binary = cv2.bitwise_not(binary)

kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 7))
kernel_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

eroded_rect = cv2.erode(binary, kernel_rect, iterations=1)
eroded_ellipse = cv2.erode(binary, kernel_ellipse, iterations=1)

eroded_rect = cv2.bitwise_not(eroded_rect)
eroded_ellipse = cv2.bitwise_not(eroded_ellipse)

images = [image, eroded_rect, eroded_ellipse]
titles = ["Original", "Eroded (2x7 Rect)", "Eroded (5x5 Ellipse)"]

plt.figure(figsize=(12, 4))
for i in range(3):
    plt.subplot(1, 3, i + 1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')
plt.tight_layout()
plt.show()