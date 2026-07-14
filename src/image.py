import cv2
import numpy as np
from matplotlib import pyplot as plt

# Load the PBM image
image_path = "corpus1.pbm"
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# Ensure the image is binary
_, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

# Define structuring elements
kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 7))
kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# Apply morphological operations with kernel1 (2x7 rectangle)
dilated1 = cv2.dilate(binary, kernel1, iterations=1)
eroded1 = cv2.erode(binary, kernel1, iterations=1)
opened1 = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel1)
closed1 = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel1)

# Apply morphological operations with kernel2 (5x5 ellipse)
dilated2 = cv2.dilate(binary, kernel2, iterations=1)
eroded2 = cv2.erode(binary, kernel2, iterations=1)
opened2 = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel2)
closed2 = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel2)

# Display all images
titles = ['Original', 'Dilated (2x7 Rect)', 'Eroded (2x7 Rect)', 'Opened (2x7 Rect)', 'Closed (2x7 Rect)',
          'Dilated (5x5 Ellipse)', 'Eroded (5x5 Ellipse)', 'Opened (5x5 Ellipse)', 'Closed (5x5 Ellipse)']
images = [binary, dilated1, eroded1, opened1, closed1, dilated2, eroded2, opened2, closed2]

plt.figure(figsize=(15, 10))
for i in range(9):
    plt.subplot(3, 3, i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')
plt.tight_layout()
plt.show()