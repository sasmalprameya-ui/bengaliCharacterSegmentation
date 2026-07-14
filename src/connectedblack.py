import cv2
import numpy as np

# Load the image in grayscale
image = cv2.imread("corpus1.pbm", cv2.IMREAD_GRAYSCALE)

# Invert so text is white (for connectedComponents)
_, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
binary = cv2.bitwise_not(binary)

# Detect connected components
num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

# Create a white canvas
output = np.ones_like(binary) * 255

# Fill bounding rectangles of each component with solid black
for i in range(1, num_labels):  # skip background
    x, y, w, h, _ = stats[i]
    cv2.rectangle(output, (x, y), (x + w, y + h), 0, -1)  # black filled rectangle

# Save and show
cv2.imwrite("bounding_box_filled.png", output)
cv2.imshow("Black Filled Boxes", output)
cv2.waitKey(0)
cv2.destroyAllWindows()