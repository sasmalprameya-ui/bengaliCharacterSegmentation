import cv2
import numpy as np

# Load image in grayscale
image = cv2.imread("corpus1.pbm", cv2.IMREAD_GRAYSCALE)

# Convert to binary and invert (black text to white foreground)
_, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
binary = cv2.bitwise_not(binary)

# Perform connected components analysis
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

# Create a color copy of original for drawing
output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

# Loop through components (skip background, which is label 0)
for i in range(1, num_labels):
    x, y, w, h, area = stats[i]
    cx, cy = centroids[i]

    # Draw rectangle around component
    cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Label it with component number
    cv2.putText(output, str(i), (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (36, 255, 12), 1)

# Show result
cv2.imshow("Connected Components", output)
cv2.waitKey(0)
cv2.destroyAllWindows()

