import cv2
import numpy as np

# Load image
image = cv2.imread('corpus1.pbm')  # Replace with actual image path
if image is None:
    raise FileNotFoundError("Image not found.")

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Invert the image: text becomes white (255), background black (0)
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# Optionally remove small noise using morphological opening
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
binary_clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

# Fill vertical gaps with vertical morphological closing
vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20))  # height depends on typical line gap
filled = cv2.morphologyEx(binary_clean, cv2.MORPH_CLOSE, vertical_kernel)

# Invert back to original text (black text on white background)
result = cv2.bitwise_not(filled)

# Convert to BGR to merge with original red lines if needed
result_color = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

# Overlay red height lines from original if necessary
final = cv2.addWeighted(image, 0.4, result_color, 0.6, 0)

# Display and save result
cv2.imshow("Filled Vertical Gaps", final)
cv2.imwrite("final_filled_vertical_gaps.png", final)
cv2.waitKey(0)
cv2.destroyAllWindows()