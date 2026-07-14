import cv2
import numpy as np

# Load image
image = cv2.imread("corpus1.pbm")  # Replace with your actual image path
if image is None:
    raise FileNotFoundError("Image not found or path is incorrect.")

# Convert to HSV to isolate arrows (blue/green)
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# --- Remove Blue & Green Arrows ---
# Blue color range
lower_blue = np.array([90, 50, 50])
upper_blue = np.array([130, 255, 255])
mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

# Green color range
lower_green = np.array([40, 50, 50])
upper_green = np.array([85, 255, 255])
mask_green = cv2.inRange(hsv, lower_green, upper_green)

# Combine both masks
arrow_mask = cv2.bitwise_or(mask_blue, mask_green)

# Inpaint to remove the arrows smoothly
image_cleaned = cv2.inpaint(image, arrow_mask, 3, cv2.INPAINT_TELEA)

# Convert to grayscale for morphological operation
gray = cv2.cvtColor(image_cleaned, cv2.COLOR_BGR2GRAY)

# Threshold to get binary image
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# Fill vertical gaps using morphological closing
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))  # 1 pixel wide, 15 pixels tall
closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

# Invert back
filled_text = cv2.bitwise_not(closed)

# Combine filled text with cleaned image using bitwise operations
filled_text_colored = cv2.cvtColor(filled_text, cv2.COLOR_GRAY2BGR)
final_output = cv2.bitwise_and(filled_text_colored, image_cleaned)

# Save or display final result
cv2.imshow("Final Segregated Output", final_output)
cv2.imwrite("final_output_filled.png", final_output)
cv2.waitKey(0)
cv2.destroyAllWindows()