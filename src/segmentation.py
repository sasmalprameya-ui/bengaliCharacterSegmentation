import cv2
import pytesseract
import numpy as np

# Optional: Point this to your tesseract.exe if needed
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Step 1: Load and preprocess image
image = cv2.imread('corpus1.pbm')  # Replace with your image path
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
_, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# Step 2: Detect contours (text line bounding boxes)
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
dilated = cv2.dilate(thresh, kernel, iterations=2)
contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Step 3: Store bounding boxes of lines and sort top-to-bottom
lines = [cv2.boundingRect(cnt) for cnt in contours]
lines = sorted(lines, key=lambda b: b[1])  # Sort by y-coordinate

# Step 4: Draw scanning pattern and segregating lines
for i, (x, y, w, h) in enumerate(lines):
    # Simulate zigzag scan (visual only here)
    if i % 2 == 0:
        cv2.arrowedLine(image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Top to bottom
    else:
        cv2.arrowedLine(image, (x + w, y + h), (x, y), (255, 0, 0), 2)  # Bottom to top

    # Step 5: Draw segregation line
    mid_y = y + h
    cv2.line(image, (0, mid_y), (image.shape[1], mid_y), (0, 0, 255), 1)

    # Optionally annotate height
    cv2.putText(image, f"H={h}", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

# Show the result
cv2.imshow('Line Segregation', image)
cv2.waitKey(0)
cv2.destroyAllWindows()