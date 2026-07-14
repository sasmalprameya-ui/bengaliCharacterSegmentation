import cv2
import numpy as np

def process_image():
    # === Load & Binarize ===
    image = cv2.imread("corpus1.pbm", cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)

    # === Connected Components ===
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    # Exclude background
    components = stats[1:]  # Ignore label 0 (background)
    labels_only = labels.copy()

    # === Sort components line-wise (approx. based on y position) ===
    line_height_threshold = 30  # Tune for line grouping
    lines = {}
    for i, comp in enumerate(components):
        x, y, w, h, area = comp
        line_key = y // line_height_threshold
        lines.setdefault(line_key, []).append((i + 1, x, y, w, h))  # (label, x, y, w, h)

    # === Analyze each line ===
    for line_num in sorted(lines):
        comps = sorted(lines[line_num], key=lambda b: b[1])  # Sort left-to-right
        print(f"\n Line {line_num + 1} — {len(comps)} components")
        
        for i in range(len(comps) - 1):
            label1, x1, y1, w1, h1 = comps[i]
            label2, x2, y2, w2, h2 = comps[i + 1]

            end_x1 = x1 + w1
            start_x2 = x2

            # Region between the two components
            gap_start = end_x1
            gap_end = start_x2

            if gap_end > gap_start:
                gap_columns = labels_only[y1:y1+h1, gap_start:gap_end]

                # Extract white pixel locations in the gap (i.e., where label == 0)
                white_pixels = []
                for row_idx, row in enumerate(gap_columns):
                    for col_idx, val in enumerate(row):
                        if val == 0:
                            global_y = y1 + row_idx
                            global_x = gap_start + col_idx
                            white_pixels.append((global_x, global_y))

                print(f"🔹 Component {label1} bbox: (x={x1}, y={y1}, w={w1}, h={h1})")
                print(f"🔹 Component {label2} bbox: (x={x2}, y={y2}, w={w2}, h={h2})")
                print(f"   White pixels in gap ({gap_start} to {gap_end}): {white_pixels[:10]}{' ...' if len(white_pixels) > 10 else ''}")
            else:
                print(f"⚠ Components {label1} & {label2} overlap or touch.")

if __name__ == '__main__':
    process_image()