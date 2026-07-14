import cv2
import numpy as np

def remove_thin_matra_artifacts_inplace(image_path, matra_height=8, kernel_length=None, save_path=None):
    """
    Remove thin horizontal 'matra' artifacts from a Bengali text image.
    - image_path: input image file path
    - matra_height: height (in pixels) of the top band where matra usually appears (tune for your data)
    - kernel_length: length of horizontal structuring element; if None it's chosen relative to image width
    - save_path: path to save cleaned image (if None, overwrites image_path)
    """

    # Load in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Image not found or unreadable")

    h, w = img.shape

    # Binarize using Otsu (text -> 0 (black) and background -> 255 (white))
    _, bin_img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Invert so text = 255, background = 0 (makes morphological ops easier)
    bin_inv = cv2.bitwise_not(bin_img)

    # Choose horizontal kernel length (tunable). Default: a small fraction of image width.
    if kernel_length is None:
        kernel_length = max(10, w // 30)

    # Horizontal structuring element (very short height = 1)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_length, 1))

    # Use opening (erosion followed by dilation) to extract thin horizontal components
    horizontal_lines = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, horiz_kernel)

    # Optionally restrict to top matra band to avoid removing legitimate horizontal strokes elsewhere
    # If matra_height is None or <=0 we don't restrict.
    if matra_height and matra_height > 0:
        mask = np.zeros_like(horizontal_lines)
        band = min(matra_height, h)
        mask[:band, :] = 255
        horizontal_lines = cv2.bitwise_and(horizontal_lines, mask)

    # Subtract detected horizontal matra from the inverted binary image
    cleaned_inv = cv2.subtract(bin_inv, horizontal_lines)

    # Invert back to original visual (text black on white background)
    cleaned = cv2.bitwise_not(cleaned_inv)

    # Save result (overwrite by default)
    out_path = save_path if save_path is not None else image_path
    cv2.imwrite(out_path, cleaned)

    return out_path

if __name__ == "__main__":
    # Example usage:
    input_path = "bengali_sample.png"
    remove_thin_matra_artifacts_inplace(input_path, matra_height=12, kernel_length=50, save_path="bengali_sample_clean.png")
    print("Saved cleaned image to bengali_sample_clean.png")