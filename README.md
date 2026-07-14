# Bengali Character Segmentation using Morphological Image Processing

## Overview

This project implements a complete preprocessing and segmentation pipeline for printed Bengali text using classical image processing techniques. The objective is to segment Bengali characters by handling one of the script's most challenging features—the **matra (headline)**—using mathematical morphology and connected component analysis.

The project was developed during my Research Internship at **IIEST Shibpur** under the guidance of **Prof. Sekhar Mandal**.

---

## Features

- Morphological Dilation
- Morphological Erosion
- Opening
- Closing
- Connected Component Labeling (CCL)
- Connected Component Filling
- Matra Detection
- Matra Removal
- Matra Extraction
- Line Detection
- Word Segmentation
- Character Segmentation using Projection Profiles

---

## Project Workflow

```
Input Image
      │
      ▼
Morphological Preprocessing
(Dilation, Erosion, Opening, Closing)
      │
      ▼
Connected Component Labeling
      │
      ▼
Component Filling
      │
      ▼
Matra Detection & Removal
      │
      ▼
Line Detection
      │
      ▼
Word Segmentation
      │
      ▼
Character Segmentation
```

---

## Technologies Used

- Python
- NumPy
- Pillow (PIL)
- Matplotlib

---

## Project Structure

```
src/
input/
output/
README.md
```

---

## Results

The project successfully demonstrates the use of classical morphological operations for preprocessing Bengali printed text.

The repository includes output images for:

- Dilation
- Erosion
- Opening
- Closing
- Connected Components
- Matra Removal
- Matra Extraction
- Character Segmentation

---

## Future Improvements

- Support handwritten Bengali text
- Integrate OCR models
- Apply Deep Learning based segmentation
- Improve robustness for noisy documents

---

## Acknowledgements

This work was completed as part of my Research Internship at **Indian Institute of Engineering Science and Technology (IIEST), Shibpur** under the guidance of **Prof. Sekhar Mandal**.

---

## Author

**Prameya Sasmal**

B.Tech Computer Science & Engineering