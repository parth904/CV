# Computer Vision Learning Repository

This repository contains implementations and learnings of classical computer vision algorithms.  
The focus is on understanding concepts, limitations, and real-world usage in industrial systems.

---

## Milestone 0: Feature Detection & Matching

### SIFT
Used for detecting stable keypoints in images. Works well with scale and rotation changes.  


---

### SURF
Similar to SIFT but faster. Good for feature detection in relatively clean images.  


---

### ORB
Fast and lightweight feature detector. Suitable for real-time applications.  


---

### BFMatcher
Simple matching technique that compares all features. Easy to understand but slow.  


---

### FLANN
Efficient matching method for large datasets. Faster than brute force.  


---

### Homography
Used to find object position in another image using transformation. Helps in localization.  


---

### SuperGlue
Deep learning-based feature matching. Works well in complex scenes.  


---

##  Milestone 1: Advanced CV Concepts


# Background Subtraction (BGS)
Separates moving objects from background. Useful for motion detection.  
Where I Used: used for naan ITC for removing background conveyor.  

---

# Optical Flow
Tracks movement of objects between frames. Helps in motion estimation.  

---

# Image Stitching
Combines multiple images into one large image. Used in panorama creation.  

---

# Shape Detection
Used to identify shapes like circle, rectangle, etc. Helpful in object inspection.  
Where I Used: In ITC I used this to detect the shape of the naan , paratha and check if it is round or triangular.

---

# Color Spaces (HSV, RGB, LAB)
Different ways to represent color in images. Helps in segmentation and filtering.  
Where I Used: Used RGB to detect the charring of the naan, paratha and rotis in ITC and black part and green part of potato chips.

---

# OCR (PaddleOCR / EasyOCR)
Extracts text from images. Useful for label reading and automation.  
Where I Used: In round bottle scanning project, I used this to detect the expiry date, batch code and lot number of the bottles. 

---

# Edge Detection
Detects boundaries in images. Helps in identifying object structure.  


---
