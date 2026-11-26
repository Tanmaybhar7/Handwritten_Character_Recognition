# **Handwritten Digit and Character Recognition System**


## Student Information

| Field | Details |
| :--- | :--- |
| **Student Name** | Tanmay Bhar |
| **Student Code** | `BWU/BCA/23/341` |
| **Program** | BCA — Final Year |
| **Section** | Section A |
| **Group** | Group 2 |
| **Institution** | Brainware University |
| **Notebook** | `Tanmay_Bhar_Handwritten_Character_Recognition.ipynb` |

---

## Objective

Design and implement an end-to-end handwriting recognition system that:
1. Preprocesses scanned handwritten forms using grayscale conversion, adaptive binarization, and morphological noise/border removal.
2. Segments dense form sheets into clean digit rows and individual cursive text lines.
3. Classifies handwritten digits and characters using a custom Convolutional Neural Network (CNN) trained from scratch and transcribes full-line handwritten forms using a pretrained Vision-Encoder-Decoder Transformer (`Microsoft TrOCR`).
4. Exports structured recognition results to CSV for automated form processing.

---

## Datasets Used

* **MNIST Handwritten Digit Dataset:** 15,000 balanced grayscale samples (`28×28`) covering digits `0–9`.
* **EMNIST Letters Dataset:** 35,000 balanced grayscale samples (`28×28`) covering uppercase letters `A–Z` (with orientation correction via `np.fliplr(np.rot90(img, k=3))`).
* **Combined Training Split:** 50,000 total samples stratified into **35,000 Train / 7,500 Validation / 7,500 Test** across 36 classes.
* **Form Evaluation Sample:** NIST Special Database 19 (`sd19.jpg`) scanned handwriting form containing both dense handwritten digit grids and a full cursive paragraph.

---
# THANK YOU

