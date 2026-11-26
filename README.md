readme_content = """# Project 7: Handwritten Digit and Character Recognition System (InkVision AI)

A hybrid Deep Learning and Transformer OCR pipeline designed to preprocess scanned handwritten forms through noise removal and binarization, segment individual text lines and characters, and accurately classify both isolated alphanumeric characters (`0–9`, `A–Z`) and full-line cursive handwriting for automated form processing.

---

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

## System Architecture & Pipeline

### 1. Image Preprocessing & Noise Removal (OpenCV)
* **Grayscale & Binarization:** Applies Gaussian Adaptive Thresholding (`cv2.adaptiveThreshold`) to handle uneven lighting and thin pen strokes.
* **Form Border Removal:** Uses morphological opening (`cv2.MORPH_OPEN`) with horizontal `(35×1)` and vertical `(1×25)` rectangular kernels to isolate and subtract printed form lines without damaging handwritten ink.

### 2. Segmentation
* **Digit Row Banding:** Isolates structured handwritten digit regions on scanned forms.
* **Horizontal Projection Line Splitting:** Computes row-wise foreground pixel sums (`extract_text_lines`) to automatically detect and crop individual lines of cursive handwriting.

### 3. Custom 36-Class CNN (TensorFlow / Keras)
* **Architecture:** Three `Conv2D` blocks (`32 → 64 → 128` filters) with `BatchNormalization` and `MaxPooling2D`, followed by `Flatten`, `Dense(128, relu)`, `Dropout(0.3)`, and `Dense(36, softmax)`.
* **Training Strategy:** Real-time data augmentation (`ImageDataGenerator` with rotation, zoom, and width/height shifts), `EarlyStopping`, and `ReduceLROnPlateau`.
* **Performance:** Achieves **~91.8% test accuracy** across all 36 alphanumeric classes and saves the trained weights to `InkVisionAI_model.keras`.

### 4. Full-Page Form Transcription (Microsoft TrOCR)
* Integrates `microsoft/trocr-large-handwritten` with beam search (`num_beams=4`) to transcribe both cleaned handwritten digit rows (with regex digit-only post-processing) and connected lowercase cursive paragraphs.
* Exports all recognized rows and lines into `trocr_full_results.csv` and backs up both the model and CSV to Google Drive.

---

## Repository Structure

```text
├── Tanmay_Bhar_Handwritten_Character_Recognition.ipynb   # Main Google Colab notebook
├── README.md                                             # Project documentation
├── requirements.txt                                      # Python dependencies
└── outputs/
    ├── InkVisionAI_model.keras                           # Trained 36-class CNN model
    └── trocr_full_results.csv                            # Extracted form transcription results
