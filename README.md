# Rose-Flower-Detection-and-Counting-using-YOLOv5_supported-roboflow_annotated_dataset-

# 🌹 Rose Flower Detection and Counting using YOLOv5

An end-to-end **Computer Vision and Deep Learning project** that detects and counts rose flowers in images using a custom-trained **YOLOv5 object detection model**.

The project uses a Roboflow-annotated dataset and trained model weights (`best.pt`) to identify roses, draw bounding boxes around detected flowers, and calculate the total number of roses in an uploaded image.

It also includes a Python-based inference application for testing the model on new images.

---

## ✨ Features

- **Automated Rose Detection:** Detects rose flowers in images using a custom-trained YOLOv5 model.
- **Flower Counting:** Automatically counts the total number of detected roses in an image.
- **Bounding Box Visualization:** Highlights detected flowers with bounding boxes.
- **Confidence Scores:** Displays confidence scores for individual detections.
- **Interactive Inference Application:** Provides an application to upload images and view detection results.
- **Model Evaluation:** Includes a separate script for evaluating model performance.
- **Roboflow Dataset Integration:** Uses YOLOv5-compatible annotations prepared through Roboflow.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Object Detection | YOLOv5 |
| Dataset Annotation | Roboflow |
| Development Environment | Jupyter Notebook |
| Image Processing | OpenCV |
| Web Application | Streamlit (if used in `app.py`) |

---

## 📂 Repository Structure

```text
Rose-Flower-Detection/
│
├── Model_(4) (3).ipynb       # Model training and experiments
├── app.py                   # Interactive inference application
├── best.pt                  # Trained YOLOv5 model weights
├── data.yaml                # Dataset configuration
├── model_(1).py             # Standalone detection script
├── model_evaluation.py      # Model evaluation script
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
```

---

## 🚀 Getting Started

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/meenal-04/rose-flower-detection-and-counting-using-yolov5_supported-roboflow_annotated_dataset-.git
```

Navigate to the project directory:

```bash
cd rose-flower-detection-and-counting-using-yolov5_supported-roboflow_annotated_dataset-
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

Make sure Python and pip are installed.

```bash
pip install -r requirements.txt
```

### 4. Run the Application

If the application is developed using Streamlit:

```bash
streamlit run app.py
```

Otherwise, for a standard Python application:

```bash
python app.py
```

### 5. Evaluate the Model

Run the evaluation script:

```bash
python model_evaluation.py
```

**Note:** Ensure that the trained model weights (`best.pt`) and the required dataset configuration are available in the expected paths.

---

## 📊 Dataset and Model Training

- The dataset was annotated and prepared using **Roboflow**.
- Dataset annotations follow the YOLOv5 object detection format.
- The `data.yaml` file contains dataset paths and class configurations.
- Model training and experimentation are documented in the Jupyter Notebook.
- The trained model checkpoint is saved as `best.pt`.

The trained model is used for inference on new images to detect and count rose flowers.

---

## 📁 Main Project Files

| File | Description |
|---|---|
| `best.pt` | Custom-trained YOLOv5 model weights |
| `app.py` | Application for image-based rose detection |
| `data.yaml` | Dataset and class configuration |
| `model_(1).py` | Standalone model inference script |
| `model_evaluation.py` | Model evaluation and performance analysis |
| `Model_(4) (3).ipynb` | Training notebook and experiments |
| `requirements.txt` | Required Python packages |

---

## 🎯 Project Objective

The primary objective of this project is to demonstrate how deep learning and computer vision can be used for automated flower detection and counting.

By implementing YOLOv5, the project provides an image-based solution that reduces the need for manual flower counting and demonstrates the practical application of object detection techniques.

---

## 🔮 Future Improvements

- Extend detection to multiple flower categories.
- Improve detection accuracy with a larger and more diverse dataset.
- Support real-time rose detection through webcam input.
- Add flower counting analytics and visual reports.
- Deploy the application as a web-based platform.

---

## 👩‍💻 Author

**Meenal Shelar**

- GitHub: [@meenal-04](https://github.com/meenal-04)

---

⭐ If you find this project interesting, consider giving the repository a star!

