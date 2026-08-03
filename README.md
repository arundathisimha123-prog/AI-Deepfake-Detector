# 🛡️ DeepFake Sentinel

An AI-powered deepfake detection system that analyzes images and videos to determine whether they are **Real** or **Fake** using **Deep Learning**, **Computer Vision**, and **Forensic Image Analysis**.

This project was developed to explore the application of Artificial Intelligence in digital media authentication and misinformation detection.

---

# 📌 Project Overview

DeepFake Sentinel is designed to detect manipulated digital media using a combination of image preprocessing, deep learning models, and forensic analysis techniques.

The system accepts an uploaded image or video, processes it using OpenCV, extracts important visual features, and classifies it using a deep learning model built with PyTorch.

The application provides users with a prediction along with a confidence score indicating the authenticity of the uploaded media.

---

# 🚀 Features

- Upload Images and Videos
- Detect AI-generated or manipulated media
- Real/Fake Prediction
- Confidence (Trust) Score
- Image Preprocessing using OpenCV
- Deep Learning-based Classification
- Flask Web Interface
- Model Training Script
- Model Evaluation Script
- Clean and User-Friendly Interface

---

# 🛠 Technologies Used

### Programming Language
- Python

### Deep Learning
- PyTorch
- TorchVision

### Computer Vision
- OpenCV

### Web Framework
- Flask

### Libraries
- NumPy
- Pillow
- Werkzeug
- Requests

---

# 📂 Project Structure

```
AI-Deepfake-Detector/

│── app.py
│── train.py
│── evaluate.py
│── requirements.txt
│── README.md

├── templates/
│      index.html

├── static/
│      style.css
│      script.js

├── models/
│      (trained model)

├── uploads/
│      Uploaded images and videos

├── dataset/
│      train/
│         real/
│         fake/
│
│      test/
│         real/
│         fake/
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/AI-Deepfake-Detector.git
```

Move into the project folder

```bash
cd AI-Deepfake-Detector
```

Install the required packages

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

Start the Flask application

```bash
python app.py
```

Open your browser and visit

```
http://127.0.0.1:5000
```

---

# 🧠 Model Training

To train the model on your own dataset:

```bash
python train.py
```

The trained model will be saved inside the **models** directory.

---

# 📊 Model Evaluation

Evaluate the trained model using

```bash
python evaluate.py
```

The evaluation script calculates:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

# 📁 Dataset

The project uses a dataset containing **Real** and **Fake** images.

Dataset structure:

```
dataset/

train/

real/

fake/

test/

real/

fake/
```

Each image is labeled for binary classification.

---

# 🔍 Workflow

1. Upload Image or Video
2. Preprocess using OpenCV
3. Resize and Normalize
4. Convert to Tensor
5. Predict using Deep Learning Model
6. Display Prediction
7. Show Confidence Score

---

# 🧪 Evaluation Metrics

The model performance is measured using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

These metrics help evaluate the effectiveness of the deepfake detection model. :contentReference[oaicite:0]{index=0}

---

# 💡 Future Enhancements

- Improve model accuracy using larger datasets
- Support real-time webcam detection
- Integrate advanced transformer-based deepfake detectors
- Add Grad-CAM visualization for explainability
- Deploy the application on cloud platforms
- Improve video frame analysis
- Mobile application support

---

# 📷 Screenshots

You can add screenshots here.

Example:

```
screenshots/

home.png

prediction.png

result.png
```

---

# ⚠️ Limitations

- Detection accuracy depends on dataset quality.
- Large videos require more processing time.
- The repository does not include trained model weights because of GitHub file size limitations.
- Some highly realistic deepfakes may still be difficult to classify correctly.

---

# 📄 Requirements

Install dependencies using

```bash
pip install -r requirements.txt
```

The project uses libraries including Flask, PyTorch, TorchVision, OpenCV, NumPy, Pillow, and Requests. :contentReference[oaicite:1]{index=1}

---

# 👩‍💻 Author

**Arundathi H N**

Information Science & Engineering Student

Vidyavardhaka College of Engineering, Mysuru

LinkedIn:
https://www.linkedin.com/in/arundathi-h-n-7a90a438b

GitHub:
https://github.com/arundathisimha123-prog

---

# ⭐ Acknowledgements

This project was developed as an academic and learning project to understand the use of Artificial Intelligence, Deep Learning, and Computer Vision for detecting manipulated digital media.
