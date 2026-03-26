# ML-Model-Dev-to-Deploy
Architected an intrusion detection system leveraging XGBoost as a baseline model and deployed with docker
# 🚀  Intrusion Detection System (IDS)

## 🔍 Overview

This project presents a ** Intrusion Detection System (IDS)** that use **Machine Learning (XGBoost)** to detect network attacks in real time.
The system is designed for **high accuracy, low latency**, and is deployed on **edge devices** for efficient real-time monitoring.

---

## 🎯 Key Features

* 🔥  model: XGBoost 
* ⚡ Real-time intrusion detection
* 📊 Advanced feature engineering & EDA
* 📦 End-to-end ML pipeline (preprocessing + model)
* 🌐 REST API using Flask
* 🐳 Dockerized deployment
* 💻 Edge deployment (Raspberry Pi / Jetson Nano)

---

## 🧠 Tech Stack

| Category        | Tools               |
| --------------- | ------------------- |
| Programming     | Python              |
| ML Model        | XGBoost             |
| Data Processing | Pandas, NumPy       |
| API             | Flask               |
| Deployment      | Docker              |
| Cloud           | AWS EC2             |
| Visualization   | Matplotlib, Seaborn |

---

## 📊 Dataset

* UNSW-NB15 dataset
* Contains normal and attack network traffic
* Includes categorical + numerical features

---

## ⚙️ Project Workflow

```text
Data Collection
      ↓
Data Preprocessing (Encoding, EDA)
      ↓
Feature Engineering
      ↓
Model Training (XGBoost + GRU)
      ↓
Evaluation (F1, Recall, ROC-AUC)
      ↓
Pipeline Packaging (Pickle)
      ↓
Flask API Deployment
      ↓
Docker Containerization
      ↓
AWS EC2 / Edge Deployment
```

---

## 🧪 Model Performance

| Metric   | Value                              |
| -------- | ---------------------------------- |
| Accuracy | ~95-100%                            |
| Recall   | High (focused on attack detection) |
| F1 Score | Balanced                           |
| ROC-AUC  | Excellent                          |

---

## 🧠 Why  Model?

* **XGBoost** → Handles tabular,network data efficiently

---

## 🚀 How to Run Locally

### 1️⃣ Clone Repo

```bash
git clone https://github.com/your-username/ids-project.git
cd ids-project
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run Flask API

```bash
python app.py
```

---

## 🌐 API Usage

### Endpoint

```
POST /predict
`
```
