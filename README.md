# PlaceMux - FP Reduction System

## Overview

This project is developed as part of Task 13 (AI/ML Engineer) for PlaceMux Industry Immersion.

The objective is to reduce false positives in online interview proctoring using Machine Learning.

---

## Features

- Data Preprocessing
- Random Forest Classifier
- False Positive Reduction
- Model Evaluation
- FastAPI Prediction API
- Jupyter Notebook
- Model Serialization using Joblib

---

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- Joblib
- Jupyter Notebook

---

## Folder Structure

```
Task13_AIML/
│
├── data/
├── models/
├── notebooks/
├── src/
├── app.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Run Project

Install Dependencies

```bash
pip install -r requirements.txt
```

Run Main

```bash
python main.py
```

Run API

```bash
uvicorn app:app --reload
```

Open Browser

```
http://127.0.0.1:8000/docs
```

---

## Author

Abhishek Kakarwal
