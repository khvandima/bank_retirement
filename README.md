# 🏦 Bank Customer Retirement Prediction (Classification)

This project focuses on predicting whether a bank customer is likely to retire based on demographic, financial, and behavioral attributes.

The task is formulated as a **binary classification problem** in a business context, where understanding customer profiles and risk factors is essential for decision-making.

---

## 🎯 Project Goal

The main goal of this project is to build and evaluate classification models that can predict customer retirement status, while demonstrating a structured machine learning workflow:

- thorough exploratory data analysis (EDA),
- data preprocessing and feature handling,
- comparison of multiple classification algorithms,
- interpretation of results in a business-oriented context.

The emphasis is placed on **model evaluation and practical relevance**, rather than purely maximizing accuracy.

---

## 📊 Dataset

- Domain: Banking / Customer analytics  
- Task: **Binary classification**
- Target variable: `Retirement`
  - `0` — Not retired  
  - `1` — Retired
- Features include:
  - demographic information (age, gender, etc.),
  - financial indicators,
  - customer-related attributes.

The dataset represents a typical structured business dataset used in customer analytics.

---

## 🧪 Project Structure
```
├── notebooks/
│ └── bank_retirement.ipynb
│
├── src/
│ ├── research_note.html
│ ├── custom_charts.py
│ └── report_generator.py
│
├── README.md
└── requirements.txt
```

### Notebooks

**bank_retirement.ipynb**
- data structure inspection
- missing value analysis
- duplicate detection
- target distribution analysis
- feature distributions and correlations
- key business insights from data
- data preprocessing
- baseline classification models
- advanced classification algorithms
- model comparison using multiple metrics
- performance interpretation

---

## 📈 Modeling Approach

The following classification approaches are explored:

- Logistic Regression
- Tree-based models
- Ensemble and boosting methods

These models allow balancing **interpretability and predictive performance**, which is important in banking-related use cases.

---

## 📊 Evaluation Metrics

Model performance is evaluated using metrics suitable for binary classification:

- Accuracy
- Precision / Recall
- F1-score
- Confusion Matrix
- ROC-AUC

Special attention is given to understanding trade-offs between different metrics in a business setting.

---

## 🛠️ Tools & Libraries

- Python
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- scipy
- xgboost, lightgbm

All required dependencies are listed in `requirements.txt`.

---

## 📌 Status

🚧 Work in progress  
The project may be extended with additional feature engineering or model tuning.