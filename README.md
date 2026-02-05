# 🚢 Titanic Survival Prediction

A machine learning classification project that predicts passenger survival on the Titanic using ensemble methods.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-1.5+-green.svg)

## 📋 Overview

This project demonstrates a complete machine learning workflow for binary classification:

- **Problem**: Predict whether a passenger survived the Titanic disaster
- **Dataset**: 891 passengers with 12 features
- **Best Model**: XGBoost with 75.9% cross-validation F1-score

## 🔑 Key Results

| Model | Test Accuracy | F1-Score | ROC-AUC |
|-------|---------------|----------|---------|
| Logistic Regression | 81.0% | 73.8% | 84.2% |
| Random Forest | 78.8% | 68.9% | 83.9% |
| **XGBoost** | 80.4% | 72.0% | 83.1% |

### Top Predictive Features

1. **Sex** (40% importance) - Women had 74% survival rate vs 19% for men
2. **Passenger Class** (13%) - 1st class: 63% survival, 3rd class: 24%
3. **Fare** (12%) - Higher fares correlated with survival

## 🏗️ Project Structure

```
titanic-ml-project/
├── titanic_ml_pipeline.py    # Main ML pipeline
├── capture_metrics.py        # Detailed metrics analysis
├── requirements.txt          # Dependencies
└── README.md
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/AdityaPatel2004/titanic-ml-project.git
cd titanic-ml-project

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Pipeline

```bash
python titanic_ml_pipeline.py
```

### Output

```
============================================================
  TITANIC SURVIVAL PREDICTION
  Binary Classification with Ensemble Methods
============================================================

Dataset: 891 samples | Features: 12
Train: 712 | Test: 179

[Model Performance]
              Model  Accuracy  Precision  Recall     F1  ROC-AUC
Logistic Regression    0.8101     0.7869  0.6957 0.7385   0.8418
      Random Forest    0.7877     0.7925  0.6087 0.6885   0.8386
            XGBoost    0.8045     0.8036  0.6522 0.7200   0.8312

[Cross-Validation (5-Fold)]
              Model  CV_Mean  CV_Std
Logistic Regression   0.7308  0.0207
      Random Forest   0.7265  0.0486
            XGBoost   0.7586  0.0346
```

## 📊 Methodology

### 1. Data Preprocessing

- **Missing Values**: Age imputed using median by class/sex grouping
- **Encoding**: One-hot encoding for categorical variables (embarked, pclass)
- **Scaling**: StandardScaler for logistic regression

### 2. Feature Engineering

| Feature | Description |
|---------|-------------|
| `family_size` | sibsp + parch + 1 |
| `is_alone` | 1 if traveling alone, 0 otherwise |
| `sex_encoded` | male = 1, female = 0 |

### 3. Models Compared

| Model | Type | Key Parameters |
|-------|------|----------------|
| Logistic Regression | Linear | max_iter=1000 |
| Random Forest | Bagging | n_estimators=100, max_depth=6 |
| XGBoost | Boosting | n_estimators=100, max_depth=4, lr=0.1 |

### 4. Evaluation Metrics

- **Accuracy**: Overall correctness
- **Precision**: Of predicted survivors, how many actually survived
- **Recall**: Of actual survivors, how many were correctly identified
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Model's ability to distinguish between classes

## 📈 Analysis Highlights

### Why Gender is the Top Predictor

The "women and children first" evacuation policy is reflected in the data:
- **Female survival**: 74.2%
- **Male survival**: 18.9%

### Overfitting Analysis

| Model | Train Acc | Test Acc | Gap |
|-------|-----------|----------|-----|
| Logistic Regression | 80.8% | 81.0% | -0.2% ✅ |
| Random Forest | 86.5% | 78.8% | 7.7% |
| XGBoost | 90.4% | 80.4% | 10.0% ⚠️ |

Logistic Regression shows perfect generalization with a negative gap.

## 🛠️ Tech Stack

- **Python 3.8+**
- **pandas** - Data manipulation
- **scikit-learn** - ML models and evaluation
- **XGBoost** - Gradient boosting
- **seaborn** - Dataset source

## 📝 License

MIT License

## 👤 Author

**Aditya Patel**

- GitHub: [@AdityaPatel2004](https://github.com/AdityaPatel2004)
