# 🚗 Car Evaluation System — Machine Learning Pipeline

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20Car%20Evaluation-yellow)

A complete end-to-end machine learning pipeline that classifies cars into four acceptability categories — **Unacceptable**, **Acceptable**, **Good**, and **Very Good** — based on price, safety, comfort, and technical attributes.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline Stages](#pipeline-stages)
- [Models](#models)
- [Results](#results)
- [Visualizations](#visualizations)
- [Requirements](#requirements)
- [Usage](#usage)
- [Key Findings](#key-findings)
- [Acknowledgements](#acknowledgements)

---

## Overview

The Car Evaluation dataset is a classic multi-class classification benchmark from the UCI Machine Learning Repository. The goal is to predict a car's overall acceptability from six categorical features related to purchase cost, maintenance, capacity, and safety.

This project delivers:
- Ordinal encoding that preserves feature ordering (low → med → high → vhigh)
- Training and comparison of **6 classifiers** with 5-fold stratified cross-validation
- Rich evaluation across accuracy, F1-macro, F1-weighted, and per-class metrics
- 5 publication-quality visualization figures

---

## Dataset

**Source:** [UCI Machine Learning Repository — Car Evaluation](https://archive.ics.uci.edu/ml/datasets/Car+Evaluation)

| Property        | Value                          |
|----------------|-------------------------------|
| Instances       | 1,728                          |
| Features        | 6 (all categorical)            |
| Classes         | 4                              |
| Missing Values  | None                           |
| Duplicate Rows  | None                           |

### Features

| Feature    | Values                        | Description              |
|-----------|-------------------------------|--------------------------|
| `buying`   | low, med, high, vhigh         | Buying price             |
| `maint`    | low, med, high, vhigh         | Maintenance cost         |
| `doors`    | 2, 3, 4, 5more                | Number of doors          |
| `persons`  | 2, 4, more                    | Passenger capacity       |
| `lug_boot` | small, med, big               | Luggage boot size        |
| `safety`   | low, med, high                | Estimated safety rating  |

### Class Distribution

| Class   | Count | Percentage |
|---------|-------|------------|
| unacc   | 1,105 | 63.9%      |
| acc     | 478   | 27.7%      |
| good    | 138   | 8.0%       |
| vgood   | 7     | 0.4%       |

> ⚠️ **Class Imbalance:** The dataset is heavily skewed toward `unacc`. This affects macro F1 scores, especially for the minority `vgood` class.

---

## Project Structure

```
car-evaluation-system/
│
├── car_evaluation_ml_pipeline.py   # Main pipeline script
├── car.data                        # Dataset (CSV format)
├── README.md                       # This file
│
└── outputs/
    ├── fig1_eda.png                # Exploratory Data Analysis
    ├── fig2_model_comparison.png   # Accuracy & F1 comparisons
    ├── fig3_confusion_matrices.png # Confusion matrices (all models)
    ├── fig4_feature_importance.png # RF & GB feature importances
    └── fig5_best_model.png         # Best model deep-dive
```

---

## Pipeline Stages

### 1. Data Loading & Exploration
- Load dataset from CSV
- Inspect class balance, feature cardinalities, missing values
- Print per-class counts and value ranges

### 2. Preprocessing & Encoding
- **Ordinal Encoding** with domain-aware ordering per feature:
  - `buying` / `maint`: low=0, med=1, high=2, vhigh=3
  - `doors`: 2=0, 3=1, 4=2, 5more=3
  - `persons`: 2=0, 4=1, more=2
  - `lug_boot`: small=0, med=1, big=2
  - `safety`: low=0, med=1, high=2
- **Label Encoding** for the target class
- **Train/Test Split:** 80% / 20% (stratified)

### 3. Model Training
- 5-Fold **Stratified Cross-Validation** on training set
- All 6 classifiers fitted and evaluated

### 4. Evaluation
- Test Accuracy, F1 Macro, F1 Weighted
- Per-class Precision, Recall, F1
- Confusion matrices for every model

### 5. Feature Importance
- Random Forest feature importances
- Gradient Boosting feature importances
- Correlation heatmap across all features

---

## Models

| Model                  | Key Hyperparameters                                         |
|------------------------|-------------------------------------------------------------|
| Logistic Regression    | `C=1.0`, `max_iter=2000`                                    |
| Decision Tree          | `max_depth=8`                                               |
| Random Forest          | `n_estimators=200`, `max_depth=10`                          |
| Gradient Boosting      | `n_estimators=200`, `learning_rate=0.1`, `max_depth=5`      |
| AdaBoost               | `n_estimators=200`, `learning_rate=0.5`                     |
| K-Nearest Neighbors    | `n_neighbors=5`, `weights=distance`                         |

---

## Results

### Model Performance Comparison

| Model                    | Accuracy   | F1 Macro | F1 Weighted | CV Accuracy         |
|--------------------------|------------|----------|-------------|---------------------|
| **Gradient Boosting** ⭐  | **90.17%** | 0.6174   | **0.9046**  | 0.8965 ± 0.0081     |
| Random Forest            | 89.60%     | 0.5948   | 0.8934      | **0.9153 ± 0.0078** |
| K-Nearest Neighbors      | 89.31%     | 0.5979   | 0.8901      | 0.8922 ± 0.0067     |
| AdaBoost                 | 89.02%     | 0.6166   | 0.8909      | 0.8835 ± 0.0147     |
| Logistic Regression      | 88.15%     | **0.6345** | 0.8789    | 0.8777 ± 0.0261     |
| Decision Tree            | 85.26%     | 0.5328   | 0.8544      | 0.8734 ± 0.0171     |

> **Best by Test Accuracy:** Gradient Boosting — **90.17%**
> **Best by CV Accuracy:** Random Forest — **91.53%** (most generalizable)

---

## Visualizations

| Figure | Description |
|--------|-------------|
| `fig1_eda.png` | Class distribution, buying/safety/persons/maintenance vs class bar charts, feature correlation heatmap |
| `fig2_model_comparison.png` | Test accuracy bars, F1 macro vs weighted grouped bars, 5-fold CV accuracy with error bars |
| `fig3_confusion_matrices.png` | 6-panel confusion matrix grid for all classifiers |
| `fig4_feature_importance.png` | Random Forest and Gradient Boosting feature importances side-by-side |
| `fig5_best_model.png` | Per-class F1 bars, Precision-Recall bubble chart, classification report heatmap |

---

## Requirements

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

| Library      | Minimum Version |
|-------------|----------------|
| Python       | 3.8+            |
| numpy        | 1.21+           |
| pandas       | 1.3+            |
| scikit-learn | 1.0+            |
| matplotlib   | 3.4+            |
| seaborn      | 0.11+           |

---

## Usage

```bash
# Run the full pipeline
python car_evaluation_ml_pipeline.py
```

Output figures are saved automatically to `outputs/`.

### Using Your Own CSV

Replace the data loading block with:

```python
df = pd.read_csv("your_data.csv")
# Ensure columns: buying, maint, doors, persons, lug_boot, safety, class
```

### Predicting a Single Car

```python
import numpy as np

# Encode: buying=low(0), maint=med(1), doors=4(2), persons=more(2), lug=big(2), safety=high(2)
sample = np.array([[0, 1, 2, 2, 2, 2]])
prediction = model.predict(sample)
print("Prediction:", label_names[prediction[0]])
```

---

## Key Findings

### 🏆 Best Model: Gradient Boosting
- Test Accuracy: **90.17%**
- F1 Weighted: **0.9046**
- Recommended for deployment due to highest test accuracy

### 🔬 Most Important Features

| Rank | Feature    | RF Importance | Insight                              |
|------|-----------|--------------|--------------------------------------|
| 1    | persons    | 0.3322        | Capacity is the #1 decision factor   |
| 2    | safety     | 0.3171        | Safety is nearly as critical         |
| 3    | doors      | 0.0984        | Moderate structural influence        |
| 4    | maint      | 0.0963        | Maintenance cost matters             |
| 5    | buying     | 0.0920        | Purchase price has similar weight    |
| 6    | lug_boot   | 0.0640        | Least impactful feature              |

### 📌 Notable Observations

- **`persons` and `safety` together account for ~65% of predictive power** — cars with low capacity (2 persons) or low safety are almost always `unacc`
- The **`vgood` class** (only 7 instances) is the hardest to classify — all models struggle with it due to severe class imbalance
- **Random Forest achieves the best CV accuracy (91.53%)**, making it safer if generalization is the priority
- **Logistic Regression** achieves the highest F1-Macro (0.6345), making it best at handling imbalanced minority classes

---

## License

This project is licensed under the MIT License. The UCI Car Evaluation Dataset is publicly available for research and educational use.

---

## Acknowledgements

- Dataset: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Car+Evaluation)
- Bohanec, M. (1997). *Car Evaluation Database*. Faculty of Computer and Info. Sc., University of Ljubljana.
