# LMB Homework 1 – Machine Learning

This repository contains the implementation and evaluation of machine learning methods for Homework 1 of the Learning in Brain and Machine course.

The project is organized into two main parts: Breast Cancer Classification and EEG-Based Emotion Recognition.

## Project Overview

### Part 1 – Breast Cancer Classification

This part focuses on binary classification using the Wisconsin Breast Cancer dataset.

Implemented methods:
- Nearest Mean Classifier
- K-Nearest Neighbors (KNN)
- Gaussian Naive Bayes
- Parzen Window Classifier

Main steps:
- Dataset exploration and statistical analysis
- Feature visualization and correlation analysis
- Train/test splitting with stratification
- Feature standardization
- Model implementation and evaluation
- 5-Fold Stratified Cross-Validation
- Hyperparameter tuning using GridSearchCV
- Final evaluation on the held-out test set

### Final Test Set Results

The following results were obtained after hyperparameter tuning.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| KNN (k=9) | 0.973684 | 1.000000 | 0.928571 | 0.962963 |
| Parzen (bandwidth=1.0) | 0.964912 | 0.975000 | 0.928571 | 0.951220 |

The positive class for Precision, Recall, and F1-score is the malignant class (target = 0).

KNN with k=9 achieved the highest F1-score on the held-out test set among the two tuned models.

These results are experimental and do not establish clinical diagnostic performance.

### Part 2 – EEG-Based Emotion Recognition

Planned components:
- EEG data exploration and preprocessing
- Signal segmentation
- Hand-crafted feature extraction
- Feature selection using Mutual Information and F-test
- Classification using Decision Tree, LDA, SVM, and XGBoost
- Subject-wise Stratified 3-Fold Cross-Validation
- Evaluation using Macro F1-score
- Pretrained SingLEM feature extraction and comparison

## Repository Structure

```text
LMB-HW1-Machine-Learning/
├── data/
│   ├── breast_cancer/
│   └── eeg/
├── notebooks/
│   ├── 01_breast_cancer_exploration.ipynb
│   ├── 02_classical_classifiers.ipynb
│   └── 03_eeg_exploration.ipynb
├── src/
│   ├── breast_cancer/
│   ├── eeg/
│   └── utils/
├── results/
│   └── breast_cancer/
├── figures/
│   └── breast_cancer/
├── report/
├── docs/
│   └── methodology.md
├── README.md
├── requirements.txt
└── .gitignore
```

## Technologies

- Python 3.12
- NumPy
- Pandas
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- XGBoost
- Jupyter Notebook

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd LMB-HW1-Machine-Learning
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Reproducibility

Random states are specified in data splitting and cross-validation procedures where applicable.

The Breast Cancer experiments use stratified splitting to preserve class proportions.

## Project Status

- [x] Project structure and environment setup
- [x] Breast Cancer dataset exploration
- [x] Preprocessing
- [x] Four classical classification methods
- [x] Initial model comparison
- [x] Cross-validation experiments
- [x] Hyperparameter tuning for KNN and Parzen
- [x] Final test-set evaluation
- [x] Results and figures saved
- [ ] Final report preparation
- [ ] EEG-based emotion recognition
- [ ] Final project documentation and analysis
