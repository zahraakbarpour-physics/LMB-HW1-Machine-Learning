# LMB Homework 1 – Machine Learning

This repository contains the implementation and evaluation of machine learning methods for the first homework assignment of Learning in Machine Learning (LMB).

The project includes two parts:
1. Breast cancer classification
2. EEG-based emotion recognition (planned)

## Part 1: Breast Cancer Classification

### Dataset

The breast cancer classification task uses the Wisconsin Breast Cancer dataset available through `sklearn.datasets`.

- Samples: 569
- Features: 30 numerical features
- Malignant samples (class 0): 212
- Benign samples (class 1): 357
- Missing values: None

### Exploratory Data Analysis

The exploratory analysis includes:

- Class distribution
- Feature distributions
- Pearson correlation matrix
- Identification of highly correlated feature pairs

A total of 21 feature pairs have an absolute Pearson correlation greater than 0.9. No features were removed based on correlation.

### Preprocessing

- Train/test split: 80% / 20%
- Random state: 42
- Stratified sampling
- Feature standardization using `StandardScaler`
- Scaling is fitted on training data only.
- During cross-validation, preprocessing is performed within each fold to prevent data leakage.

The training set contains 455 samples, and the test set contains 114 samples.

### Classification Methods

The following classifiers were implemented and evaluated:

1. Nearest Mean Classifier
2. K-Nearest Neighbors (KNN)
3. Gaussian Naive Bayes
4. Parzen Window Classifier with a Gaussian kernel

Nearest Mean, KNN, and Parzen Window were implemented from scratch. Gaussian Naive Bayes was implemented using scikit-learn.

### Cross-Validation

Five-fold Stratified Cross-Validation was used to evaluate the classifiers. The F1-score treats the malignant class (class 0) as the positive class.

| Model | Mean F1-score | Std. F1-score |
|---|---:|---:|
| Nearest Mean | 0.901794 | 0.025172 |
| KNN (k=5) | 0.949042 | 0.014601 |
| Gaussian Naive Bayes | 0.910604 | 0.038711 |
| Parzen (bandwidth=1.0) | 0.949393 | 0.020504 |

### Hyperparameter Optimization

Grid Search with five-fold stratified cross-validation was used to optimize KNN and Parzen Window classifiers.

| Model | Best Parameter | Best CV F1-score |
|---|---:|---:|
| KNN | k = 9 | 0.951680 |
| Parzen Window | bandwidth = 1.5 | 0.951595 |

The optimized models were then evaluated on the held-out test set.

### Final Test Results

The following metrics were obtained on the test set. The malignant class (class 0) is considered the positive class.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Nearest Mean | 0.938596 | 0.948718 | 0.880952 | 0.913580 |
| Gaussian Naive Bayes | 0.929825 | 0.904762 | 0.904762 | 0.904762 |
| KNN (Optimized, k=9) | **0.973684** | **1.000000** | 0.928571 | **0.962963** |
| Parzen (Optimized, bandwidth=1.5) | 0.956140 | 0.974359 | 0.904762 | 0.938272 |

### Confusion Matrices

Rows represent true labels and columns represent predicted labels. Class 0 is malignant and class 1 is benign.

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Nearest Mean | 70 | 2 | 5 | 37 |
| Gaussian Naive Bayes | 68 | 4 | 4 | 38 |
| KNN (Optimized) | 72 | 0 | 3 | 39 |
| Parzen (Optimized) | 71 | 1 | 4 | 38 |

KNN achieved the highest test accuracy and F1-score among the evaluated models. It correctly classified 111 of the 114 test samples, with three false negatives and no false positives.

These results describe performance on this particular test split and should not be interpreted as a clinical validation.

### Additional Experiments

The project also includes:

- KNN performance across different values of k
- Effect of training set size on model performance
- Effect of noise on classification performance
- Confusion matrix visualizations
- Cross-validation comparison

### Results and Figures

Generated CSV and text reports are stored in:

`results/breast_cancer/`

Generated figures are stored in:

`figures/breast_cancer/`

The results include classifier comparisons, cross-validation results, hyperparameter optimization, final test metrics, confusion matrices, and additional experiments.

## Part 2: EEG-Based Emotion Recognition

This part has not yet been implemented.

Planned work includes:

- EEG dataset exploration and preprocessing
- Feature extraction
- Classical machine learning classifiers
- Model evaluation and comparison

## Technologies

- Python 3.12
- NumPy
- Pandas
- Matplotlib
- Seaborn
- SciPy
- scikit-learn
- Jupyter Notebook

## Installation

Clone the repository:

```bash
git clone https://github.com/zahraakbarpour-physics/LMB-HW1-Machine-Learning.git
cd LMB-HW1-Machine-Learning
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn jupyter
```

## Reproducibility

The experiments use fixed random states where applicable to support reproducibility. The train/test split uses `random_state=42`, and cross-validation uses stratified folds with shuffling and a fixed random state.

## Project Status

- [x] Breast cancer dataset exploration
- [x] Data preprocessing
- [x] Classifier implementation and comparison
- [x] KNN hyperparameter experiments
- [x] Training-size and noise experiments
- [x] Cross-validation
- [x] Hyperparameter optimization
- [x] Final test-set evaluation
- [x] Results and figure generation
- [ ] Final documentation review
- [ ] EEG-based emotion recognition