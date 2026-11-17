# Methodology

## 1. Project Scope

This document describes the methodology used for the Breast Cancer Classification part of LMB Homework 1.

The objective is to implement, compare, and evaluate classical machine learning classifiers on the Wisconsin Breast Cancer dataset.

The EEG-Based Emotion Recognition part is a separate component and is not documented here as a completed experiment.

## 2. Dataset

The Wisconsin Breast Cancer dataset was loaded using `sklearn.datasets.load_breast_cancer`.

Dataset characteristics:
- Number of samples: 569
- Number of input features: 30
- Number of target classes: 2
- Missing values: 0

The dataset contains numerical features describing characteristics of cell nuclei.

### Target Encoding

The target variable was interpreted as follows:

- `0`: Malignant
- `1`: Benign

For the evaluation of malignant cases, class `0` was treated as the positive class.

## 3. Exploratory Data Analysis

The initial analysis included:
- Inspecting dataset dimensions and feature names.
- Examining the target class distribution.
- Checking for missing values.
- Reviewing feature statistics and distributions.
- Identifying the class imbalance.

The dataset contains:
- 212 malignant samples (37.26%)
- 357 benign samples (62.74%)

Because malignant cases are particularly important, Recall for class `0` was considered an important evaluation metric.

## 4. Data Preprocessing

The feature matrix `X` and target vector `y` were separated before model training.

The dataset was divided into training and test subsets using:

- Test size: 20%
- Random state: 42
- Stratification: enabled

Stratification preserves approximately the same class proportions in both subsets.

### Feature Scaling

`StandardScaler` was used to standardize numerical features.

The transformation was fitted on the training data and then applied to the test data. This prevents information from the test set from influencing the scaling parameters.

For cross-validation and hyperparameter tuning, scaling was included inside a scikit-learn Pipeline. Therefore, the scaler was fitted independently on each training fold.

## 5. Classification Algorithms

Four classical classification methods were implemented and evaluated.

### 5.1 Nearest Mean Classifier

This classifier calculates the mean feature vector of each class using the training data.

A new sample is assigned to the class whose mean vector has the smallest Euclidean distance from that sample.

### 5.2 K-Nearest Neighbors (KNN)

KNN classifies a sample according to the majority class among its `k` nearest training samples.

The initial experiment used `k = 5`.

Hyperparameter tuning was subsequently performed to select a better value of `k`.

### 5.3 Gaussian Naive Bayes

Gaussian Naive Bayes applies Bayes' theorem and models the distribution of each feature within each class using a Gaussian distribution.

It assumes conditional independence between features given the class.

### 5.4 Parzen Window Classifier

The Parzen Window classifier estimates class-conditional probability densities using kernel density estimation.

A Gaussian kernel was used. The bandwidth controls the smoothness of the estimated density.

The initial experiment used a bandwidth of `0.5`, followed by hyperparameter tuning.

## 6. Evaluation Metrics

The classifiers were evaluated using the following metrics:

- Accuracy: proportion of correctly classified samples.
- Precision: proportion of predicted positive cases that are actually positive.
- Recall: proportion of actual positive cases correctly identified.
- F1-score: harmonic mean of Precision and Recall.

For these metrics, malignant cases (`target = 0`) were defined as the positive class.

Confusion matrices were also generated to examine classification errors.

## 7. Cross-Validation

Stratified 5-fold cross-validation was performed on the training subset.

The folds preserve the class distribution.

A Pipeline containing `StandardScaler` and the classifier was used so that preprocessing was fitted separately within each training fold.

Accuracy, Precision, Recall, and F1-score were used to compare the models.

## 8. Hyperparameter Tuning

GridSearchCV was used to tune the hyperparameters of KNN and the Parzen Window classifier.

The optimization metric was F1-score for the malignant class (`target = 0`).

The best configurations obtained were:

| Model | Selected hyperparameter | Best cross-validation F1-score |
|---|---|---:|
| KNN | `n_neighbors = 9` | 0.951680 |
| Parzen Window | `bandwidth = 1.0` | 0.948052 |

The preprocessing step was included in each search Pipeline to avoid data leakage during cross-validation.

## 9. Final Test-Set Evaluation

The best estimators selected by GridSearchCV were evaluated on the held-out test subset.

The test set was not used for hyperparameter selection.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| KNN (k = 9) | 0.973684 | 1.000000 | 0.928571 | 0.962963 |
| Parzen (bandwidth = 1.0) | 0.964912 | 0.975000 | 0.928571 | 0.951220 |

These results describe performance on this particular test split and should not be interpreted as evidence of clinical suitability.

## 10. Reproducibility

The experiments were implemented in Python using the following libraries:

- NumPy
- pandas
- Matplotlib
- Seaborn
- SciPy
- scikit-learn

The random state was fixed at `42` for the train-test split and cross-validation configuration where applicable.

Results and figures were saved in the project's `results/breast_cancer/` and `figures/breast_cancer/` directories.

## 11. Current Scope and Limitations

The Breast Cancer Classification experiments include exploratory analysis, four classifier implementations, cross-validation, hyperparameter tuning for KNN and Parzen Window, and final test-set evaluation.

The EEG-Based Emotion Recognition component remains a separate project stage. No EEG classification results are claimed in this document.

The reported metrics are specific to the selected dataset split. Further validation on independent data would be necessary before making claims about real-world medical use.
