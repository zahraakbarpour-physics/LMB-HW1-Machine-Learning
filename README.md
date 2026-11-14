@'
# LMB Homework 1 – Machine Learning

This repository contains the implementation and evaluation of the methods required for Homework 1 of the Learning in Brain and Machine course.

## Project Overview

The project consists of two main parts:

### Part 1 – Breast Cancer Classification
- Dataset exploration and visualization
- Data preprocessing and normalization
- Implementation of KNN
- Implementation of Nearest Mean
- Implementation of Gaussian Naive Bayes
- Implementation of Parzen Window
- Evaluation using Accuracy and F1-score
- Experiments with different training sizes and noise levels

### Part 2 – EEG-Based Emotion Recognition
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
├── notebooks/
├── src/
├── results/
├── figures/
├── report/
├── docs/
├── README.md
├── requirements.txt
└── .gitignore