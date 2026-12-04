
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC

from xgboost import XGBClassifier


def get_classifiers(random_state=42):
    """
    Create four classifiers for EEG emotion classification.

    All classifiers use class-balancing strategies:
    - Decision Tree: balanced class weights
    - LDA: equal class priors
    - SVM: balanced class weights
    - XGBoost: sample weights supplied during training
    """

    classifiers = {
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=random_state
        ),

        "LDA": LinearDiscriminantAnalysis(
            priors=[1/3, 1/3, 1/3]
        ),

        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            random_state=random_state
        ),

        "XGBoost": XGBClassifier(
            objective="multi:softmax",
            num_class=3,
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=-1
        )
    }

    return classifiers
