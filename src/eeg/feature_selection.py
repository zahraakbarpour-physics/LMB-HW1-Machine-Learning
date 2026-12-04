
from sklearn.feature_selection import (
    SelectKBest,
    mutual_info_classif,
    f_classif
)


def get_feature_selectors(k=20, random_state=42):
    """
    Create the two feature selection methods required
    for EEG emotion classification.

    Parameters
    ----------
    k : int
        Number of features to select.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Dictionary containing the feature selection methods.
    """

    selectors = {
        "Mutual Information": SelectKBest(
            score_func=lambda X, y: mutual_info_classif(
                X, y, random_state=random_state
            ),
            k=k
        ),

        "F-test": SelectKBest(
            score_func=f_classif,
            k=k
        )
    }

    return selectors
