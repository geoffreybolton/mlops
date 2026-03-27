from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def get_iris(test_size: float = 0.2, random_state: int = 42):
    """
    Load the Iris dataset and return a stratified train/test split.

    The dataset is fetched via `sklearn.datasets.load_iris`, then split
    into training and test sets using a stratified split to preserve class
    proportions.

    Args:
        test_size:
            Fraction of the full dataset to allocate to the test split (e.g.,
            0.2 gives an 80/20 train/test split).
        random_state:
            Seed for the random number generator, for reproducible splits.

    Returns:
        (X_train, y_train), (X_test, y_test), feature_names, target_names:
            - X_train, X_test: 2D arrays of feature values.
            - y_train, y_test: 1D arrays of class indices.
            - feature_names: Sequence of feature name strings.
            - target_names: Sequence of target/class name strings.
    """
    data = load_iris()
    X = data['data']
    y = data['target']
    feature_names = data['feature_names']
    target_names = data['target_names']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return (X_train, y_train), (X_test, y_test), feature_names, target_names
