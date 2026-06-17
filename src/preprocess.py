import sys
from pathlib import Path
import random
from matplotlib.pylab import random_sample
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import test

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.utils import load_config

def split_data(X, y, test_size=0.2, random_state=42, stratify=True):
    """
    Split data into training and testing sets.
    
    Parameters:
    X : array-like
        Feature matrix
    y : array-like
        Target vector
    test_size : float, default 0.2
        Proportion of dataset to include in test split
    random_state : int, default 42
        Random seed for reproducibility
    stratify : bool, default True
        Whether to maintain class distribution
    
    Returns:
    tuple
        X_train, X_test, y_train, y_test
    """
    stratify_param = y if stratify else None

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify_param, shuffle=True)

    print("Data Splitting")
    
    print(f"\nTraining set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
    print(f"Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")

    if stratify :
        print("\nClass distribution in training set:")
        unique, counts = np.unique(y_train, return_counts=True)
        for cls, count in zip(unique, counts):
            print(f"  Class {cls}: {count} samples ({count/len(y_test)*100:.1f}%)")

    return X_train, X_test, y_train, y_test

def scale_features(X_train, X_test, scaler_type='standard'):
    """
    Scale features using StandardScaler or MinMaxScaler.
    
    Parameters:
    X_train : array-like
        Training feature matrix
    X_test : array-like
        Test feature matrix
    scaler_type : str, default "standard"
        Type of scaler: "standard" or "minmax"
    
    Returns:
    tuple
        (X_train_scaled, X_test_scaled, scaler)
    """
    if scaler_type.lower() == 'standard':
        scaler = StandardScaler()
    elif scaler_type.lower() == 'minimax':
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaler type: {scaler_type}. Use 'standard or 'minimax'")
    
    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    print(f"\nFEATURE SCALING ({scaler_type.upper()})")
    print(f"\nTraining data shape: {X_train_scaled.shape}")
    print(f"Test data shape: {X_test_scaled.shape}")
    print(f"\nTraining data - Mean: {X_train_scaled.mean(axis=0).round(2)}")

    return X_train_scaled, X_test_scaled, scaler

def preprocess_data(X, y, config=None):
    """
    Complete preprocessing pipeline.
    
    Parameters:
    X : array-like
        Feature matrix
    y : array-like
        Target vector
    config : dict, optional
        Configuration dictionary. If None, loads from config file.
    
    Returns:
    dict
        Dictionary containing all preprocessed data and scaler
    """
    if config is None:
        config = load_config()

    data_config = config.get('data', {})
    preprocess_config = config.get('preprocessing', {})

    X_train, X_test, y_train, y_test = split_data(
        X, y,
        test_size=data_config.get('random_state', 42),
        stratify=data_config.get('stratify', True)
    )

    scaler = None
    if preprocess_config.get('scale_features', False):
        X_train, X_test, scaler = scale_features(
            X_train, X_test,
            scaler_type=preprocess_config.get('scaler_type', 'standard')
        )
    
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler
    }

if __name__ == "__main__":
    config = load_config()

    from sklearn.datasets import load_iris
    iris = load_iris()
    X, y = iris.data, iris.target

    processed_data = preprocess_data(X, y, config)

    print("\nPreprocessing complete!")
    print(f"X_train shape: {processed_data['X_train'].shape}")
    print(f"X_test shape: {processed_data['X_test'].shape}")