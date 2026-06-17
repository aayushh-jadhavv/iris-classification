import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from pathlib import Path
import sys

# Add parent directory to path for imports
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.utils import load_config

def load_iris_data():
    """
    Load the Iris Dataset.

    Returns:
    tuple
        (X, y, feature_names, target_names, df)
        - X: Feature matrix (numpy array)
        - y: Target vector (numpy array)
        - feature_names: List of feature names
        - target_names: List of class names
        - df: DataFrame with all data
    """

    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    df = pd.DataFrame(X, columns=feature_names)
    df['species'] = y
    df['species_name'] = [target_names[i] for i in y]

    return X, y, feature_names, target_names, df

def explore_data(df, feature_names, target_names):
    """
    Perform basic data exploration.
    
    Parameters:
    df : pd.DataFrame
        DataFrame containing the data
    feature_names : list
        List of feature column names
    target_names : list
        List of class names
    """

    print("Data Exploration")

    print("\n1. Dataset Info.")
    print(f"    Shape: {df.shape}")
    print(f"    Columns: {list(df.columns)}")

    print("\n2. First 5 rows: ")
    print(df.head())

    print("\n3. Data types: ")
    print(df.dtypes)

    print("\n4. Missing Values: ")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("    No missing values found!")
    else:
        print(missing[missing > 0])

    print("\n5. Summary Statistics: ")
    print(df[feature_names].describe())

    print("\n6. Class Distribution: ")
    print(df['species'].value_counts().sort_index())

    print("\n7. Class Distribution (Percentage):")
    print(df['species'].value_counts(normalize=True).sort_index() * 100)

if __name__ == "__main__":
    config = load_config()

    X, y, feature_names, target_names, df = load_iris_data()

    explore_data(df, feature_names, target_names)

    from src.utils import ensure_dir
    ensure_dir("data")
    df.to_csv("data/iris_processed.csv", index=False)
    print("\nProcessed data saved to: data/iris_processed.csv")
