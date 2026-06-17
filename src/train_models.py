from pyexpat import model
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.utils import load_config, save_model
from src.data_loader import load_iris_data
from src.preprocess import preprocess_data

def initialize_models(config=None):
    """
    Initialize all models based on configuration.
    
    Parameters:
     config : dict, optional
        Configuration dictionary. If None, loads from config file.
    
    Returns:
    dict
        Dictionary of model_name: model_instance
    """
    if config is None:
        config = load_config()

    models = {}
    models_config = config.get('models', [])

    for model_config in models_config:
        if not model_config.get('enabled', True):
            continue

        model_name = model_config['name']
        params = model_config.get('params', {})

        if model_name == 'logistic_regression':
            models[model_name] = LogisticRegression(**params)
        elif model_name == 'knn':
            models[model_name] = KNeighborsClassifier(**params)
        elif model_name == 'decision_tree':
            params_clean = {k: (None if v == "null" else v) for k, v in params.items()}
            models[model_name] = DecisionTreeClassifier(**params_clean)
        elif model_name == 'svm':
            models[model_name] = SVC(**params)
        elif model_name == 'random_forest':
            params_clean = {k: (None if v == "null" else v) for k, v in params.items()}
            models[model_name] = RandomForestClassifier(**params_clean)
        elif model_name == 'naive_bayes':
            models[model_name] = GaussianNB(**params)
        else:
            print(f"Warning: Unknown model '{model_name}' skipped.")
    
    return models

def train_all_models(X_train, y_train, config=None, save=True):
    """
    Train all models on the training data.
    
    Parameters:
    X_train : array-like
        Training feature matrix
    y_train : array-like
        Training target vector
    config : dict, optional
        Configuration dictionary. If None, loads from config file.
    save : bool, default True
        Whether to save trained models
    
    Returns:
    dict
        Dictionary of model_name: trained_model
    """
    if config is None:
        config = load_config()

    print("Training models...")

    models = initialize_models(config)

    trained_models = {}
    train_scores = {}

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        y_train_pred = model.predict(X_train)
        train_acc = accuracy_score(y_train, y_train_pred)
        train_scores[model_name] = train_acc

        trained_models[model_name] = model

        print(f"  Training Accuracy: {train_acc:.4f}")

        if save:
            models_dir = config.get('paths', {}).get('models_dir', 'models')
            save_model(model, f"{model_name}_default", models_dir)

    print("\nTraining Summary:")
    for model_name, score in train_scores.items():
        print(f"{model_name:20s}: {score:.4f}")

    return trained_models, train_scores

if __name__ == '__main__':
    config = load_config()

    print("Loading data...")
    X, y, feature_names, target_names, df = load_iris_data()

    print("\nPreprocessing data...")
    processed_data = preprocess_data(X, y, config)

    print("\nTraining models...")
    trained_models, train_scores = train_all_models(
        processed_data['X_train'],
        processed_data['y_train'],
        config,
        save=True
    )
    
    print("\n" + "="*60)
    print("All models trained successfully!")
    print("="*60)