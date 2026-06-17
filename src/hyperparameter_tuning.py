import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.utils import load_config, save_model
from src.data_loader import load_iris_data
from src.preprocess import preprocess_data
from src.train_models import initialize_models, train_all_models

def tune_hyperparameters(model, param_grid, X_train, y_train, config=None, use_random_search=False):
    """
    Tune hyperparameters for a model using GridSearchCV or RandomizedSearchCV.
    
    Parameters:
    model : object
        Model instance to tune
    param_grid : dict
        Dictionary of hyperparameters to search
    X_train : array-like
        Training feature matrix
    y_train : array-like
        Training target vector
    config : dict, optional
        Configuration dictionary. If None, loads from config file.
    use_random_search : bool, default False
        If True, uses RandomizedSearchCV. Otherwise uses GridSearchCV.
    
    Returns:
    object
        Best model found during tuning
    dict
        Best hyperparameters
    float
        Best cross-validation score
    """

    if config is None:
        config = load_config()

    tuning_config = config.get('hyperparameter_tuning', {})
    cv = tuning_config.get('cv_folds', 5)
    scoring = tuning_config.get('scoring', "accuracy")
    n_jobs = tuning_config.get('n_jobs', -1)

    param_grid_clean = {}
    for key, val in param_grid.items():
        if isinstance(val, list):
            param_grid_clean[key] = [None if v == "null" else v for v in val]
        else:
            param_grid_clean[key] = None if val == "null" else val

    if use_random_search:
        search = RandomizedSearchCV(
            model, param_grid_clean, cv, scoring, n_jobs,
            random_state=42, n_iter=50
        )
    else:
        search = GridSearchCV(model, param_grid_clean, cv=cv, scoring=scoring, n_jobs=n_jobs)

    print(f"Tuning hyperparameters (CV={cv})...")
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    best_params = search.best_params_
    best_score = search.best_score_

    return best_model, best_params, best_score

def tune_all_models(trained_models, X_train, y_train, config=None, save=True):
    """
    Tune hyperparameters for all models.
    
    Parameters:
    trained_models : dict
        Dictionary of model_name: trained_model
    X_train : array-like
        Training feature matrix
    y_train : array-like
        Training target vector
    config : dict, optional
        Configuration dictionary. If None, loads from config file.
    save : bool, default True
        Whether to save tuned models
    
    Returns:
    dict
        Dictionary of model_name: (best_model, best_params, best_score)
    """
    if config is None:
        config = load_config()

    if not config.get('hyperparameter_tuning', {}).get('enabled', True):
        print("Hyperparameter tuning is disabled in config.")
        return {}
    
    print("HYPERPARAMETER TUNING")

    tuning_config = config.get('hyperparameter_tuning', {})
    param_grids = tuning_config.get('grids', {})

    tuned_models = {}

    for model_name, model in trained_models.items():
        if model_name not in param_grids:
            print(f"\nNo parameter grid found for {model_name}, skipping...")
            continue

        print(f"\nTuning {model_name}...")
        param_grid = param_grids[model_name]

        try:
            best_model, best_params, best_score = tune_hyperparameters(model, param_grid, X_train, y_train, config)

            tuned_models[model_name] = {
                'model': best_model,
                'params': best_params,
                'cv_score': best_score
            }

            print(f"  Best CV Score: {best_score:.4f}")
            print(f"  Best Parameters: {best_params}")

            y_train_pred = best_model.predict(X_train)
            train_acc = accuracy_score(y_train, y_train_pred)
            print(f"  Training Accuracy: {train_acc:.4f}")

            if save:
                models_dir = config.get('paths', {}).get('models_dir', 'models')
                save_model(best_model, f"{model_name}_tuned", models_dir)
        except Exception as e:
            print(f"    Error tuning {model_name}: {str(e)}")
            continue

    print("Tuning Summary:")
    for model_name, result in tuned_models.items():
        print(f"{model_name:.20s}: CV Score = {result['cv_score']:.4f}")

    return tuned_models
    
if __name__ == '__main__':
    config = load_config()

    X, y, feature_names, target_names, df = load_iris_data()

    processed_data = preprocess_data(X, y, config)

    print("Training baseline models")
    trained_models, train_scores = train_all_models(processed_data['X_train'], processed_data['y_train'], config, save=True)

    print("\nTuning hyperparameters...")
    tuned_models = tune_all_models(trained_models, processed_data['X_train'], processed_data['y_train'], config, save=True)

    print("\n"+"="*60)
    print("HYPERPARAMETER TUNING COMPLETE!")
    print("="*60)
