import os
import yaml
from pathlib import Path
import json
import joblib
from datetime import datetime

def load_config(config_path="config/config.yaml"):
    """
    Load configuration from YAML file.

    Parameters:
    config_path : str
        Path to the configuration file
    
    Returns:
    dict
        Configuration dictionary
    """

    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def ensure_dir(dir_path):
    """
    Create directory if it doesn't exist.

    Parameters:
    dir_path : str or Path
        Directory path to create
    """
    Path(dir_path).mkdir(parents=True, exist_ok=True)

def save_metrics(metrics_dict, filename, metrics_dir="results/metrics"):
    """
    Save evaluation metrics to JSON file.
    
    Parameters:
    metrics_dict : dict
        Dictionary containing metrics
    filename : str
        Name of the output file (without extension)
    metrics_dir : str
        Directory to save metrics
    """
    ensure_dir(metrics_dir)
    file_path = os.path.join(metrics_dir, f"{filename}.json")
    
    # Convert numpy types to native Python types for JSON serialization
    def convert_numpy_types(obj):
        if isinstance(obj, dict):
            return {key: convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        elif hasattr(obj, 'item'):
            return obj.item()
        elif hasattr(obj, 'tolist'):
            return obj.tolist()
        return obj
    
    metrics_dict_serializable = convert_numpy_types(metrics_dict)
    
    with open(file_path, 'w') as f:
        json.dump(metrics_dict_serializable, f, indent=4)
    print(f"Metrics saved to: {file_path}")
    return file_path

def save_model(model, model_name, model_dir="models"):
    """
    Save a trained model to disk.

    Parameters:
    model : object
        Trained model to save
    model_name : str
        Name of the model file
    model_dir : str, optional
        Directory to save the model in (default: "models")

    Returns:
    str
        Path to the saved model file
    """
    ensure_dir(model_dir)
    model_path = os.path.join(model_dir, f"{model_name}.pkl")
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")
    return model_path

def load_model(model_name, model_dir="models"):
    """
    Load a saved model from disk.
    
    Parameters:
    model_name : str
        Name of the model file
    model_dir : str, optional
        Directory where the model is saved (default: "models")

    Returns:
    object
        Loaded model
    """
    model_path = os.path.join(model_dir, f"{model_name}.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = joblib.load(model_path)
    print(f"Model loaded from: {model_path}")
    return model

def get_timestamp():
    """
    Get current timestamp as a string in the format DDMMYYYY_HHMMSS.
    
    Returns:
    str
        Current timestamp
    """
    return datetime.now().strftime("%d%m%Y_%H%M%S")
