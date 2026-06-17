from random import sample
import numpy as np
import sys
from pathlib import Path
import os
import joblib

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.utils import load_config, load_model
from src.preprocess import preprocess_data
from src.data_loader import load_iris_data

def predict_single(model, X, scaler=None, target_names=None):
    """
    Make prediction for a single sample or array of samples.
    
    Parameters:
    model : object
        Trained model
    X : array-like
        Feature array (can be single sample or multiple samples)
    scaler : object, optional
        Fitted scaler for preprocessing
    target_names : list, optional
        List of class names
    
    Returns:
    array or int
        Predicted class(es)
    str or list
        Predicted class name(s)
    """
    X = np.array(X)
    if X.ndim == 1:
        X = X.reshape(1, -1)

    if scaler is not None:
        X = scaler.transform(X)

    predictions = model.predict(X)
    probabilities = None

    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(X)

    if target_names is not None:
        if len(predictions) == 1:
            pred_name = target_names[predictions[0]]
            return predictions[0], pred_name, probabilities[0] if probabilities is not None else None
        else:
            pred_names = [target_names[pred] for pred in predictions]
            return predictions, pred_names, probabilities
        
    if len(predictions) == 1:
        return predictions[0], None, probabilities[0] if probabilities is not None else None
    
    return predictions, None, probabilities

def predict_interactive():
    """
    Interactive function to make predictions on new data.
    """

    print("IRIS CLASSIFICATION - INTERACTIVE PREDICTION")

    config = load_config()

    X, y, feature_names, target_names, df = load_iris_data()

    models_dir = config.get('paths', {}).get('models_dir', 'models')
    
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.pkl')]

    if not model_files:
        print("No trained models found! Please train models first.")
        return

    print("\nAvailable models:")
    for i, model_file in enumerate(model_files, 1):
        print(f"    {i}.{model_file}")
    
    model_index = int(input("Enter model index to use: "))

    model_path = os.path.join(models_dir, model_files[model_index])
    print(f"\nUsing model: {model_files[model_index]}")

    try:
        model = load_model(model_files[model_index].replace('.pkl', ''), models_dir)
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    scaler = None
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    if os.path.exists(scaler_path):
        
        scaler = joblib.load(scaler_path)
        print("Scaler loaded.")

    print("\nEnter flower measurements:")
    print("(Sepal Length, Sepal Width, Petal Length, Petal Width)")

    try:
        sepal_length = float(input("Sepal Length (cm): "))
        sepal_width = float(input("Sepal Width (cm): "))
        petal_length = float(input("Petal Length (cm): "))
        petal_width = float(input("Petal Width (cm): "))

        sample = [sepal_length, sepal_width, petal_length, petal_width]

        pred_class, pred_name, probabilities = predict_single(model, sample, scaler, target_names)

        print("\nPrediction Result: ")
        print(f"Predicted Class: {pred_class}")
        print(f"Predicted Species: {pred_name}")

        if probabilities is not None:
            print("\nClass Probabilities:")
            for i, (cls, prob) in enumerate(zip(target_names, probabilities)):
                print(f"  {cls:15s}: {prob:.4f}({prob*100:.2f}%)")

    except ValueError:
        print("Error: please enter valid numbers.")
    except Exception as e:
        print(f"Error: {e}")

def predict_from_array(X, model_name=None, config=None):
    """
    Make predictions from an array of samples.
    
    Parameters:
    X : array-like
        Feature matrix (n_samples, n_features)
    model_name : str, optional
        Name of the model to use. If None, uses first available.
    config : dict, optional
        Configuration dictionary
    
    Returns:
    array
        Predictions
    """
    if config is None:
        config = load_config()

        models_dir = config.get('paths', {}).get('models_dir', 'models')

    if model_name is None:
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.pkl')]
        if not model_files:
            raise FileNotFoundError("No trained models found!")
        model_name = model_files[0].replace('.pkl', '') # taking first model in directory

    model = load_model(model_name, models_dir)

    scaler = None
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)

    X_dummy, y_dummy, feature_names, target_names, df_dummy = load_iris_data()

    predictions, pred_names, probabilities = predict_single(model, X, scaler, target_names)

    return predictions, pred_names, probabilities

if __name__ == "__main__":
    predict_interactive()

    print("\n"+ "="*60)
    print("BATCH PREDICTION EXAMPLE")
    print("="*60)

    X, y, feature_names, target_names, df = load_iris_data()
    processed_data = preprocess_data(X, y, load_config())

    predictions, pred_names, probabilities = predict_from_array(processed_data['X_test'][:5])

    print("\nPredictions for first 5 test samples: ")
    for i, (true_label, pred, pred_name) in enumerate(zip(processed_data['y_test'][:5], predictions, pred_names)):
        match = "✓" if true_label == pred else "✕"
        print(f"Sample {i+1}: True={target_names[true_label]}, "f"Predicted={pred_name} {match}")