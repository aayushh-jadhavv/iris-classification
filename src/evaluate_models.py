import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils import (load_config, load_model, ensure_dir, save_metrics)

def evaluate_model(model, X_test, y_test, target_names=None):
    """
    Evaluate a single model and return all metrics.
    
    Parameters:
    model : object
        Trained model
    X_test : array-like
        Test feature matrix
    y_test : array-like
        True test labels
    target_names : list, optional
        List of class names for reporting
    
    Returns:
    dict
        Dictionary containing all evaluation metrics
    """
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'confusion_matrix': cm.tolist()
    }

    if target_names is not None:
        report = classification_report(
            y_test, y_pred, target_names=target_names, output_dict=True, zero_division=0
        )
        metrics['classification_report'] = report

    return metrics, y_pred

def plot_confusion_matrix(y_test, y_pred, model_name, target_names, save_path=None):
    """
    Plot confusion matrix for a model.
    
    Parameters:
    y_test : array-like
        True labels
    y_pred : array-like
        Predicted labels
    model_name : str
        Name of the model
    target_names : list
        List of class names
    save_path : str, optional
        Path to save the plot
    """
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=target_names,
        yticklabels=target_names
    )
    plt.title(f"Confusion Matrix - {model_name.replace("_", " ").title()}", fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")

    plt.show()

def compare_models_accuracy(model_scores, save_path=None):
    """
    Create a bar chart comparing model accuracies.
    
    Parameters:
    model_scores : dict
        Dictionary of model_name: accuracy_score
    save_path : str, optional
        Path to save the plot
    """
    models = list(model_scores.keys())
    scores = list(model_scores.values())

    plt.figure(figsize=(12, 6))
    bars = plt.bar(models, scores, color='steelblue', alpha=0.7, edgecolor='black')

    for bar, score in zip(bars, scores):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, height, f'{score:.4f}', ha='center', va='bottom', fontweight='bold')

    plt.title('Model Comparison - Accuracy Scores', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Model', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.ylim([0, 1.1])
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', )
        print(f"Comparison chart saved to: {save_path}")
    
    plt.show()

def evaluate_all_models(trained_models, X_test, y_test, target_names, config=None, save=True):
    """
    Evaluate all trained models.
    
    Parameters:
    trained_models : dict
        Dictionary of model_name: trained_model
    X_test : array-like
        Test feature matrix
    y_test : array-like
        True test labels
    target_names : list
        List of class names
    config : dict, optional
        Configuration dictionary. If None, loads from config file.
    save : bool, default True
        Whether to save metrics and plots
    
    Returns:
    dict
        Dictionary containing all evaluation results
    """
    if config is None:
        config = load_config()

    print("Evaluating Models...")

    results = {}
    all_metrics = {}
    all_scores = {}

    paths = config.get('paths', {})
    figures_dir = paths.get('figures_dir', 'results/figures')
    metrics_dir = paths.get('metrics_dir', 'results/metrics')

    if save:
        ensure_dir(figures_dir)
        ensure_dir(metrics_dir)

    print(trained_models.keys())

    for model_name, model in trained_models.items():
        print(f"\nEvaluating {model_name}...")

        metrics, y_pred = evaluate_model(model, X_test, y_test, target_names)

        results[model_name] = {
            'metrics': metrics,
            'predictions': y_pred
        }

        all_metrics[model_name] = metrics
        all_scores[model_name] = metrics['accuracy']

        print(f"    Accuracy:  {metrics['accuracy']:.4f}")
        print(f"    Precision: {metrics['precision']:.4f}")
        print(f"    Recall:    {metrics['recall']:.4f}")
        print(f"    F1-score:  {metrics['f1']:.4f}")

        if save:
            cm_path = f"{figures_dir}/confusion_matrix_{model_name}.png"
            plot_confusion_matrix(y_test, y_pred, model_name, target_names, cm_path)

        if save:
            save_metrics(metrics, f"{model_name}_metrics", metrics_dir)

    print("\n\nModel Comparison (Accuracy):")
    sorted_scores = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
    for model_name, score in sorted_scores:
        print(f"{model_name:20s}: {score:.4f}")

    if save:
        compare_path = f"{figures_dir}/model_comparison.png"
        compare_models_accuracy(all_scores, compare_path)

    if save:
        save_metrics(all_metrics, "all_models_metrics", metrics_dir)

    return results
    
if __name__ == "__main__":
    config = load_config()

    from src.data_loader import load_iris_data
    X, y, feature_names, target_names, df = load_iris_data()

    from src.preprocess import preprocess_data
    processed_data = preprocess_data(X, y, config)

    from src.train_models import train_all_models
    print("Training models...")
    trained_models, train_scores = train_all_models(
        processed_data['X_train'],
        processed_data['y_train'],
        target_names,
        config,
        save=True
    )

    print("\nEvaluating models...")
    results = evaluate_all_models(
        trained_models,
        processed_data['X_test'],
        processed_data['y_test'],
        target_names,
        config,
        save=True
    )
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE!")
    print("="*60)
