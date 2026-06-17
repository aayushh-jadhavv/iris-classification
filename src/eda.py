from re import M
from tkinter import N
from glm import project
from itsdangerous import NoneAlgorithm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.utils import load_config, ensure_dir
from src.data_loader import load_iris_data

def plot_pairplot(df, feature_names, target_column='species_name', save_path=None):
    """
    Create a pair plot of all features colored by class.
    
    Parameters:
    df : pd.DataFrame
        DataFrame containing the data
    feature_names : list
        List of feature column names
    target_column : str
        Name of the target column
    save_path : str, optional
        Path to save the plot
    """
    print("Creating pair plot...")
    pair_plot = sns.pairplot(
        df, vars=feature_names, hue=target_column, diag_kind='hist', markers=['o', 's', '^'], height=2.5
    )
    plt.suptitle("Pair Plot - Iris Dataset", y=1.02, fontsize=16, fontweight='bold')

    if save_path:
        pair_plot.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Pair plot saved to: {save_path}")

    plt.show()

def plot_feature_distributions(df, feature_names, target_column='species_name', save_path=None):
    """
    Plot distribution of each feature by class.
    
    Parameters:
    df : pd.DataFrame
        DataFrame containing the data
    feature_names : list
        List of feature column names
    target_column : str
        Name of the target column
    save_path : str, optional
        Path to save the plot
    """
    n_features = len(feature_names)
    n_cols = 2
    n_rows = (n_features + 1) // 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5*n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_features == 1 else axes

    for i, feature in enumerate(feature_names):
        ax = axes[i]
        for species in df[target_column].unique():
            species_data = df[df[target_column] == species][feature]
            ax.hist(species_data, alpha=0.7, label=species, bins=15, edgecolor='black')

        ax.set_xlabel(feature.replace('_', ' ').title(), fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'Distribution of {feature.replace("_", " ").title()}', 
                    fontweight='bold', fontsize=12)
        ax.legend()
        ax.grid(alpha=0.3)

    for i in range(n_features, len(axes)):
        axes[i].axis('off')
        
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature distributions saved to: {save_path}")
    
    plt.show()

def plot_boxplots(df, feature_names, target_column='species_name', save_path=None):
    """
    Create box plots for each feature by class.
    
    Parameters:
    df : pd.DataFrame
        DataFrame containing the data
    feature_names : list
        List of feature column names
    target_column : str
        Name of the target column
    save_path : str, optional
        Path to save the plot
    """
    n_features = len(feature_names)
    n_cols = 2
    n_rows = (n_features + 1) // 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5*n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_features == 1 else axes

    for i, feature in enumerate(feature_names):
        ax = axes[i]
        df_melted = pd.melt(
            df, id_vars=[target_column], value_vars=[feature], var_name='Feature', value_name='Value'
        )
        sns.boxplot(data=df_melted, x=target_column, y='Value', ax=ax)
        ax.set_title(f'{feature.replace('_', ' ').title()} by species', fontweight='bold', fontsize=12)
        ax.set_xlabel('Species', fontsize=11)
        ax.set_ylabel(feature.replace('_', ' ').title(), fontsize=11)
        ax.tick_params(axis='x', rotation=45)

    for i in range(n_features, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Box plots saved to: {save_path}")

    plt.show()

def plot_correlation_heatmap(df, feature_names, save_path=None):
    """
    Create correlation heatmap of features.
    
    Parameters:
    df : pd.DataFrame
        DataFrame containing the data
    feature_names : list
        List of feature column names
    save_path : str, optional
        Path to save the plot
    """
    correlation_matrix = df[feature_names].corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8}, vmin=-1, vmax=1
    )
    plt.title("Feature Correlation Heatmap", fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Correlation heatmap saved to: {save_path}")

    plt.show()

def plot_feature_importance_by_class(df, feature_names, target_column='species_name', save_path=None):
    """
    Plot mean feature values for each class.
    
    Parameters:
    df : pd.DataFrame
        DataFrame containing the data
    feature_names : list
        List of feature column names
    target_column : str
        Name of the target column
    save_path : str, optional
        Path to save the plot
    """
    means = df.groupby(target_column)[feature_names].mean()

    x = np.arange(len(feature_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, species in enumerate(means.index):
        offset = (i - 1) * width
        ax.bar(x + offset, means.loc[species], width, label=species, alpha=0.8, edgecolor='black')

    ax.set_xlabel('Features', fontsize=12)
    ax.set_ylabel('Mean Value', fontsize=12)
    ax.set_title('Mean Feature Values by Species', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f.replace('_', ' ').title() for f in feature_names], rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to: {save_path}")

    plt.show()

def perform_eda(config=None, save_plots=True):
    """
    Perform complete exploratory data analysis.
    
    Parameters:
    config : dict, optional
        Configuration dictionary. If None, loads from config file.
    save_plots : bool, default True
        Whether to save all plots
    """
    if config is None:
        config = load_config()

    print("EXPLORATORY DATA ANALYSIS")

    X, y, feature_names, target_names, df = load_iris_data()

    viz_config = config.get('visualization', {})
    style = viz_config.get('style', 'whitegrid')
    palette = viz_config.get('palette', 'husl')

    sns.set_style(style)
    sns.set_palette(palette)

    figures_dir = config.get('paths', {}).get('figures_dir', 'results/figures')
    if save_plots:
        ensure_dir(figures_dir)

    print("\nSummary Statistics by Class: ")
    print(df.groupby('species_name')[feature_names].describe())

    print("\n\nCreating Visualizations...")

    plot_pairplot(df, feature_names, save_path=(None if not save_plots else f"{figures_dir}/pairplot.png"))

    plot_feature_distributions(df, feature_names, save_path=(None if not save_plots else f"{figures_dir}/feature_distributions.png"))

    plot_boxplots(df, feature_names, save_path=(None if not save_plots else f"{figures_dir}/boxplots.png"))

    plot_correlation_heatmap(df, feature_names, save_path=(None if not save_plots else f"{figures_dir}/correlation_heatmap.png"))

    plot_feature_importance_by_class(df, feature_names, save_path=(None if not save_plots else f"{figures_dir}/feature_importance.png"))

    print("\n\nEDA Completed.")

if __name__ == "__main__":
    perform_eda()