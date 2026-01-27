"""
Visualization Utilities
=======================
Common plotting functions for the IDS project.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional, Tuple, Dict
import logging

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str] = ['Benign', 'Attack'],
    title: str = 'Confusion Matrix',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6)
):
    """
    Plot a confusion matrix heatmap.
    
    Args:
        cm: Confusion matrix array
        labels: Class labels
        title: Plot title
        save_path: Path to save the figure
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=labels,
        yticklabels=labels
    )
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved plot to {save_path}")
    
    plt.close()


def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc_score: float,
    model_name: str = 'Model',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6)
):
    """
    Plot ROC curve.
    
    Args:
        fpr: False positive rates
        tpr: True positive rates
        auc_score: AUC score
        model_name: Name of the model
        save_path: Path to save the figure
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved plot to {save_path}")
    
    plt.close()


def plot_multi_roc_curves(
    curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
):
    """
    Plot multiple ROC curves on the same figure.
    
    Args:
        curves: Dict of {model_name: (fpr, tpr, auc_score)}
        save_path: Path to save the figure
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    
    colors = plt.cm.tab10.colors
    for i, (name, (fpr, tpr, auc)) in enumerate(curves.items()):
        plt.plot(fpr, tpr, lw=2, color=colors[i % len(colors)],
                label=f'{name} (AUC = {auc:.4f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved plot to {save_path}")
    
    plt.close()


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 4)
):
    """
    Plot training history (loss and accuracy curves).
    
    Args:
        history: Dict with 'train_loss', 'val_loss', etc.
        save_path: Path to save the figure
        figsize: Figure size
    """
    n_plots = len(history)
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    
    if n_plots == 1:
        axes = [axes]
    
    for ax, (key, values) in zip(axes, history.items()):
        ax.plot(values)
        ax.set_title(key.replace('_', ' ').title())
        ax.set_xlabel('Epoch')
        ax.set_ylabel(key.split('_')[-1].title())
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved plot to {save_path}")
    
    plt.close()


def plot_feature_importance(
    importance: np.ndarray,
    feature_names: List[str],
    top_n: int = 20,
    title: str = 'Feature Importance',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
):
    """
    Plot feature importance bar chart.
    
    Args:
        importance: Feature importance values
        feature_names: Feature names
        top_n: Number of top features to show
        title: Plot title
        save_path: Path to save the figure
        figsize: Figure size
    """
    # Sort by importance
    indices = np.argsort(importance)[::-1][:top_n]
    
    plt.figure(figsize=figsize)
    plt.barh(range(top_n), importance[indices][::-1])
    plt.yticks(range(top_n), [feature_names[i] for i in indices][::-1])
    plt.xlabel('Importance')
    plt.title(title)
    plt.grid(True, alpha=0.3, axis='x')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved plot to {save_path}")
    
    plt.close()


def plot_attack_distribution(
    df: pd.DataFrame,
    label_col: str = 'Label',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6)
):
    """
    Plot attack type distribution.
    
    Args:
        df: DataFrame with labels
        label_col: Name of label column
        save_path: Path to save the figure
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    
    value_counts = df[label_col].value_counts()
    colors = ['#28a745' if 'BENIGN' in str(x).upper() else '#dc3545' for x in value_counts.index]
    
    plt.barh(range(len(value_counts)), value_counts.values)
    plt.yticks(range(len(value_counts)), value_counts.index)
    plt.xlabel('Count')
    plt.title('Attack Type Distribution')
    plt.grid(True, alpha=0.3, axis='x')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved plot to {save_path}")
    
    plt.close()


def plot_time_series(
    data: np.ndarray,
    timestamps: Optional[np.ndarray] = None,
    title: str = 'Time Series',
    ylabel: str = 'Value',
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 4)
):
    """
    Plot time series data.
    
    Args:
        data: Time series values
        timestamps: Optional timestamps
        title: Plot title
        ylabel: Y-axis label
        save_path: Path to save the figure
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    
    if timestamps is not None:
        plt.plot(timestamps, data)
    else:
        plt.plot(data)
    
    plt.title(title)
    plt.xlabel('Time')
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved plot to {save_path}")
    
    plt.close()
