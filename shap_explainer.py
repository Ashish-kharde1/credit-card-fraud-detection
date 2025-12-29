"""SHAP-based explainability module for the fraud detection model.

This module provides transparent, human-interpretable insights into individual
fraud predictions by calculating SHAP values. It explains which features
most strongly contributed to a transaction being classified as fraudulent or legitimate.

SHAP (SHapley Additive exPlanations) values provide a theoretically sound approach
to model explainability based on cooperative game theory, ensuring fair feature
contribution attribution.
"""

from __future__ import annotations

import pickle
import warnings
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import shap
import streamlit as st

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


def load_model(model_path: str = 'lgb_model.pkl'):
    """Load the trained LightGBM model."""
    try:
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Model file '{model_path}' not found.")


@st.cache_resource
def get_shap_explainer(_model, background_data: pd.DataFrame = None, num_samples: int = 100):
    """
    Create and cache a SHAP explainer for the model.
    
    Args:
        _model: LightGBM model object (underscore prefix tells Streamlit not to hash it)
        background_data: Background dataset for SHAP explainer (uses model summary samples if None)
        num_samples: Number of background samples to use (if background_data is provided)
    
    Returns:
        TreeExplainer object
    """
    try:
        # For LightGBM, we use the TreeExplainer which is fast and efficient
        # It doesn't require background data but we can provide summary data if available
        if background_data is not None and len(background_data) > 0:
            # Sample background data to speed up computation (SHAP is fast but more data = more accurate)
            sample_size = min(num_samples, len(background_data))
            sampled_background = background_data.sample(n=sample_size, random_state=42)
            explainer = shap.TreeExplainer(_model, data=sampled_background)
        else:
            # TreeExplainer for LightGBM doesn't require background data
            explainer = shap.TreeExplainer(_model)
        return explainer
    except Exception as e:
        raise RuntimeError(f"Failed to create SHAP explainer: {str(e)}")


def compute_shap_values(explainer: shap.TreeExplainer, instance: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute SHAP values for a single instance.
    
    Args:
        explainer: SHAP TreeExplainer object
        instance: Single row DataFrame with features
    
    Returns:
        Tuple of (shap_values, base_value)
    """
    try:
        shap_values = explainer.shap_values(instance)
        base_value = explainer.expected_value
        
        # For binary classification, shap_values is a list of two arrays (one per class)
        # We want the SHAP values for the positive class (fraud)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Class 1: Fraud
            base_value = base_value[1]
        
        return shap_values, base_value
    except Exception as e:
        raise RuntimeError(f"Failed to compute SHAP values: {str(e)}")


def get_feature_importance_dict(
    shap_values: np.ndarray,
    instance: pd.DataFrame,
    base_value: float
) -> Dict[str, float]:
    """
    Create a dictionary of features ranked by their absolute SHAP value contribution.
    
    Args:
        shap_values: SHAP values array
        instance: Feature DataFrame (single row)
        base_value: Base value (expected model output)
    
    Returns:
        Dictionary with feature names as keys and SHAP values as values
    """
    feature_importance = {}
    for idx, col in enumerate(instance.columns):
        feature_importance[col] = float(shap_values[0, idx]) if shap_values.ndim > 1 else float(shap_values[idx])
    
    return feature_importance


def generate_explanation_text(
    prediction_proba: float,
    shap_values: np.ndarray,
    instance: pd.DataFrame,
    base_value: float,
    top_n: int = 5
) -> str:
    """
    Generate human-readable explanation of the prediction.
    
    Args:
        prediction_proba: Model's fraud probability prediction
        shap_values: SHAP values
        instance: Feature DataFrame
        base_value: Base value
        top_n: Number of top features to highlight
    
    Returns:
        Formatted explanation string
    """
    # Get feature importance
    feature_importance = get_feature_importance_dict(shap_values, instance, base_value)
    
    # Sort by absolute SHAP value
    sorted_features = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)
    top_features = sorted_features[:top_n]
    
    # Determine if prediction is fraud
    is_fraud = prediction_proba > 0.5
    
    # Create explanation text
    explanation = f"### 🔍 Model Explainability Report\n\n"
    explanation += f"**Base Model Output (Expected Value):** {base_value:.4f}\n"
    explanation += f"**Your Transaction Score:** {prediction_proba:.4f}\n"
    explanation += f"**Difference from Base:** {prediction_proba - base_value:+.4f}\n\n"
    
    if is_fraud:
        explanation += f"⚠️ **Why this transaction is flagged as FRAUD:**\n\n"
    else:
        explanation += f"✓ **Why this transaction appears LEGITIMATE:**\n\n"
    
    explanation += "**Top Contributing Factors (by absolute importance):**\n\n"
    
    for i, (feature, shap_value) in enumerate(top_features, 1):
        feature_value = instance[feature].values[0]
        direction = "🔴 increases fraud risk" if shap_value > 0 else "🟢 decreases fraud risk"
        explanation += f"{i}. **{feature}** (Value: {feature_value:.2f} if numeric else {feature_value})\n"
        explanation += f"   - Contribution: {shap_value:+.4f} {direction}\n\n"
    
    return explanation


def create_force_plot_data(
    shap_values: np.ndarray,
    instance: pd.DataFrame,
    base_value: float
) -> Dict[str, Any]:
    """
    Prepare data for force plot visualization.
    
    Args:
        shap_values: SHAP values
        instance: Feature DataFrame
        base_value: Base value
    
    Returns:
        Dictionary with data for visualization
    """
    feature_importance = get_feature_importance_dict(shap_values, instance, base_value)
    
    # Separate positive and negative contributions
    positive_features = {k: v for k, v in feature_importance.items() if v > 0}
    negative_features = {k: v for k, v in feature_importance.items() if v < 0}
    
    # Sort by absolute value
    positive_sorted = sorted(positive_features.items(), key=lambda x: x[1], reverse=True)
    negative_sorted = sorted(negative_features.items(), key=lambda x: x[1])
    
    return {
        'base_value': base_value,
        'positive_features': positive_sorted,
        'negative_features': negative_sorted,
        'total_positive': sum(v for v in positive_features.values()),
        'total_negative': sum(v for v in negative_features.values()),
    }


def create_feature_impact_df(
    shap_values: np.ndarray,
    instance: pd.DataFrame,
    base_value: float
) -> pd.DataFrame:
    """
    Create a DataFrame showing feature impacts sorted by absolute SHAP value.
    
    Args:
        shap_values: SHAP values
        instance: Feature DataFrame
        base_value: Base value
    
    Returns:
        DataFrame with features and their SHAP values
    """
    feature_importance = get_feature_importance_dict(shap_values, instance, base_value)
    
    impact_data = []
    for feature, shap_value in feature_importance.items():
        feature_value = instance[feature].values[0]
        impact_data.append({
            'Feature': feature,
            'Feature Value': feature_value,
            'SHAP Value': shap_value,
            'Abs SHAP': abs(shap_value),
            'Direction': '🔴 Fraud Risk' if shap_value > 0 else '🟢 Legit'
        })
    
    df = pd.DataFrame(impact_data)
    df = df.sort_values('Abs SHAP', ascending=False)
    
    return df
