"""
Model Configurations for Comparison Experiment

Provides consistent model instantiation and threshold selection for:
- Logistic Regression
- Linear SVM
- XGBoost (optional, if installed)
- Random Forest (baseline, for comparison)

All models use the same embeddings and training data.
Thresholds are selected using validation data only.
"""

import logging
import numpy as np
from typing import Dict, Any, Optional, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_curve, f1_score

logger = logging.getLogger("tiguard.model_configs")

# Check if XGBoost is available
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    logger.warning("XGBoost not installed. XGBoost model will be skipped.")


def get_model_config(model_name: str) -> Dict[str, Any]:
    """
    Get model configuration by name.
    
    Args:
        model_name: One of 'logistic_regression', 'linear_svm', 'xgboost', 'random_forest'
    
    Returns:
        Dictionary with 'model', 'name', 'needs_calibration' keys
    
    Raises:
        ValueError: If model_name is unknown or XGBoost requested but not installed
    """
    configs = {
        'logistic_regression': {
            'model': LogisticRegression(
                max_iter=1000,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            ),
            'name': 'Logistic Regression',
            'needs_calibration': False,  # Already produces probabilities
            'short_name': 'LR'
        },
        'linear_svm': {
            'model': LinearSVC(
                max_iter=5000,
                class_weight='balanced',
                random_state=42,
                dual='auto'  # Let sklearn choose based on n_samples vs n_features
            ),
            'name': 'Linear SVM',
            'needs_calibration': True,  # LinearSVC doesn't produce probabilities
            'short_name': 'SVM'
        },
        'xgboost': {
            'model': xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                scale_pos_weight=1.0,  # Will be computed from training data
                random_state=42,
                n_jobs=-1,
                tree_method='hist'
            ) if HAS_XGBOOST else None,
            'name': 'XGBoost',
            'needs_calibration': False,
            'short_name': 'XGB'
        },
        'random_forest': {
            'model': RandomForestClassifier(
                n_estimators=100,
                max_depth=None,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            ),
            'name': 'Random Forest (baseline)',
            'needs_calibration': False,
            'short_name': 'RF'
        }
    }
    
    if model_name not in configs:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(configs.keys())}")
    
    config = configs[model_name]
    
    # Check XGBoost availability
    if model_name == 'xgboost' and not HAS_XGBOOST:
        raise ValueError(
            "XGBoost requested but not installed. "
            "Install with: pip install xgboost"
        )
    
    return config


def train_model(
    model_config: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None
) -> Tuple[Any, Dict[str, Any]]:
    """
    Train a model with optional calibration.
    
    Args:
        model_config: Config dict from get_model_config()
        X_train: Training embeddings
        y_train: Training labels
        X_val: Optional validation embeddings (for XGBoost early stopping)
        y_val: Optional validation labels (for XGBoost early stopping)
    
    Returns:
        Tuple of (trained_model, training_info)
    """
    model = model_config['model']
    name = model_config['name']
    needs_calibration = model_config['needs_calibration']
    
    logger.info(f"Training {name}...")
    logger.info(f"  Training samples: {len(X_train)}")
    logger.info(f"  Class distribution: {np.bincount(y_train)}")
    
    # XGBoost: Compute scale_pos_weight
    if 'xgboost' in name.lower():
        n_neg = (y_train == 0).sum()
        n_pos = (y_train == 1).sum()
        scale_pos_weight = n_neg / n_pos
        model.set_params(scale_pos_weight=scale_pos_weight)
        logger.info(f"  XGBoost scale_pos_weight: {scale_pos_weight:.2f}")
        
        # Use early stopping if validation data provided
        if X_val is not None and y_val is not None:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:
            model.fit(X_train, y_train)
    else:
        model.fit(X_train, y_train)
    
    training_info = {
        'model_name': name,
        'train_samples': len(X_train),
        'train_classes': np.bincount(y_train).tolist()
    }
    
    # Calibration for LinearSVC
    if needs_calibration:
        logger.info(f"  Calibrating {name} to produce probabilities...")
        # Use sigmoid calibration (Platt scaling)
        # In newer sklearn, cv parameter changed - use 5-fold cross-validation on training data
        calibrated_model = CalibratedClassifierCV(
            model,
            method='sigmoid',
            cv=5  # Use 5-fold CV for calibration
        )
        # Fit calibration on training data
        calibrated_model.fit(X_train, y_train)
        model = calibrated_model
        training_info['calibrated'] = True
    else:
        training_info['calibrated'] = False
    
    logger.info(f"  {name} training complete")
    
    return model, training_info


def select_threshold_on_validation(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    metric: str = 'f1'
) -> Tuple[float, Dict[str, Any]]:
    """
    Select optimal operating threshold using validation data.
    
    Args:
        model: Trained model with predict_proba()
        X_val: Validation embeddings
        y_val: Validation labels
        metric: Optimization metric ('f1', 'precision', 'recall', 'balanced_accuracy')
    
    Returns:
        Tuple of (best_threshold, threshold_selection_info)
    """
    logger.info(f"Selecting threshold using validation data (optimize {metric})...")
    
    # Get predicted probabilities for malicious class
    y_proba = model.predict_proba(X_val)[:, 1]
    
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(y_val, y_proba)
    
    # Try different thresholds and find best based on metric
    best_threshold = 0.5
    best_score = 0.0
    
    if metric == 'f1':
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            score = f1_score(y_val, y_pred, zero_division=0)
            if score > best_score:
                best_score = score
                best_threshold = threshold
    
    elif metric == 'balanced_accuracy':
        # TPR and (1 - FPR)
        balanced_acc = (tpr + (1 - fpr)) / 2
        best_idx = np.argmax(balanced_acc)
        best_threshold = thresholds[best_idx]
        best_score = balanced_acc[best_idx]
    
    elif metric == 'precision':
        # Maximize precision while keeping recall > 0.5
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            tp = ((y_pred == 1) & (y_val == 1)).sum()
            fp = ((y_pred == 1) & (y_val == 0)).sum()
            recall = tp / (y_val == 1).sum() if (y_val == 1).sum() > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            
            if recall >= 0.5 and precision > best_score:
                best_score = precision
                best_threshold = threshold
    
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    # Compute metrics at selected threshold
    y_pred_at_threshold = (y_proba >= best_threshold).astype(int)
    
    # Confusion matrix
    tp = ((y_pred_at_threshold == 1) & (y_val == 1)).sum()
    fp = ((y_pred_at_threshold == 1) & (y_val == 0)).sum()
    fn = ((y_pred_at_threshold == 0) & (y_val == 1)).sum()
    tn = ((y_pred_at_threshold == 0) & (y_val == 0)).sum()
    
    info = {
        'threshold': float(best_threshold),
        'metric_used': metric,
        'metric_value': float(best_score),
        'val_tp': int(tp),
        'val_fp': int(fp),
        'val_fn': int(fn),
        'val_tn': int(tn),
        'val_precision': float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
        'val_recall': float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        'val_fpr': float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    }
    
    logger.info(f"  Selected threshold: {best_threshold:.4f}")
    logger.info(f"  Validation {metric}: {best_score:.4f}")
    logger.info(f"  Validation FPR: {info['val_fpr']:.4f}")
    logger.info(f"  Validation Recall: {info['val_recall']:.4f}")
    
    return best_threshold, info


def get_available_models() -> list:
    """
    Get list of available models for comparison.
    
    Returns:
        List of model names that can be used
    """
    models = ['logistic_regression', 'linear_svm', 'random_forest']
    
    if HAS_XGBOOST:
        models.append('xgboost')
    
    return models


def print_model_availability():
    """Print which models are available for comparison."""
    logger.info("=" * 60)
    logger.info("Model Availability Check")
    logger.info("=" * 60)
    logger.info("✓ Logistic Regression (sklearn)")
    logger.info("✓ Linear SVM (sklearn)")
    logger.info("✓ Random Forest (sklearn, baseline)")
    
    if HAS_XGBOOST:
        import xgboost as xgb
        logger.info(f"✓ XGBoost (version {xgb.__version__})")
    else:
        logger.info("✗ XGBoost (not installed)")
        logger.info("  Install with: pip install xgboost")
    
    logger.info("=" * 60)
