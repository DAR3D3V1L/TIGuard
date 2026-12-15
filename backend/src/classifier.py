"""
Classification Module
Random Forest classifier for maliciousness probability with TreeSHAP support.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import joblib
import logging
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

logger = logging.getLogger("tiguard.classifier")


class MaliciousnessClassifier:
    """
    Random Forest classifier for prompt injection detection.
    Trains on embedding vectors, outputs maliciousness probability P_m.
    Can also compute TreeSHAP attributions for the malicious class.
    """
    
    def __init__(self, **rf_params):
        """
        Initialize classifier with optional hyperparameters.
        
        Args:
            **rf_params: Parameters for RandomForestClassifier
        """
        default_params = {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
        }
        default_params.update(rf_params)
        
        self.model = RandomForestClassifier(**default_params)
        self.is_fitted = False
        self.shap_explainer = None
        logger.info(f"Initialized Random Forest with params: {default_params}")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """
        Train classifier on embeddings.
        
        Args:
            X_train: Training embeddings, shape (n_samples, embedding_dim)
            y_train: Binary labels (0=benign, 1=malicious)
        
        Returns:
            Training metrics dictionary
        """
        logger.info(f"Training classifier on {len(X_train)} samples...")
        logger.info(f"Class distribution: {np.bincount(y_train)}")
        
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        
        train_acc = self.model.score(X_train, y_train)
        logger.info(f"Training accuracy: {train_acc:.4f}")
        
        return {"train_accuracy": train_acc}
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict maliciousness probabilities.
        
        Args:
            X: Embeddings, shape (n_samples, embedding_dim)
        
        Returns:
            Probability array, shape (n_samples, 2)
            [:, 1] is the malicious class probability P_m
        """
        if not self.is_fitted:
            raise RuntimeError("Classifier not trained. Call train() first.")
        
        return self.model.predict_proba(X)
    
    def compute_shap_attributions(self, X: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Compute TreeSHAP attributions for the malicious class.
        
        Args:
            X: Embeddings, shape (n_samples, embedding_dim)
        
        Returns:
            Tuple of (shap_values, base_value)
            - shap_values: shape (n_samples, embedding_dim) for malicious class
            - base_value: expected value of malicious class probability
        
        Raises:
            RuntimeError: If SHAP is not available or classifier not trained
        """
        if not self.is_fitted:
            raise RuntimeError("Classifier not trained. Call train() first.")
        
        if not HAS_SHAP:
            logger.warning("SHAP not installed. Install via: pip install shap")
            return None, None
        
        if self.shap_explainer is None:
            raise RuntimeError("SHAP explainer not initialized. Call initialize_shap_explainer() first.")
        
        try:
            # Compute SHAP values for the malicious class (class index 1)
            shap_values = self.shap_explainer(X)
            
            # TreeSHAP returns values for both classes; extract malicious class
            if hasattr(shap_values, 'values'):
                # New SHAP format (shap.Explanation object)
                shap_vals = shap_values.values[:, :, 1]  # shape (n_samples, embedding_dim)
                base_val = shap_values.base_values[:, 1] if hasattr(shap_values, 'base_values') else None
            else:
                # Fallback: assume direct array
                shap_vals = shap_values[:, :, 1] if shap_values.ndim == 3 else shap_values
                base_val = None
            
            logger.debug(f"Computed SHAP attributions: shape={shap_vals.shape}")
            return shap_vals, base_val
            
        except Exception as e:
            logger.exception("SHAP computation failed:")
            return None, None
    
    def initialize_shap_explainer(self, X_background: Optional[np.ndarray] = None, max_samples: int = 100):
        """
        Initialize TreeSHAP explainer from a background dataset.
        
        Args:
            X_background: Background data for SHAP (if None, uses training data)
            max_samples: Limit background size to reduce computation
        
        Returns:
            True if successful, False otherwise
        """
        if not self.is_fitted:
            raise RuntimeError("Classifier not trained. Call train() first.")
        
        if not HAS_SHAP:
            logger.warning("SHAP not available; skipping explainer initialization.")
            return False
        
        try:
            # Use provided background or sample from training
            if X_background is None:
                logger.warning("No background data provided for SHAP explainer.")
                return False
            
            # Limit background size for efficiency
            if len(X_background) > max_samples:
                indices = np.random.choice(len(X_background), max_samples, replace=False)
                X_background = X_background[indices]
                logger.info(f"Using {max_samples} background samples for SHAP explainer")
            
            self.shap_explainer = shap.TreeExplainer(self.model)
            logger.info(f"✓ SHAP TreeExplainer initialized with {len(X_background)} background samples")
            return True
            
        except Exception as e:
            logger.exception("Failed to initialize SHAP explainer:")
            return False
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary labels.
        
        Args:
            X: Embeddings
            threshold: Decision threshold for malicious class
        
        Returns:
            Binary predictions (0=benign, 1=malicious)
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)
    
    def save(self, path: Path):
        """Save trained model."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted model")
        joblib.dump(self.model, path)
        logger.info(f"Classifier saved to {path}")
    
    def load(self, path: Path):
        """Load trained model."""
        self.model = joblib.load(path)
        self.is_fitted = True
        logger.info(f"Classifier loaded from {path}")
    
    @staticmethod
    def hyperparameter_search(
        X_train: np.ndarray, 
        y_train: np.ndarray,
        cv_folds: int = 5
    ) -> Dict[str, Any]:
        """
        Perform grid search for optimal hyperparameters.
        
        Args:
            X_train: Training embeddings
            y_train: Training labels
            cv_folds: Number of cross-validation folds
        
        Returns:
            Dictionary with best_params and best_score
        """
        param_grid = {
            "n_estimators": [50, 100, 200],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2"],
            "class_weight": ["balanced", None],
        }
        
        logger.info("Starting hyperparameter search...")
        grid_search = GridSearchCV(
            RandomForestClassifier(random_state=42, n_jobs=-1),
            param_grid,
            cv=cv_folds,
            scoring="f1",
            n_jobs=-1,
            verbose=2
        )
        
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best F1 score: {grid_search.best_score_:.4f}")
        logger.info(f"Best params: {grid_search.best_params_}")
        
        return {
            "best_params": grid_search.best_params_,
            "best_score": grid_search.best_score_,
            "cv_results": grid_search.cv_results_
        }
