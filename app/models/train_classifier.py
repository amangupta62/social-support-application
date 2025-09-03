"""
ML model training script.
Generates synthetic data and trains scikit-learn classifiers for eligibility prediction.
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Any
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from sklearn.calibration import CalibratedClassifierCV
import matplotlib.pyplot as plt

from app.config import settings, PolicyConstants
from app.models.features import feature_engineer

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Model trainer for eligibility prediction."""
    
    def __init__(self):
        """Initialize model trainer."""
        self.model_path = settings.model_path
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Model configurations
        self.models = {
            'logistic_regression': LogisticRegression(
                random_state=42,
                max_iter=1000,
                class_weight='balanced'
            ),
            'gradient_boosting': GradientBoostingClassifier(
                random_state=42,
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3
            )
        }
        
        self.best_model = None
        self.best_model_name = None
        self.feature_importance = None
    
    def generate_synthetic_data(self, n_samples: int = 10000) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Generate synthetic training data based on policy heuristics.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Feature DataFrame and target Series
        """
        logger.info(f"Generating {n_samples} synthetic samples...")
        
        np.random.seed(42)
        
        # Generate features
        data = {}
        
        # Monthly income (AED) - skewed towards lower incomes
        data['monthly_income'] = np.random.gamma(2, 2000, n_samples)
        data['monthly_income'] = np.clip(data['monthly_income'], 1000, 50000)
        
        # Household size - discrete distribution
        household_sizes = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8], 
                                         n_samples, 
                                         p=[0.1, 0.2, 0.25, 0.2, 0.15, 0.05, 0.03, 0.02])
        data['household_size'] = household_sizes
        
        # Debt-to-income ratio - correlated with income
        base_dti = np.random.beta(2, 5, n_samples)  # Skewed towards lower DTI
        income_factor = 1 - (data['monthly_income'] / 50000)  # Higher income = lower DTI
        data['debt_to_income'] = base_dti * (0.5 + 0.5 * income_factor)
        data['debt_to_income'] = np.clip(data['debt_to_income'], 0, 1.5)
        
        # Employment stability - correlated with income and DTI
        base_stability = np.random.beta(3, 2, n_samples)  # Skewed towards higher stability
        income_stability = data['monthly_income'] / 50000
        dti_stability = 1 - data['debt_to_income']
        data['employment_stability'] = 0.4 * base_stability + 0.3 * income_stability + 0.3 * dti_stability
        data['employment_stability'] = np.clip(data['employment_stability'], 0, 1)
        
        # Validation confidence - random but correlated with data quality
        data['validation_confidence'] = np.random.beta(4, 1, n_samples)  # Skewed towards high confidence
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Generate labels based on policy heuristics
        labels = self._generate_labels(df)
        
        logger.info(f"Generated data shape: {df.shape}")
        logger.info(f"Label distribution: {labels.value_counts().to_dict()}")
        
        return df, labels
    
    def _generate_labels(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate labels based on policy heuristics.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            Binary labels (1 = approve, 0 = decline)
        """
        labels = np.zeros(len(df))
        
        for i, row in df.iterrows():
            # Policy-based decision logic
            approve_score = 0.0
            
            # Income criteria
            monthly_income = row['monthly_income']
            household_size = row['household_size']
            
            # Income thresholds based on household size
            if household_size >= 5:
                income_threshold = 10000
            elif household_size >= 3:
                income_threshold = 7000
            else:
                income_threshold = 5000
            
            if monthly_income < income_threshold:
                approve_score += 0.4  # Strong positive factor
            elif monthly_income < income_threshold * 1.2:
                approve_score += 0.2  # Moderate positive factor
            else:
                approve_score -= 0.3  # Negative factor for high income
            
            # Debt-to-income criteria
            dti = row['debt_to_income']
            if dti <= PolicyConstants.MAX_DEBT_TO_INCOME:
                approve_score += 0.3
            elif dti <= PolicyConstants.CRITICAL_DTI_THRESHOLD:
                approve_score += 0.1
            else:
                approve_score -= 0.4  # Strong negative factor
            
            # Employment stability
            stability = row['employment_stability']
            if stability >= 0.75:
                approve_score -= 0.2  # Stable employment = less need for support
            elif stability >= 0.25:
                approve_score += 0.1  # Moderate stability
            else:
                approve_score += 0.3  # Unstable employment = need for support
            
            # Household size factor
            if household_size >= PolicyConstants.MIN_HOUSEHOLD_SIZE:
                approve_score += 0.1
            
            # Validation confidence
            confidence = row['validation_confidence']
            approve_score += confidence * 0.1  # Higher confidence = slight boost
            
            # Add some noise
            noise = np.random.normal(0, 0.1)
            approve_score += noise
            
            # Convert to binary label
            labels[i] = 1 if approve_score > 0.2 else 0
        
        return pd.Series(labels, dtype=int)
    
    def train_models(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Train multiple models and select the best one.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Training results
        """
        logger.info("Training models...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        results = {}
        
        for model_name, model in self.models.items():
            logger.info(f"Training {model_name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
            
            results[model_name] = {
                'model': model,
                'auc_score': auc_score,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            logger.info(f"{model_name} - AUC: {auc_score:.3f}, CV: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        
        # Select best model based on AUC
        best_model_name = max(results.keys(), key=lambda k: results[k]['auc_score'])
        self.best_model_name = best_model_name
        self.best_model = results[best_model_name]['model']
        
        logger.info(f"Best model: {best_model_name} with AUC: {results[best_model_name]['auc_score']:.3f}")
        
        # Get feature importance
        self.feature_importance = feature_engineer.get_feature_importance(self.best_model)
        
        return results
    
    def calibrate_model(self, X: pd.DataFrame, y: pd.Series) -> Any:
        """
        Calibrate the best model for better probability estimates.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Calibrated model
        """
        logger.info("Calibrating model...")
        
        # Split data for calibration
        X_train, X_cal, y_train, y_cal = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Train base model
        base_model = self.models[self.best_model_name]
        base_model.fit(X_train, y_train)
        
        # Calibrate model
        calibrated_model = CalibratedClassifierCV(
            base_model, 
            method='isotonic', 
            cv=3
        )
        calibrated_model.fit(X_cal, y_cal)
        
        self.best_model = calibrated_model
        
        logger.info("Model calibration completed")
        
        return calibrated_model
    
    def save_model(self) -> bool:
        """
        Save the trained model to disk.
        
        Returns:
            Success status
        """
        try:
            model_data = {
                'model': self.best_model,
                'model_name': self.best_model_name,
                'feature_importance': self.feature_importance,
                'feature_names': feature_engineer.feature_names,
                'scaler': feature_engineer.scaler
            }
            
            joblib.dump(model_data, self.model_path)
            
            logger.info(f"Model saved to {self.model_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save model: {str(e)}")
            return False
    
    def load_model(self) -> bool:
        """
        Load the trained model from disk.
        
        Returns:
            Success status
        """
        try:
            if not self.model_path.exists():
                logger.warning(f"Model file not found: {self.model_path}")
                return False
            
            model_data = joblib.load(self.model_path)
            
            self.best_model = model_data['model']
            self.best_model_name = model_data['model_name']
            self.feature_importance = model_data['feature_importance']
            feature_engineer.scaler = model_data['scaler']
            
            logger.info(f"Model loaded from {self.model_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            return False
    
    def evaluate_model(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Evaluate the trained model.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Evaluation results
        """
        if self.best_model is None:
            logger.error("No trained model available for evaluation")
            return {}
        
        logger.info("Evaluating model...")
        
        # Make predictions
        y_pred = self.best_model.predict(X)
        y_pred_proba = self.best_model.predict_proba(X)[:, 1]
        
        # Calculate metrics
        auc_score = roc_auc_score(y, y_pred_proba)
        
        # Classification report
        class_report = classification_report(y, y_pred, output_dict=True)
        
        # ROC curve data
        fpr, tpr, thresholds = roc_curve(y, y_pred_proba)
        
        results = {
            'auc_score': auc_score,
            'classification_report': class_report,
            'roc_curve': {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'thresholds': thresholds.tolist()
            },
            'feature_importance': self.feature_importance
        }
        
        logger.info(f"Model evaluation completed - AUC: {auc_score:.3f}")
        
        return results
    
    def train_and_save(self, n_samples: int = 10000) -> bool:
        """
        Complete training pipeline.
        
        Args:
            n_samples: Number of synthetic samples to generate
            
        Returns:
            Success status
        """
        try:
            logger.info("Starting model training pipeline...")
            
            # Generate synthetic data
            X, y = self.generate_synthetic_data(n_samples)
            
            # Train models
            training_results = self.train_models(X, y)
            
            # Calibrate best model
            self.calibrate_model(X, y)
            
            # Evaluate model
            evaluation_results = self.evaluate_model(X, y)
            
            # Save model
            success = self.save_model()
            
            if success:
                logger.info("Model training pipeline completed successfully")
                logger.info(f"Final AUC: {evaluation_results['auc_score']:.3f}")
                logger.info(f"Feature importance: {self.feature_importance}")
            
            return success
            
        except Exception as e:
            logger.error(f"Model training pipeline failed: {str(e)}")
            return False


def main():
    """Main training script."""
    logging.basicConfig(level=logging.INFO)
    
    trainer = ModelTrainer()
    
    # Check if model already exists and retrain if requested
    if settings.retrain_model or not trainer.model_path.exists():
        logger.info("Training new model...")
        success = trainer.train_and_save()
        
        if success:
            logger.info("Model training completed successfully!")
        else:
            logger.error("Model training failed!")
            return 1
    else:
        logger.info("Loading existing model...")
        success = trainer.load_model()
        
        if success:
            logger.info("Model loaded successfully!")
        else:
            logger.error("Model loading failed!")
            return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
