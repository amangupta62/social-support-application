"""
Feature engineering for ML model.
Handles feature extraction, transformation, and validation.
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.calibration import CalibratedClassifierCV

from app.config import PolicyConstants
from app.api.schemas import ApplicantProfile, FeatureVector

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Feature engineering for ML model."""
    
    def __init__(self):
        """Initialize feature engineer."""
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = [
            'monthly_income',
            'household_size', 
            'debt_to_income',
            'employment_stability',
            'validation_confidence'
        ]
    
    def extract_features(self, applicant_profile: ApplicantProfile) -> FeatureVector:
        """
        Extract features from applicant profile.
        
        Args:
            applicant_profile: Applicant profile data
            
        Returns:
            Feature vector
        """
        try:
            # Extract basic features
            monthly_income = applicant_profile.financial_info.monthly_income or 0.0
            household_size = applicant_profile.household_info.household_size or 1
            total_debt = applicant_profile.financial_info.total_debt or 0.0
            monthly_payments = applicant_profile.financial_info.monthly_debt_payments or 0.0
            
            # Calculate debt-to-income ratio
            annual_income = monthly_income * 12
            debt_to_income = total_debt / annual_income if annual_income > 0 else 0.0
            
            # Calculate employment stability
            employment_duration = applicant_profile.financial_info.employment_duration_months or 0
            employment_stability = min(1.0, employment_duration / PolicyConstants.STABLE_EMPLOYMENT_DURATION)
            
            # Use validation confidence from profile
            validation_confidence = applicant_profile.extraction_confidence or 0.0
            
            return FeatureVector(
                monthly_income=monthly_income,
                household_size=household_size,
                debt_to_income=debt_to_income,
                employment_stability=employment_stability,
                validation_confidence=validation_confidence
            )
            
        except Exception as e:
            logger.error(f"Failed to extract features: {str(e)}")
            # Return default features
            return FeatureVector(
                monthly_income=0.0,
                household_size=1,
                debt_to_income=0.0,
                employment_stability=0.0,
                validation_confidence=0.0
            )
    
    def create_enhanced_features(self, feature_vector: FeatureVector) -> np.ndarray:
        """
        Create enhanced feature set with derived features.
        
        Args:
            feature_vector: Base feature vector
            
        Returns:
            Enhanced feature array
        """
        try:
            # Base features
            features = np.array([
                feature_vector.monthly_income,
                feature_vector.household_size,
                feature_vector.debt_to_income,
                feature_vector.employment_stability,
                feature_vector.validation_confidence
            ])
            
            # Derived features
            derived_features = []
            
            # Income per household member
            income_per_member = feature_vector.monthly_income / max(1, feature_vector.household_size)
            derived_features.append(income_per_member)
            
            # Income adequacy (compared to threshold)
            income_adequacy = feature_vector.monthly_income / PolicyConstants.MIN_INCOME_THRESHOLD
            derived_features.append(income_adequacy)
            
            # Debt burden (monthly payments vs income)
            debt_burden = 0.0  # Would need monthly payments data
            derived_features.append(debt_burden)
            
            # Household size category
            if feature_vector.household_size <= 2:
                household_category = 0  # Small
            elif feature_vector.household_size <= 4:
                household_category = 1  # Medium
            else:
                household_category = 2  # Large
            derived_features.append(household_category)
            
            # Employment stability category
            if feature_vector.employment_stability < 0.25:
                employment_category = 0  # Unstable
            elif feature_vector.employment_stability < 0.75:
                employment_category = 1  # Moderate
            else:
                employment_category = 2  # Stable
            derived_features.append(employment_category)
            
            # Combine base and derived features
            enhanced_features = np.concatenate([features, np.array(derived_features)])
            
            return enhanced_features
            
        except Exception as e:
            logger.error(f"Failed to create enhanced features: {str(e)}")
            return np.zeros(10)  # Return zero array as fallback
    
    def normalize_features(self, features: np.ndarray, fit: bool = False) -> np.ndarray:
        """
        Normalize features using StandardScaler.
        
        Args:
            features: Feature array
            fit: Whether to fit the scaler
            
        Returns:
            Normalized features
        """
        try:
            if fit:
                return self.scaler.fit_transform(features.reshape(1, -1)).flatten()
            else:
                return self.scaler.transform(features.reshape(1, -1)).flatten()
        except Exception as e:
            logger.error(f"Failed to normalize features: {str(e)}")
            return features
    
    def get_feature_importance(self, model) -> Dict[str, float]:
        """
        Get feature importance from trained model.
        
        Args:
            model: Trained model
            
        Returns:
            Feature importance dictionary
        """
        try:
            if hasattr(model, 'feature_importances_'):
                # Tree-based model
                importances = model.feature_importances_
            elif hasattr(model, 'coef_'):
                # Linear model
                importances = np.abs(model.coef_[0])
            else:
                # Default equal importance
                importances = np.ones(len(self.feature_names)) / len(self.feature_names)
            
            # Create feature importance dictionary
            feature_importance = {}
            for i, feature_name in enumerate(self.feature_names):
                if i < len(importances):
                    feature_importance[feature_name] = float(importances[i])
                else:
                    feature_importance[feature_name] = 0.0
            
            return feature_importance
            
        except Exception as e:
            logger.error(f"Failed to get feature importance: {str(e)}")
            return {feature: 0.0 for feature in self.feature_names}
    
    def explain_prediction(self, 
                          feature_vector: FeatureVector, 
                          prediction: float, 
                          feature_importance: Dict[str, float]) -> List[str]:
        """
        Generate explanation for prediction.
        
        Args:
            feature_vector: Input features
            prediction: Prediction probability
            feature_importance: Feature importance scores
            
        Returns:
            List of explanation strings
        """
        explanations = []
        
        # Income-based explanations
        if feature_vector.monthly_income < PolicyConstants.MIN_INCOME_THRESHOLD:
            explanations.append(f"Low monthly income (AED {feature_vector.monthly_income:,.0f}) below threshold")
        elif feature_vector.monthly_income > PolicyConstants.MAX_INCOME_THRESHOLD:
            explanations.append(f"High monthly income (AED {feature_vector.monthly_income:,.0f}) above support threshold")
        
        # Debt-to-income explanations
        if feature_vector.debt_to_income > PolicyConstants.MAX_DEBT_TO_INCOME:
            explanations.append(f"High debt-to-income ratio ({feature_vector.debt_to_income:.2f}) exceeds policy limit")
        elif feature_vector.debt_to_income > PolicyConstants.CRITICAL_DTI_THRESHOLD:
            explanations.append(f"Concerning debt-to-income ratio ({feature_vector.debt_to_income:.2f})")
        
        # Household size explanations
        if feature_vector.household_size >= PolicyConstants.MIN_HOUSEHOLD_SIZE:
            explanations.append(f"Household size ({feature_vector.household_size}) meets minimum requirements")
        
        # Employment stability explanations
        if feature_vector.employment_stability < 0.25:
            explanations.append("Low employment stability indicates financial risk")
        elif feature_vector.employment_stability > 0.75:
            explanations.append("High employment stability indicates financial security")
        
        # Validation confidence explanations
        if feature_vector.validation_confidence < 0.5:
            explanations.append("Low data validation confidence may affect decision accuracy")
        
        # Overall prediction explanation
        if prediction > 0.8:
            explanations.append("High approval probability based on favorable financial profile")
        elif prediction < 0.3:
            explanations.append("Low approval probability due to policy violations or financial constraints")
        else:
            explanations.append("Moderate approval probability requiring manual review")
        
        return explanations
    
    def validate_features(self, feature_vector: FeatureVector) -> Dict[str, Any]:
        """
        Validate feature vector for consistency and completeness.
        
        Args:
            feature_vector: Feature vector to validate
            
        Returns:
            Validation results
        """
        validation_results = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'confidence': 1.0
        }
        
        # Check for missing or invalid values
        if feature_vector.monthly_income < 0:
            validation_results['errors'].append("Monthly income cannot be negative")
            validation_results['is_valid'] = False
        
        if feature_vector.household_size < 1:
            validation_results['errors'].append("Household size must be at least 1")
            validation_results['is_valid'] = False
        
        if feature_vector.debt_to_income < 0 or feature_vector.debt_to_income > 2.0:
            validation_results['errors'].append("Debt-to-income ratio must be between 0 and 2.0")
            validation_results['is_valid'] = False
        
        if feature_vector.employment_stability < 0 or feature_vector.employment_stability > 1.0:
            validation_results['errors'].append("Employment stability must be between 0 and 1.0")
            validation_results['is_valid'] = False
        
        if feature_vector.validation_confidence < 0 or feature_vector.validation_confidence > 1.0:
            validation_results['errors'].append("Validation confidence must be between 0 and 1.0")
            validation_results['is_valid'] = False
        
        # Check for unusual values
        if feature_vector.monthly_income > 100000:
            validation_results['warnings'].append("Unusually high monthly income")
            validation_results['confidence'] -= 0.1
        
        if feature_vector.household_size > 20:
            validation_results['warnings'].append("Unusually large household size")
            validation_results['confidence'] -= 0.1
        
        if feature_vector.debt_to_income > 1.5:
            validation_results['warnings'].append("Extremely high debt-to-income ratio")
            validation_results['confidence'] -= 0.2
        
        # Adjust confidence based on validation results
        if not validation_results['is_valid']:
            validation_results['confidence'] = 0.0
        else:
            validation_results['confidence'] = max(0.0, validation_results['confidence'])
        
        return validation_results


# Global feature engineer instance
feature_engineer = FeatureEngineer()
