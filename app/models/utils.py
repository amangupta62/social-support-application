"""
Utility functions for ML model operations.
Handles model loading, prediction, and inference.
"""

import logging
from typing import Dict, Any, Optional, Tuple
import numpy as np
import joblib
from pathlib import Path

from app.config import settings
from app.models.features import feature_engineer
from app.api.schemas import ApplicantProfile, FeatureVector, EligibilityResult

logger = logging.getLogger(__name__)


class ModelInference:
    """Model inference for eligibility prediction."""
    
    def __init__(self):
        """Initialize model inference."""
        self.model = None
        self.model_name = None
        self.feature_importance = None
        self.feature_names = None
        self.scaler = None
        self.is_loaded = False
        
        # Load model on initialization
        self.load_model()
    
    def load_model(self) -> bool:
        """
        Load the trained model from disk.
        
        Returns:
            Success status
        """
        try:
            model_path = settings.model_path
            
            if not model_path.exists():
                logger.warning(f"Model file not found: {model_path}")
                return False
            
            # Load model data
            model_data = joblib.load(model_path)
            
            self.model = model_data['model']
            self.model_name = model_data['model_name']
            self.feature_importance = model_data['feature_importance']
            self.feature_names = model_data['feature_names']
            self.scaler = model_data['scaler']
            self.is_loaded = True
            
            logger.info(f"Model loaded successfully: {self.model_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            self.is_loaded = False
            return False
    
    def predict_eligibility(self, applicant_profile: ApplicantProfile) -> EligibilityResult:
        """
        Predict eligibility for social support.
        
        Args:
            applicant_profile: Applicant profile data
            
        Returns:
            Eligibility prediction result
        """
        try:
            if not self.is_loaded:
                logger.error("Model not loaded")
                return self._create_error_result("Model not loaded")
            
            # Extract features
            feature_vector = feature_engineer.extract_features(applicant_profile)
            
            # Validate features
            validation_result = feature_engineer.validate_features(feature_vector)
            
            if not validation_result['is_valid']:
                logger.warning(f"Invalid features: {validation_result['errors']}")
                return self._create_error_result(f"Invalid features: {validation_result['errors']}")
            
            # Create enhanced features
            enhanced_features = feature_engineer.create_enhanced_features(feature_vector)
            
            # Normalize features
            normalized_features = feature_engineer.normalize_features(enhanced_features, fit=False)
            
            # Make prediction
            probability = self.model.predict_proba([normalized_features])[0][1]
            
            # Calculate confidence based on validation and model certainty
            confidence = self._calculate_confidence(feature_vector, validation_result, probability)
            
            # Generate reason codes
            reason_codes = self._generate_reason_codes(feature_vector, probability)
            
            # Check for policy violations
            policy_violations = self._check_policy_violations(feature_vector)
            
            # Generate recommendations
            recommendations = self._generate_recommendations(feature_vector, probability)
            
            return EligibilityResult(
                probability=float(probability),
                confidence=confidence,
                feature_importance=self.feature_importance,
                reason_codes=reason_codes,
                policy_violations=policy_violations,
                recommendations=recommendations
            )
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            return self._create_error_result(f"Prediction failed: {str(e)}")
    
    def _calculate_confidence(self, 
                            feature_vector: FeatureVector, 
                            validation_result: Dict[str, Any], 
                            probability: float) -> float:
        """
        Calculate confidence score for prediction.
        
        Args:
            feature_vector: Input features
            validation_result: Feature validation results
            probability: Prediction probability
            
        Returns:
            Confidence score between 0 and 1
        """
        try:
            # Base confidence from validation
            base_confidence = validation_result['confidence']
            
            # Adjust based on prediction certainty
            # High certainty (close to 0 or 1) increases confidence
            certainty = 1 - abs(probability - 0.5) * 2
            certainty_boost = certainty * 0.3
            
            # Adjust based on feature quality
            feature_quality = feature_vector.validation_confidence
            quality_boost = feature_quality * 0.2
            
            # Combine confidence factors
            total_confidence = base_confidence + certainty_boost + quality_boost
            
            return min(1.0, max(0.0, total_confidence))
            
        except Exception as e:
            logger.error(f"Failed to calculate confidence: {str(e)}")
            return 0.5  # Default moderate confidence
    
    def _generate_reason_codes(self, feature_vector: FeatureVector, probability: float) -> list[str]:
        """
        Generate reason codes for prediction.
        
        Args:
            feature_vector: Input features
            probability: Prediction probability
            
        Returns:
            List of reason codes
        """
        reason_codes = []
        
        try:
            # Income-based reasons
            if feature_vector.monthly_income < settings.min_income_threshold:
                reason_codes.append("LOW_INCOME")
            elif feature_vector.monthly_income > settings.min_income_threshold * 2:
                reason_codes.append("HIGH_INCOME")
            
            # Debt-to-income reasons
            if feature_vector.debt_to_income > settings.max_debt_to_income:
                reason_codes.append("HIGH_DTI")
            elif feature_vector.debt_to_income < settings.max_debt_to_income * 0.5:
                reason_codes.append("LOW_DTI")
            
            # Employment stability reasons
            if feature_vector.employment_stability < 0.25:
                reason_codes.append("UNSTABLE_EMPLOYMENT")
            elif feature_vector.employment_stability > 0.75:
                reason_codes.append("STABLE_EMPLOYMENT")
            
            # Household size reasons
            if feature_vector.household_size >= settings.min_household_size:
                reason_codes.append("ELIGIBLE_HOUSEHOLD_SIZE")
            
            # Validation confidence reasons
            if feature_vector.validation_confidence < 0.5:
                reason_codes.append("LOW_DATA_QUALITY")
            
            # Probability-based reasons
            if probability > 0.8:
                reason_codes.append("HIGH_APPROVAL_PROBABILITY")
            elif probability < 0.3:
                reason_codes.append("LOW_APPROVAL_PROBABILITY")
            else:
                reason_codes.append("MODERATE_APPROVAL_PROBABILITY")
            
            return reason_codes
            
        except Exception as e:
            logger.error(f"Failed to generate reason codes: {str(e)}")
            return ["UNKNOWN"]
    
    def _check_policy_violations(self, feature_vector: FeatureVector) -> list[str]:
        """
        Check for policy violations.
        
        Args:
            feature_vector: Input features
            
        Returns:
            List of policy violations
        """
        violations = []
        
        try:
            # Check income thresholds
            if feature_vector.monthly_income > settings.min_income_threshold * 3:
                violations.append("Income exceeds maximum threshold for support")
            
            # Check debt-to-income ratio
            if feature_vector.debt_to_income > settings.max_debt_to_income * 1.5:
                violations.append("Debt-to-income ratio critically high")
            
            # Check household size
            if feature_vector.household_size < settings.min_household_size:
                violations.append("Household size below minimum requirement")
            
            # Check employment stability (if too stable, might not need support)
            if feature_vector.employment_stability > 0.9 and feature_vector.monthly_income > settings.min_income_threshold:
                violations.append("Stable employment with adequate income")
            
            return violations
            
        except Exception as e:
            logger.error(f"Failed to check policy violations: {str(e)}")
            return []
    
    def _generate_recommendations(self, feature_vector: FeatureVector, probability: float) -> list[str]:
        """
        Generate recommendations based on prediction.
        
        Args:
            feature_vector: Input features
            probability: Prediction probability
            
        Returns:
            List of recommendations
        """
        recommendations = []
        
        try:
            # Income-based recommendations
            if feature_vector.monthly_income < settings.min_income_threshold:
                recommendations.append("Consider income support programs")
                recommendations.append("Explore employment assistance services")
            
            # Debt management recommendations
            if feature_vector.debt_to_income > settings.max_debt_to_income:
                recommendations.append("Seek debt consolidation services")
                recommendations.append("Attend financial counseling sessions")
            
            # Employment recommendations
            if feature_vector.employment_stability < 0.5:
                recommendations.append("Enroll in job training programs")
                recommendations.append("Access career counseling services")
            
            # Skill development recommendations
            if probability < 0.5:
                recommendations.append("Consider upskilling courses")
                recommendations.append("Explore vocational training programs")
            
            # General recommendations
            if probability > 0.7:
                recommendations.append("Application likely to be approved")
            elif probability < 0.3:
                recommendations.append("Consider alternative support programs")
            else:
                recommendations.append("Application may require manual review")
            
            return recommendations
            
        except Exception as e:
            logger.error(f"Failed to generate recommendations: {str(e)}")
            return ["Contact support team for assistance"]
    
    def _create_error_result(self, error_message: str) -> EligibilityResult:
        """
        Create error result for failed predictions.
        
        Args:
            error_message: Error message
            
        Returns:
            Error eligibility result
        """
        return EligibilityResult(
            probability=0.0,
            confidence=0.0,
            feature_importance={},
            reason_codes=["ERROR"],
            policy_violations=[error_message],
            recommendations=["Contact support team for assistance"]
        )
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information.
        
        Returns:
            Model information dictionary
        """
        return {
            'is_loaded': self.is_loaded,
            'model_name': self.model_name,
            'feature_importance': self.feature_importance,
            'feature_names': self.feature_names,
            'model_path': str(settings.model_path)
        }
    
    def predict_batch(self, applicant_profiles: list[ApplicantProfile]) -> list[EligibilityResult]:
        """
        Predict eligibility for multiple applicants.
        
        Args:
            applicant_profiles: List of applicant profiles
            
        Returns:
            List of eligibility results
        """
        results = []
        
        for profile in applicant_profiles:
            result = self.predict_eligibility(profile)
            results.append(result)
        
        return results


# Global model inference instance
model_inference = ModelInference()
