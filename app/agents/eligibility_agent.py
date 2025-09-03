"""
Eligibility agent for assessing applicant eligibility using ML model.
Handles feature engineering, prediction, and confidence scoring.
"""

import logging
import time
from typing import Dict, Any, List, Optional
from datetime import datetime

from app.api.schemas import (
    ApplicantProfile, ValidationResult, EligibilityResult
)
from app.models.utils import model_inference
from app.services.observability import observability

logger = logging.getLogger(__name__)


class EligibilityAgent:
    """Agent for assessing applicant eligibility using ML model."""
    
    def __init__(self):
        """Initialize eligibility agent."""
        self.model_inference = model_inference
    
    def assess_eligibility(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assess applicant eligibility using ML model.
        
        Args:
            input_data: Input data containing applicant profile and validation result
            
        Returns:
            Eligibility assessment result
        """
        start_time = time.time()
        reasoning = []
        
        try:
            logger.info("Starting eligibility assessment")
            reasoning.append("Starting eligibility assessment process")
            
            # Extract input data
            applicant_profile_data = input_data.get("applicant_profile", {})
            validation_result_data = input_data.get("validation_result", {})
            
            if not applicant_profile_data:
                return self._create_error_result("No applicant profile provided", reasoning, start_time)
            
            # Create applicant profile object
            applicant_profile = ApplicantProfile(**applicant_profile_data)
            reasoning.append("Created applicant profile object for eligibility assessment")
            
            # Create validation result object if provided
            validation_result = None
            if validation_result_data:
                validation_result = ValidationResult(**validation_result_data)
                reasoning.append("Created validation result object")
            
            # Check if model is loaded
            if not self.model_inference.is_loaded:
                return self._create_error_result("ML model not loaded", reasoning, start_time)
            
            reasoning.append("ML model is loaded and ready for prediction")
            
            # Make eligibility prediction
            eligibility_result = self.model_inference.predict_eligibility(applicant_profile)
            
            if not eligibility_result:
                return self._create_error_result("Eligibility prediction failed", reasoning, start_time)
            
            reasoning.append(f"Eligibility prediction completed with probability: {eligibility_result.probability:.3f}")
            reasoning.append(f"Prediction confidence: {eligibility_result.confidence:.3f}")
            
            # Enhance result with validation insights
            if validation_result:
                eligibility_result = self._enhance_with_validation(eligibility_result, validation_result)
                reasoning.append("Enhanced eligibility result with validation insights")
            
            # Add reasoning from model
            if eligibility_result.reason_codes:
                reasoning.append(f"Reason codes: {', '.join(eligibility_result.reason_codes)}")
            
            if eligibility_result.policy_violations:
                reasoning.append(f"Policy violations: {', '.join(eligibility_result.policy_violations)}")
            
            if eligibility_result.recommendations:
                reasoning.append(f"Recommendations: {', '.join(eligibility_result.recommendations)}")
            
            execution_time = time.time() - start_time
            
            return {
                "success": True,
                "eligibility_result": eligibility_result,
                "confidence": eligibility_result.confidence,
                "reasoning": reasoning,
                "execution_time": execution_time
            }
            
        except Exception as e:
            logger.error(f"Eligibility assessment failed: {str(e)}")
            reasoning.append(f"Eligibility assessment failed with error: {str(e)}")
            
            return self._create_error_result(str(e), reasoning, start_time)
    
    def _enhance_with_validation(self, eligibility_result: EligibilityResult, validation_result: ValidationResult) -> EligibilityResult:
        """
        Enhance eligibility result with validation insights.
        
        Args:
            eligibility_result: Original eligibility result
            validation_result: Validation result
            
        Returns:
            Enhanced eligibility result
        """
        try:
            # Adjust confidence based on validation results
            validation_confidence = validation_result.overall_confidence
            original_confidence = eligibility_result.confidence
            
            # Weighted average of model confidence and validation confidence
            enhanced_confidence = (original_confidence * 0.7) + (validation_confidence * 0.3)
            eligibility_result.confidence = min(1.0, enhanced_confidence)
            
            # Add validation-based reason codes
            if validation_result.requires_manual_review:
                if "MANUAL_REVIEW_REQUIRED" not in eligibility_result.reason_codes:
                    eligibility_result.reason_codes.append("MANUAL_REVIEW_REQUIRED")
            
            # Add validation-based policy violations
            for check in validation_result.checks:
                if not check.passed and check.check_name == "personal_information":
                    eligibility_result.policy_violations.append("Incomplete personal information")
                elif not check.passed and check.check_name == "financial_information":
                    eligibility_result.policy_violations.append("Financial information inconsistencies")
                elif not check.passed and check.check_name == "cross_document_consistency":
                    eligibility_result.policy_violations.append("Inconsistent information across documents")
            
            # Add validation-based recommendations
            if validation_result.data_quality_score < 0.7:
                eligibility_result.recommendations.append("Improve data quality for better assessment")
            
            if validation_result.cross_document_consistency < 0.8:
                eligibility_result.recommendations.append("Resolve document inconsistencies")
            
            return eligibility_result
            
        except Exception as e:
            logger.error(f"Failed to enhance eligibility result with validation: {str(e)}")
            return eligibility_result
    
    def _create_error_result(self, error_message: str, reasoning: List[str], start_time: float) -> Dict[str, Any]:
        """
        Create error result for failed eligibility assessment.
        
        Args:
            error_message: Error message
            reasoning: Reasoning log
            start_time: Start time for execution time calculation
            
        Returns:
            Error result dictionary
        """
        execution_time = time.time() - start_time
        
        return {
            "success": False,
            "error": error_message,
            "eligibility_result": None,
            "confidence": 0.0,
            "reasoning": reasoning,
            "execution_time": execution_time
        }


# Global eligibility agent instance
eligibility_agent = EligibilityAgent()
