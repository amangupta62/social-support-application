"""
Validation agent for cross-document validation and data quality assessment.
Performs consistency checks and confidence scoring.
"""

import logging
import time
from typing import Dict, Any, List, Optional
from datetime import datetime

from app.api.schemas import (
    ApplicantProfile, ValidationResult, ValidationCheck, 
    ConfidenceLevel, DocumentType
)
from app.services.observability import observability

logger = logging.getLogger(__name__)


class ValidationAgent:
    """Agent for validating extracted data and performing consistency checks."""
    
    def __init__(self):
        """Initialize validation agent."""
        pass
    
    def validate_data(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate extracted data and perform consistency checks.
        
        Args:
            input_data: Input data containing applicant profile and documents
            
        Returns:
            Validation result
        """
        start_time = time.time()
        reasoning = []
        
        try:
            logger.info("Starting data validation")
            reasoning.append("Starting data validation process")
            
            # Extract input data
            applicant_profile_data = input_data.get("applicant_profile", {})
            documents = input_data.get("documents", [])
            
            if not applicant_profile_data:
                return self._create_error_result("No applicant profile provided", reasoning, start_time)
            
            # Create applicant profile object
            applicant_profile = ApplicantProfile(**applicant_profile_data)
            
            reasoning.append("Created applicant profile object for validation")
            
            # Perform validation checks
            validation_checks = []
            
            # Check 1: Personal Information Completeness
            personal_check = self._validate_personal_information(applicant_profile)
            validation_checks.append(personal_check)
            reasoning.append(f"Personal information validation: {personal_check['passed']}")
            
            # Check 2: Financial Information Consistency
            financial_check = self._validate_financial_information(applicant_profile)
            validation_checks.append(financial_check)
            reasoning.append(f"Financial information validation: {financial_check['passed']}")
            
            # Check 3: Household Information Consistency
            household_check = self._validate_household_information(applicant_profile)
            validation_checks.append(household_check)
            reasoning.append(f"Household information validation: {household_check['passed']}")
            
            # Check 4: Cross-Document Consistency
            cross_doc_check = self._validate_cross_document_consistency(applicant_profile, documents)
            validation_checks.append(cross_doc_check)
            reasoning.append(f"Cross-document validation: {cross_doc_check['passed']}")
            
            # Check 5: Data Quality Assessment
            quality_check = self._validate_data_quality(applicant_profile)
            validation_checks.append(quality_check)
            reasoning.append(f"Data quality validation: {quality_check['passed']}")
            
            # Calculate overall confidence
            overall_confidence = self._calculate_overall_confidence(validation_checks)
            
            # Determine if manual review is required
            requires_manual_review = self._requires_manual_review(validation_checks, overall_confidence)
            
            reasoning.append(f"Overall validation confidence: {overall_confidence:.2f}")
            reasoning.append(f"Manual review required: {requires_manual_review}")
            
            # Create validation result
            validation_result = ValidationResult(
                overall_confidence=overall_confidence,
                checks=validation_checks,
                cross_document_consistency=cross_doc_check['confidence'],
                data_quality_score=quality_check['confidence'],
                requires_manual_review=requires_manual_review
            )
            
            execution_time = time.time() - start_time
            
            return {
                "success": True,
                "validation_result": validation_result,
                "confidence": overall_confidence,
                "reasoning": reasoning,
                "execution_time": execution_time
            }
            
        except Exception as e:
            logger.error(f"Validation failed: {str(e)}")
            reasoning.append(f"Validation failed with error: {str(e)}")
            
            return self._create_error_result(str(e), reasoning, start_time)
    
    def _validate_personal_information(self, profile: ApplicantProfile) -> ValidationCheck:
        """
        Validate personal information completeness and format.
        
        Args:
            profile: Applicant profile
            
        Returns:
            Validation check result
        """
        try:
            personal_info = profile.personal_info
            errors = []
            confidence = 1.0
            
            # Check required fields
            if not personal_info.full_name:
                errors.append("Full name is missing")
                confidence -= 0.3
            
            if not personal_info.emirates_id:
                errors.append("Emirates ID is missing")
                confidence -= 0.3
            
            if not personal_info.phone_number:
                errors.append("Phone number is missing")
                confidence -= 0.2
            
            if not personal_info.email:
                errors.append("Email address is missing")
                confidence -= 0.2
            
            # Validate Emirates ID format
            if personal_info.emirates_id:
                if not self._validate_emirates_id_format(personal_info.emirates_id):
                    errors.append("Invalid Emirates ID format")
                    confidence -= 0.2
            
            # Validate email format
            if personal_info.email:
                if not self._validate_email_format(personal_info.email):
                    errors.append("Invalid email format")
                    confidence -= 0.1
            
            passed = len(errors) == 0
            confidence = max(0.0, confidence)
            
            return ValidationCheck(
                check_name="personal_information",
                description="Validate personal information completeness and format",
                passed=passed,
                confidence=confidence,
                details={
                    "required_fields_present": len([f for f in [personal_info.full_name, personal_info.emirates_id, personal_info.phone_number, personal_info.email] if f]),
                    "total_required_fields": 4
                },
                error_message="; ".join(errors) if errors else None
            )
            
        except Exception as e:
            logger.error(f"Personal information validation failed: {str(e)}")
            return ValidationCheck(
                check_name="personal_information",
                description="Validate personal information completeness and format",
                passed=False,
                confidence=0.0,
                details={},
                error_message=str(e)
            )
    
    def _validate_financial_information(self, profile: ApplicantProfile) -> ValidationCheck:
        """
        Validate financial information consistency and reasonableness.
        
        Args:
            profile: Applicant profile
            
        Returns:
            Validation check result
        """
        try:
            financial_info = profile.financial_info
            errors = []
            confidence = 1.0
            
            # Check income consistency
            if financial_info.monthly_income is not None:
                if financial_info.monthly_income < 0:
                    errors.append("Monthly income cannot be negative")
                    confidence -= 0.3
                elif financial_info.monthly_income > 100000:
                    errors.append("Monthly income seems unusually high")
                    confidence -= 0.1
            
            # Check employment consistency
            if financial_info.employment_status and financial_info.monthly_income is not None:
                if financial_info.employment_status.lower() == "unemployed" and financial_info.monthly_income > 0:
                    errors.append("Inconsistent: unemployed but has monthly income")
                    confidence -= 0.3
                elif financial_info.employment_status.lower() == "employed" and financial_info.monthly_income == 0:
                    errors.append("Inconsistent: employed but no monthly income")
                    confidence -= 0.3
            
            # Check debt consistency
            if financial_info.total_debt is not None:
                if financial_info.total_debt < 0:
                    errors.append("Total debt cannot be negative")
                    confidence -= 0.2
                elif financial_info.total_debt > 1000000:
                    errors.append("Total debt seems unusually high")
                    confidence -= 0.1
            
            # Check debt-to-income ratio
            if (financial_info.monthly_income and financial_info.total_debt and 
                financial_info.monthly_income > 0):
                
                dti = financial_info.total_debt / (financial_info.monthly_income * 12)
                if dti > 2.0:
                    errors.append("Debt-to-income ratio is extremely high")
                    confidence -= 0.2
                elif dti > 1.0:
                    errors.append("Debt-to-income ratio is high")
                    confidence -= 0.1
            
            passed = len(errors) == 0
            confidence = max(0.0, confidence)
            
            return ValidationCheck(
                check_name="financial_information",
                description="Validate financial information consistency and reasonableness",
                passed=passed,
                confidence=confidence,
                details={
                    "monthly_income": financial_info.monthly_income,
                    "total_debt": financial_info.total_debt,
                    "employment_status": financial_info.employment_status
                },
                error_message="; ".join(errors) if errors else None
            )
            
        except Exception as e:
            logger.error(f"Financial information validation failed: {str(e)}")
            return ValidationCheck(
                check_name="financial_information",
                description="Validate financial information consistency and reasonableness",
                passed=False,
                confidence=0.0,
                details={},
                error_message=str(e)
            )
    
    def _validate_household_information(self, profile: ApplicantProfile) -> ValidationCheck:
        """
        Validate household information consistency.
        
        Args:
            profile: Applicant profile
            
        Returns:
            Validation check result
        """
        try:
            household_info = profile.household_info
            errors = []
            confidence = 1.0
            
            # Check household size
            if household_info.household_size is not None:
                if household_info.household_size < 1:
                    errors.append("Household size must be at least 1")
                    confidence -= 0.3
                elif household_info.household_size > 20:
                    errors.append("Household size seems unusually large")
                    confidence -= 0.1
            
            # Check dependents consistency
            if household_info.dependents is not None:
                if household_info.dependents < 0:
                    errors.append("Number of dependents cannot be negative")
                    confidence -= 0.2
                elif household_info.dependents >= household_info.household_size:
                    errors.append("Number of dependents cannot exceed household size")
                    confidence -= 0.3
            
            # Check spouse income consistency
            if household_info.spouse_income is not None:
                if household_info.spouse_income < 0:
                    errors.append("Spouse income cannot be negative")
                    confidence -= 0.2
                elif household_info.spouse_income > 50000:
                    errors.append("Spouse income seems unusually high")
                    confidence -= 0.1
            
            passed = len(errors) == 0
            confidence = max(0.0, confidence)
            
            return ValidationCheck(
                check_name="household_information",
                description="Validate household information consistency",
                passed=passed,
                confidence=confidence,
                details={
                    "household_size": household_info.household_size,
                    "dependents": household_info.dependents,
                    "spouse_income": household_info.spouse_income
                },
                error_message="; ".join(errors) if errors else None
            )
            
        except Exception as e:
            logger.error(f"Household information validation failed: {str(e)}")
            return ValidationCheck(
                check_name="household_information",
                description="Validate household information consistency",
                passed=False,
                confidence=0.0,
                details={},
                error_message=str(e)
            )
    
    def _validate_cross_document_consistency(self, profile: ApplicantProfile, documents: List[Dict[str, Any]]) -> ValidationCheck:
        """
        Validate consistency across multiple documents.
        
        Args:
            profile: Applicant profile
            documents: List of processed documents
            
        Returns:
            Validation check result
        """
        try:
            errors = []
            confidence = 1.0
            
            # Check if we have multiple documents to compare
            if len(documents) < 2:
                return ValidationCheck(
                    check_name="cross_document_consistency",
                    description="Validate consistency across multiple documents",
                    passed=True,
                    confidence=1.0,
                    details={"documents_compared": len(documents)},
                    error_message=None
                )
            
            # Extract names from different documents
            names = []
            for doc in documents:
                if doc.get("structured_data", {}).get("personal_info", {}).get("full_name"):
                    names.append(doc["structured_data"]["personal_info"]["full_name"].lower().strip())
            
            # Check name consistency
            if len(set(names)) > 1:
                errors.append("Inconsistent names across documents")
                confidence -= 0.3
            
            # Extract Emirates IDs from different documents
            emirates_ids = []
            for doc in documents:
                if doc.get("structured_data", {}).get("personal_info", {}).get("emirates_id"):
                    emirates_ids.append(doc["structured_data"]["personal_info"]["emirates_id"])
            
            # Check Emirates ID consistency
            if len(set(emirates_ids)) > 1:
                errors.append("Inconsistent Emirates IDs across documents")
                confidence -= 0.4
            
            passed = len(errors) == 0
            confidence = max(0.0, confidence)
            
            return ValidationCheck(
                check_name="cross_document_consistency",
                description="Validate consistency across multiple documents",
                passed=passed,
                confidence=confidence,
                details={
                    "documents_compared": len(documents),
                    "unique_names": len(set(names)),
                    "unique_emirates_ids": len(set(emirates_ids))
                },
                error_message="; ".join(errors) if errors else None
            )
            
        except Exception as e:
            logger.error(f"Cross-document validation failed: {str(e)}")
            return ValidationCheck(
                check_name="cross_document_consistency",
                description="Validate consistency across multiple documents",
                passed=False,
                confidence=0.0,
                details={},
                error_message=str(e)
            )
    
    def _validate_data_quality(self, profile: ApplicantProfile) -> ValidationCheck:
        """
        Validate overall data quality and completeness.
        
        Args:
            profile: Applicant profile
            
        Returns:
            Validation check result
        """
        try:
            errors = []
            confidence = 1.0
            
            # Check extraction confidence
            if profile.extraction_confidence < 0.5:
                errors.append("Low extraction confidence indicates poor data quality")
                confidence -= 0.3
            elif profile.extraction_confidence < 0.7:
                errors.append("Moderate extraction confidence")
                confidence -= 0.1
            
            # Check data completeness
            total_fields = 0
            filled_fields = 0
            
            # Personal info fields
            personal_fields = [
                profile.personal_info.full_name,
                profile.personal_info.emirates_id,
                profile.personal_info.phone_number,
                profile.personal_info.email,
                profile.personal_info.address
            ]
            total_fields += len(personal_fields)
            filled_fields += sum(1 for field in personal_fields if field)
            
            # Financial info fields
            financial_fields = [
                profile.financial_info.monthly_income,
                profile.financial_info.employment_status,
                profile.financial_info.employer_name,
                profile.financial_info.total_debt,
                profile.financial_info.assets_value
            ]
            total_fields += len(financial_fields)
            filled_fields += sum(1 for field in financial_fields if field)
            
            # Household info fields
            household_fields = [
                profile.household_info.household_size,
                profile.household_info.dependents,
                profile.household_info.spouse_income
            ]
            total_fields += len(household_fields)
            filled_fields += sum(1 for field in household_fields if field)
            
            completeness_ratio = filled_fields / total_fields if total_fields > 0 else 0
            
            if completeness_ratio < 0.5:
                errors.append("Low data completeness")
                confidence -= 0.3
            elif completeness_ratio < 0.7:
                errors.append("Moderate data completeness")
                confidence -= 0.1
            
            passed = len(errors) == 0
            confidence = max(0.0, confidence)
            
            return ValidationCheck(
                check_name="data_quality",
                description="Validate overall data quality and completeness",
                passed=passed,
                confidence=confidence,
                details={
                    "extraction_confidence": profile.extraction_confidence,
                    "completeness_ratio": completeness_ratio,
                    "filled_fields": filled_fields,
                    "total_fields": total_fields
                },
                error_message="; ".join(errors) if errors else None
            )
            
        except Exception as e:
            logger.error(f"Data quality validation failed: {str(e)}")
            return ValidationCheck(
                check_name="data_quality",
                description="Validate overall data quality and completeness",
                passed=False,
                confidence=0.0,
                details={},
                error_message=str(e)
            )
    
    def _calculate_overall_confidence(self, validation_checks: List[ValidationCheck]) -> float:
        """
        Calculate overall validation confidence.
        
        Args:
            validation_checks: List of validation checks
            
        Returns:
            Overall confidence score
        """
        try:
            if not validation_checks:
                return 0.0
            
            # Weight different checks
            weights = {
                "personal_information": 0.25,
                "financial_information": 0.30,
                "household_information": 0.20,
                "cross_document_consistency": 0.15,
                "data_quality": 0.10
            }
            
            weighted_confidence = 0.0
            total_weight = 0.0
            
            for check in validation_checks:
                weight = weights.get(check.check_name, 0.1)
                weighted_confidence += check.confidence * weight
                total_weight += weight
            
            return weighted_confidence / total_weight if total_weight > 0 else 0.0
            
        except Exception as e:
            logger.error(f"Failed to calculate overall confidence: {str(e)}")
            return 0.5
    
    def _requires_manual_review(self, validation_checks: List[ValidationCheck], overall_confidence: float) -> bool:
        """
        Determine if manual review is required.
        
        Args:
            validation_checks: List of validation checks
            overall_confidence: Overall confidence score
            
        Returns:
            True if manual review is required
        """
        try:
            # Require manual review if overall confidence is low
            if overall_confidence < 0.6:
                return True
            
            # Require manual review if critical checks failed
            critical_checks = ["personal_information", "financial_information"]
            for check in validation_checks:
                if check.check_name in critical_checks and not check.passed:
                    return True
            
            # Require manual review if cross-document consistency failed
            for check in validation_checks:
                if check.check_name == "cross_document_consistency" and not check.passed:
                    return True
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to determine manual review requirement: {str(e)}")
            return True  # Default to requiring manual review on error
    
    def _validate_emirates_id_format(self, emirates_id: str) -> bool:
        """Validate Emirates ID format."""
        import re
        pattern = r'^\d{3}-\d{4}-\d{7}-\d$'
        return bool(re.match(pattern, emirates_id))
    
    def _validate_email_format(self, email: str) -> bool:
        """Validate email format."""
        import re
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return bool(re.match(pattern, email))
    
    def _create_error_result(self, error_message: str, reasoning: List[str], start_time: float) -> Dict[str, Any]:
        """
        Create error result for failed validation.
        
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
            "validation_result": None,
            "confidence": 0.0,
            "reasoning": reasoning,
            "execution_time": execution_time
        }


# Global validation agent instance
validation_agent = ValidationAgent()
