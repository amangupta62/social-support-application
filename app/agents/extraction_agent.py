"""
Extraction agent for processing documents and extracting structured information.
Handles OCR, NLP, and structured data extraction from various document types.
"""

import logging
import time
from typing import Dict, Any, List, Optional
from datetime import datetime
from pathlib import Path

from app.api.schemas import (
    DocumentType, DocumentInfo, ApplicantProfile, 
    PersonalInfo, FinancialInfo, HouseholdInfo
)
from app.services.ocr_service import ocr_service
from app.services.nlp_service import nlp_service
from app.services.observability import observability

logger = logging.getLogger(__name__)


class ExtractionAgent:
    """Agent for extracting structured information from documents."""
    
    def __init__(self):
        """Initialize extraction agent."""
        self.ocr_service = ocr_service
        self.nlp_service = nlp_service
    
    def extract_information(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract structured information from documents.
        
        Args:
            input_data: Input data containing documents and case_id
            
        Returns:
            Extraction result with applicant profile
        """
        start_time = time.time()
        reasoning = []
        
        try:
            logger.info("Starting document extraction")
            reasoning.append("Starting document extraction process")
            
            documents = input_data.get("documents", [])
            case_id = input_data.get("case_id", "unknown")
            
            if not documents:
                return self._create_error_result("No documents provided", reasoning, start_time)
            
            reasoning.append(f"Processing {len(documents)} documents for case {case_id}")
            
            # Initialize applicant profile
            applicant_profile = ApplicantProfile()
            
            # Process each document
            for doc_data in documents:
                doc_result = self._process_document(doc_data, reasoning)
                
                if doc_result["success"]:
                    # Merge extracted information
                    applicant_profile = self._merge_profile_data(applicant_profile, doc_result["profile_data"])
                    reasoning.append(f"Successfully processed {doc_data.get('document_type', 'unknown')} document")
                else:
                    reasoning.append(f"Failed to process {doc_data.get('document_type', 'unknown')} document: {doc_result['error']}")
            
            # Calculate overall extraction confidence
            extraction_confidence = self._calculate_extraction_confidence(applicant_profile, reasoning)
            applicant_profile.extraction_confidence = extraction_confidence
            applicant_profile.last_updated = datetime.utcnow()
            
            reasoning.append(f"Extraction completed with confidence: {extraction_confidence:.2f}")
            
            execution_time = time.time() - start_time
            
            return {
                "success": True,
                "applicant_profile": applicant_profile,
                "confidence": extraction_confidence,
                "reasoning": reasoning,
                "execution_time": execution_time,
                "documents_processed": len(documents)
            }
            
        except Exception as e:
            logger.error(f"Extraction failed: {str(e)}")
            reasoning.append(f"Extraction failed with error: {str(e)}")
            
            return self._create_error_result(str(e), reasoning, start_time)
    
    def _process_document(self, doc_data: Dict[str, Any], reasoning: List[str]) -> Dict[str, Any]:
        """
        Process a single document.
        
        Args:
            doc_data: Document data
            reasoning: Reasoning log
            
        Returns:
            Processing result
        """
        try:
            document_type = DocumentType(doc_data.get("document_type", "other"))
            filename = doc_data.get("filename", "unknown")
            
            reasoning.append(f"Processing document: {filename} (type: {document_type.value})")
            
            # For demo purposes, use mock extraction
            # In production, this would use actual OCR and file processing
            if settings.observability:  # Use mock data when observability is enabled
                extraction_result = self.ocr_service.get_mock_extraction(document_type)
            else:
                # Simulate OCR extraction
                extraction_result = self.ocr_service.get_mock_extraction(document_type)
            
            if not extraction_result.get("text"):
                return {
                    "success": False,
                    "error": "No text extracted from document",
                    "profile_data": None
                }
            
            # Extract structured data using NLP
            structured_data = self.nlp_service.extract_structured_data(
                extraction_result["text"], 
                document_type
            )
            
            # Create profile data from structured extraction
            profile_data = self._create_profile_from_structured_data(structured_data)
            
            reasoning.append(f"Extracted structured data from {document_type.value}")
            
            return {
                "success": True,
                "profile_data": profile_data,
                "extraction_confidence": extraction_result.get("confidence", 0.0),
                "structured_data": structured_data
            }
            
        except Exception as e:
            logger.error(f"Document processing failed: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "profile_data": None
            }
    
    def _create_profile_from_structured_data(self, structured_data: Dict[str, Any]) -> ApplicantProfile:
        """
        Create applicant profile from structured data.
        
        Args:
            structured_data: Extracted structured data
            
        Returns:
            Applicant profile
        """
        try:
            # Extract personal information
            personal_info = PersonalInfo(**structured_data.get("personal_info", {}))
            
            # Extract financial information
            financial_info = FinancialInfo(**structured_data.get("financial_info", {}))
            
            # Extract household information
            household_info = HouseholdInfo(**structured_data.get("household_info", {}))
            
            # Create applicant profile
            profile = ApplicantProfile(
                personal_info=personal_info,
                financial_info=financial_info,
                household_info=household_info,
                extraction_confidence=structured_data.get("extraction_confidence", 0.0)
            )
            
            return profile
            
        except Exception as e:
            logger.error(f"Failed to create profile from structured data: {str(e)}")
            return ApplicantProfile()
    
    def _merge_profile_data(self, existing_profile: ApplicantProfile, new_data: ApplicantProfile) -> ApplicantProfile:
        """
        Merge new profile data with existing profile.
        
        Args:
            existing_profile: Existing applicant profile
            new_data: New profile data to merge
            
        Returns:
            Merged applicant profile
        """
        try:
            # Merge personal information
            if new_data.personal_info.full_name and not existing_profile.personal_info.full_name:
                existing_profile.personal_info.full_name = new_data.personal_info.full_name
            
            if new_data.personal_info.emirates_id and not existing_profile.personal_info.emirates_id:
                existing_profile.personal_info.emirates_id = new_data.personal_info.emirates_id
            
            if new_data.personal_info.phone_number and not existing_profile.personal_info.phone_number:
                existing_profile.personal_info.phone_number = new_data.personal_info.phone_number
            
            if new_data.personal_info.email and not existing_profile.personal_info.email:
                existing_profile.personal_info.email = new_data.personal_info.email
            
            if new_data.personal_info.address and not existing_profile.personal_info.address:
                existing_profile.personal_info.address = new_data.personal_info.address
            
            # Merge financial information
            if new_data.financial_info.monthly_income and not existing_profile.financial_info.monthly_income:
                existing_profile.financial_info.monthly_income = new_data.financial_info.monthly_income
            
            if new_data.financial_info.employment_status and not existing_profile.financial_info.employment_status:
                existing_profile.financial_info.employment_status = new_data.financial_info.employment_status
            
            if new_data.financial_info.employer_name and not existing_profile.financial_info.employer_name:
                existing_profile.financial_info.employer_name = new_data.financial_info.employer_name
            
            if new_data.financial_info.total_debt and not existing_profile.financial_info.total_debt:
                existing_profile.financial_info.total_debt = new_data.financial_info.total_debt
            
            if new_data.financial_info.monthly_debt_payments and not existing_profile.financial_info.monthly_debt_payments:
                existing_profile.financial_info.monthly_debt_payments = new_data.financial_info.monthly_debt_payments
            
            if new_data.financial_info.assets_value and not existing_profile.financial_info.assets_value:
                existing_profile.financial_info.assets_value = new_data.financial_info.assets_value
            
            if new_data.financial_info.bank_balance and not existing_profile.financial_info.bank_balance:
                existing_profile.financial_info.bank_balance = new_data.financial_info.bank_balance
            
            # Merge household information
            if new_data.household_info.household_size and not existing_profile.household_info.household_size:
                existing_profile.household_info.household_size = new_data.household_info.household_size
            
            if new_data.household_info.dependents and not existing_profile.household_info.dependents:
                existing_profile.household_info.dependents = new_data.household_info.dependents
            
            if new_data.household_info.spouse_income and not existing_profile.household_info.spouse_income:
                existing_profile.household_info.spouse_income = new_data.household_info.spouse_income
            
            # Update extraction confidence (use highest)
            existing_profile.extraction_confidence = max(
                existing_profile.extraction_confidence,
                new_data.extraction_confidence
            )
            
            return existing_profile
            
        except Exception as e:
            logger.error(f"Failed to merge profile data: {str(e)}")
            return existing_profile
    
    def _calculate_extraction_confidence(self, profile: ApplicantProfile, reasoning: List[str]) -> float:
        """
        Calculate overall extraction confidence.
        
        Args:
            profile: Applicant profile
            reasoning: Reasoning log
            
        Returns:
            Confidence score between 0 and 1
        """
        try:
            confidence_factors = []
            
            # Personal information completeness
            personal_fields = [
                profile.personal_info.full_name,
                profile.personal_info.emirates_id,
                profile.personal_info.phone_number,
                profile.personal_info.email
            ]
            personal_completeness = sum(1 for field in personal_fields if field) / len(personal_fields)
            confidence_factors.append(personal_completeness * 0.3)
            
            # Financial information completeness
            financial_fields = [
                profile.financial_info.monthly_income,
                profile.financial_info.employment_status,
                profile.financial_info.total_debt
            ]
            financial_completeness = sum(1 for field in financial_fields if field) / len(financial_fields)
            confidence_factors.append(financial_completeness * 0.4)
            
            # Household information completeness
            household_fields = [
                profile.household_info.household_size,
                profile.household_info.dependents
            ]
            household_completeness = sum(1 for field in household_fields if field) / len(household_fields)
            confidence_factors.append(household_completeness * 0.2)
            
            # Data consistency check
            consistency_score = self._check_data_consistency(profile)
            confidence_factors.append(consistency_score * 0.1)
            
            overall_confidence = sum(confidence_factors)
            
            reasoning.append(f"Confidence calculation: personal={personal_completeness:.2f}, "
                           f"financial={financial_completeness:.2f}, "
                           f"household={household_completeness:.2f}, "
                           f"consistency={consistency_score:.2f}")
            
            return min(1.0, max(0.0, overall_confidence))
            
        except Exception as e:
            logger.error(f"Failed to calculate extraction confidence: {str(e)}")
            return 0.5  # Default moderate confidence
    
    def _check_data_consistency(self, profile: ApplicantProfile) -> float:
        """
        Check data consistency across extracted information.
        
        Args:
            profile: Applicant profile
            
        Returns:
            Consistency score between 0 and 1
        """
        try:
            consistency_score = 1.0
            
            # Check income vs employment consistency
            if profile.financial_info.monthly_income and profile.financial_info.employment_status:
                if profile.financial_info.employment_status.lower() == "unemployed" and profile.financial_info.monthly_income > 0:
                    consistency_score -= 0.3
                elif profile.financial_info.employment_status.lower() == "employed" and profile.financial_info.monthly_income == 0:
                    consistency_score -= 0.3
            
            # Check household size vs dependents consistency
            if profile.household_info.household_size and profile.household_info.dependents:
                if profile.household_info.dependents >= profile.household_info.household_size:
                    consistency_score -= 0.2
            
            # Check debt vs income consistency
            if (profile.financial_info.monthly_income and 
                profile.financial_info.total_debt and 
                profile.financial_info.monthly_income > 0):
                
                dti = profile.financial_info.total_debt / (profile.financial_info.monthly_income * 12)
                if dti > 2.0:  # Unrealistically high DTI
                    consistency_score -= 0.2
            
            return max(0.0, consistency_score)
            
        except Exception as e:
            logger.error(f"Failed to check data consistency: {str(e)}")
            return 0.5  # Default moderate consistency
    
    def _create_error_result(self, error_message: str, reasoning: List[str], start_time: float) -> Dict[str, Any]:
        """
        Create error result for failed extraction.
        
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
            "applicant_profile": None,
            "confidence": 0.0,
            "reasoning": reasoning,
            "execution_time": execution_time
        }


# Global extraction agent instance
extraction_agent = ExtractionAgent()
