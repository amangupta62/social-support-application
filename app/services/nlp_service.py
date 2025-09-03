"""
NLP service for text processing and information extraction.
Handles structured data extraction from OCR text.
"""

import re
import logging
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, date
import json

from app.config import settings
from app.api.schemas import DocumentType, PersonalInfo, FinancialInfo, HouseholdInfo

logger = logging.getLogger(__name__)


class NLPService:
    """NLP service for text processing and information extraction."""
    
    def __init__(self):
        """Initialize NLP service."""
        self.patterns = self._compile_patterns()
    
    def _compile_patterns(self) -> Dict[str, re.Pattern]:
        """Compile regex patterns for information extraction."""
        return {
            'emirates_id': re.compile(r'\b\d{3}-\d{4}-\d{7}-\d\b'),
            'phone': re.compile(r'(\+971|971)?[\s-]?(\d{2,3})[\s-]?(\d{3,4})[\s-]?(\d{3,4})'),
            'email': re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
            'date': re.compile(r'\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b'),
            'amount': re.compile(r'(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:AED|AED|د\.إ)'),
            'account_number': re.compile(r'\b\d{10,20}\b'),
            'address': re.compile(r'\b\d{1,5}\s+[A-Za-z\s]+(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|Boulevard|Blvd|Villa|Apartment|Apt)\b', re.IGNORECASE),
        }
    
    def extract_personal_info(self, text: str) -> PersonalInfo:
        """
        Extract personal information from text.
        
        Args:
            text: Input text
            
        Returns:
            PersonalInfo object
        """
        info = PersonalInfo()
        
        # Extract Emirates ID
        emirates_id_match = self.patterns['emirates_id'].search(text)
        if emirates_id_match:
            info.emirates_id = emirates_id_match.group()
        
        # Extract phone number
        phone_match = self.patterns['phone'].search(text)
        if phone_match:
            info.phone_number = phone_match.group()
        
        # Extract email
        email_match = self.patterns['email'].search(text)
        if email_match:
            info.email = email_match.group()
        
        # Extract name (simple heuristic)
        name_match = re.search(r'Name:\s*([A-Za-z\s]+)', text, re.IGNORECASE)
        if name_match:
            info.full_name = name_match.group(1).strip()
        
        # Extract date of birth
        dob_match = re.search(r'(?:Date of Birth|DOB|Birth Date):\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})', text, re.IGNORECASE)
        if dob_match:
            info.date_of_birth = dob_match.group(1)
        
        # Extract nationality
        nationality_match = re.search(r'Nationality:\s*([A-Za-z\s]+)', text, re.IGNORECASE)
        if nationality_match:
            info.nationality = nationality_match.group(1).strip()
        
        # Extract address
        address_match = self.patterns['address'].search(text)
        if address_match:
            info.address = address_match.group()
        
        # Extract marital status
        marital_match = re.search(r'(?:Marital Status|Status):\s*([A-Za-z\s]+)', text, re.IGNORECASE)
        if marital_match:
            info.marital_status = marital_match.group(1).strip()
        
        return info
    
    def extract_financial_info(self, text: str) -> FinancialInfo:
        """
        Extract financial information from text.
        
        Args:
            text: Input text
            
        Returns:
            FinancialInfo object
        """
        info = FinancialInfo()
        
        # Extract monthly income
        income_match = re.search(r'(?:Monthly Income|Income|Salary):\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:AED|AED|د\.إ)?', text, re.IGNORECASE)
        if income_match:
            income_str = income_match.group(1).replace(',', '')
            try:
                info.monthly_income = float(income_str)
            except ValueError:
                pass
        
        # Extract employment status
        employment_match = re.search(r'(?:Employment Status|Status):\s*([A-Za-z\s]+)', text, re.IGNORECASE)
        if employment_match:
            info.employment_status = employment_match.group(1).strip()
        
        # Extract employer name
        employer_match = re.search(r'(?:Employer|Company):\s*([A-Za-z\s]+)', text, re.IGNORECASE)
        if employer_match:
            info.employer_name = employer_match.group(1).strip()
        
        # Extract employment duration
        duration_match = re.search(r'(?:Employment Duration|Duration):\s*(\d+)\s*(?:months?|years?)', text, re.IGNORECASE)
        if duration_match:
            duration = int(duration_match.group(1))
            # Convert years to months if needed
            if 'year' in duration_match.group(0).lower():
                duration *= 12
            info.employment_duration_months = duration
        
        # Extract total debt
        debt_match = re.search(r'(?:Total Debt|Debt|Total Liabilities):\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:AED|AED|د\.إ)?', text, re.IGNORECASE)
        if debt_match:
            debt_str = debt_match.group(1).replace(',', '')
            try:
                info.total_debt = float(debt_str)
            except ValueError:
                pass
        
        # Extract monthly debt payments
        payments_match = re.search(r'(?:Monthly Payments|Debt Payments):\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:AED|AED|د\.إ)?', text, re.IGNORECASE)
        if payments_match:
            payments_str = payments_match.group(1).replace(',', '')
            try:
                info.monthly_debt_payments = float(payments_str)
            except ValueError:
                pass
        
        # Extract assets value
        assets_match = re.search(r'(?:Total Assets|Assets):\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:AED|AED|د\.إ)?', text, re.IGNORECASE)
        if assets_match:
            assets_str = assets_match.group(1).replace(',', '')
            try:
                info.assets_value = float(assets_str)
            except ValueError:
                pass
        
        # Extract bank balance
        balance_match = re.search(r'(?:Bank Balance|Balance|Closing Balance):\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:AED|AED|د\.إ)?', text, re.IGNORECASE)
        if balance_match:
            balance_str = balance_match.group(1).replace(',', '')
            try:
                info.bank_balance = float(balance_str)
            except ValueError:
                pass
        
        # Extract credit score
        credit_match = re.search(r'(?:Credit Score|Score):\s*(\d{3,4})', text, re.IGNORECASE)
        if credit_match:
            info.credit_score = int(credit_match.group(1))
        
        return info
    
    def extract_household_info(self, text: str) -> HouseholdInfo:
        """
        Extract household information from text.
        
        Args:
            text: Input text
            
        Returns:
            HouseholdInfo object
        """
        info = HouseholdInfo()
        
        # Extract household size
        household_match = re.search(r'(?:Household Size|Family Size):\s*(\d+)', text, re.IGNORECASE)
        if household_match:
            info.household_size = int(household_match.group(1))
        
        # Extract dependents
        dependents_match = re.search(r'(?:Dependents|Children):\s*(\d+)', text, re.IGNORECASE)
        if dependents_match:
            info.dependents = int(dependents_match.group(1))
        
        # Extract spouse income
        spouse_income_match = re.search(r'(?:Spouse Income|Partner Income):\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:AED|AED|د\.إ)?', text, re.IGNORECASE)
        if spouse_income_match:
            spouse_income_str = spouse_income_match.group(1).replace(',', '')
            try:
                info.spouse_income = float(spouse_income_str)
            except ValueError:
                pass
        
        # Extract children ages
        children_ages_match = re.search(r'(?:Children Ages|Ages):\s*([\d,\s]+)', text, re.IGNORECASE)
        if children_ages_match:
            ages_str = children_ages_match.group(1)
            try:
                ages = [int(age.strip()) for age in ages_str.split(',') if age.strip().isdigit()]
                info.children_ages = ages
            except ValueError:
                pass
        
        # Extract housing type
        housing_match = re.search(r'(?:Housing Type|Housing):\s*([A-Za-z\s]+)', text, re.IGNORECASE)
        if housing_match:
            info.housing_type = housing_match.group(1).strip()
        
        # Extract rent amount
        rent_match = re.search(r'(?:Rent|Rent Amount):\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:AED|AED|د\.إ)?', text, re.IGNORECASE)
        if rent_match:
            rent_str = rent_match.group(1).replace(',', '')
            try:
                info.rent_amount = float(rent_str)
            except ValueError:
                pass
        
        return info
    
    def extract_structured_data(self, text: str, document_type: DocumentType) -> Dict[str, Any]:
        """
        Extract structured data from text based on document type.
        
        Args:
            text: Input text
            document_type: Type of document
            
        Returns:
            Dictionary with structured data
        """
        result = {
            'personal_info': self.extract_personal_info(text).dict(),
            'financial_info': self.extract_financial_info(text).dict(),
            'household_info': self.extract_household_info(text).dict(),
            'document_type': document_type.value,
            'extraction_confidence': self._calculate_extraction_confidence(text, document_type)
        }
        
        # Document-specific extractions
        if document_type == DocumentType.BANK_STATEMENT:
            result.update(self._extract_bank_statement_data(text))
        elif document_type == DocumentType.ASSETS_LIABILITIES:
            result.update(self._extract_assets_liabilities_data(text))
        elif document_type == DocumentType.CREDIT_REPORT:
            result.update(self._extract_credit_report_data(text))
        
        return result
    
    def _extract_bank_statement_data(self, text: str) -> Dict[str, Any]:
        """Extract bank statement specific data."""
        data = {}
        
        # Extract account number
        account_match = re.search(r'(?:Account Number|Account):\s*(\d{10,20})', text, re.IGNORECASE)
        if account_match:
            data['account_number'] = account_match.group(1)
        
        # Extract statement period
        period_match = re.search(r'(?:Statement Period|Period):\s*([\d/-\s]+)', text, re.IGNORECASE)
        if period_match:
            data['statement_period'] = period_match.group(1).strip()
        
        # Extract opening and closing balances
        opening_match = re.search(r'(?:Opening Balance):\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:AED|AED|د\.إ)?', text, re.IGNORECASE)
        if opening_match:
            data['opening_balance'] = float(opening_match.group(1).replace(',', ''))
        
        closing_match = re.search(r'(?:Closing Balance):\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:AED|AED|د\.إ)?', text, re.IGNORECASE)
        if closing_match:
            data['closing_balance'] = float(closing_match.group(1).replace(',', ''))
        
        return data
    
    def _extract_assets_liabilities_data(self, text: str) -> Dict[str, Any]:
        """Extract assets and liabilities specific data."""
        data = {}
        
        # Extract net worth
        net_worth_match = re.search(r'(?:Net Worth):\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:AED|AED|د\.إ)?', text, re.IGNORECASE)
        if net_worth_match:
            data['net_worth'] = float(net_worth_match.group(1).replace(',', ''))
        
        return data
    
    def _extract_credit_report_data(self, text: str) -> Dict[str, Any]:
        """Extract credit report specific data."""
        data = {}
        
        # Extract credit score
        score_match = re.search(r'(?:Credit Score|Score):\s*(\d{3,4})', text, re.IGNORECASE)
        if score_match:
            data['credit_score'] = int(score_match.group(1))
        
        return data
    
    def _calculate_extraction_confidence(self, text: str, document_type: DocumentType) -> float:
        """
        Calculate confidence score for extraction.
        
        Args:
            text: Input text
            document_type: Type of document
            
        Returns:
            Confidence score between 0 and 1
        """
        confidence = 0.0
        
        # Base confidence from text length and structure
        if len(text) > 100:
            confidence += 0.3
        if len(text) > 500:
            confidence += 0.2
        
        # Pattern matches boost confidence
        pattern_matches = 0
        for pattern_name, pattern in self.patterns.items():
            if pattern.search(text):
                pattern_matches += 1
        
        confidence += min(0.3, pattern_matches * 0.05)
        
        # Document type specific checks
        if document_type == DocumentType.APPLICATION_FORM:
            if 'application' in text.lower() and 'personal' in text.lower():
                confidence += 0.2
        elif document_type == DocumentType.BANK_STATEMENT:
            if 'bank' in text.lower() and 'statement' in text.lower():
                confidence += 0.2
        elif document_type == DocumentType.EMIRATES_ID:
            if self.patterns['emirates_id'].search(text):
                confidence += 0.3
        
        return min(1.0, confidence)
    
    def validate_extracted_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate extracted data for consistency and completeness.
        
        Args:
            data: Extracted data
            
        Returns:
            Validation results
        """
        validation_results = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'confidence': 0.0
        }
        
        personal_info = data.get('personal_info', {})
        financial_info = data.get('financial_info', {})
        household_info = data.get('household_info', {})
        
        # Check required fields
        required_personal = ['full_name', 'emirates_id']
        for field in required_personal:
            if not personal_info.get(field):
                validation_results['errors'].append(f"Missing required personal field: {field}")
                validation_results['is_valid'] = False
        
        # Check financial consistency
        monthly_income = financial_info.get('monthly_income', 0)
        total_debt = financial_info.get('total_debt', 0)
        monthly_payments = financial_info.get('monthly_debt_payments', 0)
        
        if monthly_income > 0 and total_debt > 0:
            dti = total_debt / (monthly_income * 12) if monthly_income > 0 else 0
            if dti > 1.0:
                validation_results['warnings'].append(f"High debt-to-income ratio: {dti:.2f}")
        
        # Check household consistency
        household_size = household_info.get('household_size', 1)
        dependents = household_info.get('dependents', 0)
        
        if dependents >= household_size:
            validation_results['warnings'].append("Dependents count >= household size")
        
        # Calculate overall confidence
        confidence = data.get('extraction_confidence', 0.0)
        if validation_results['is_valid']:
            confidence += 0.1
        if not validation_results['warnings']:
            confidence += 0.1
        
        validation_results['confidence'] = min(1.0, confidence)
        
        return validation_results


# Global NLP service instance
nlp_service = NLPService()
