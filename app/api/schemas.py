"""
Pydantic schemas for API contracts and data models.
Defines all request/response models and internal data structures.
"""

from datetime import datetime
from enum import Enum
from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field, validator
import uuid


# Enums
class DocumentType(str, Enum):
    """Document types for classification."""
    APPLICATION_FORM = "application_form"
    BANK_STATEMENT = "bank_statement"
    EMIRATES_ID = "emirates_id"
    RESUME = "resume"
    ASSETS_LIABILITIES = "assets_liabilities"
    CREDIT_REPORT = "credit_report"
    OTHER = "other"


class CaseStatus(str, Enum):
    """Case processing status."""
    CREATED = "created"
    EXTRACTING = "extracting"
    VALIDATING = "validating"
    ELIGIBILITY_CHECK = "eligibility_check"
    DECISION_PENDING = "decision_pending"
    COMPLETED = "completed"
    ERROR = "error"


class DecisionType(str, Enum):
    """Final decision types."""
    APPROVED = "approved"
    SOFT_DECLINE = "soft_decline"
    MANUAL_REVIEW = "manual_review"
    ERROR = "error"


class ConfidenceLevel(str, Enum):
    """Confidence levels for validation."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


# Base Models
class BaseResponse(BaseModel):
    """Base response model with common fields."""
    success: bool = True
    message: str = "Operation completed successfully"
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ErrorResponse(BaseResponse):
    """Error response model."""
    success: bool = False
    error_code: Optional[str] = None
    details: Optional[Dict[str, Any]] = None


# Document Models
class DocumentInfo(BaseModel):
    """Document information."""
    document_type: DocumentType
    filename: str
    file_size: int
    content_type: str
    upload_timestamp: datetime = Field(default_factory=datetime.utcnow)
    processing_status: str = "pending"
    extracted_text: Optional[str] = None
    confidence_score: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ProcessedDocument(DocumentInfo):
    """Processed document with extracted data."""
    structured_data: Dict[str, Any] = Field(default_factory=dict)
    validation_checks: List[Dict[str, Any]] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


# Applicant Profile Models
class PersonalInfo(BaseModel):
    """Personal information extracted from documents."""
    full_name: Optional[str] = None
    emirates_id: Optional[str] = None
    date_of_birth: Optional[str] = None
    nationality: Optional[str] = None
    phone_number: Optional[str] = None
    email: Optional[str] = None
    address: Optional[str] = None
    marital_status: Optional[str] = None


class FinancialInfo(BaseModel):
    """Financial information extracted from documents."""
    monthly_income: Optional[float] = None
    employment_status: Optional[str] = None
    employer_name: Optional[str] = None
    employment_duration_months: Optional[int] = None
    total_debt: Optional[float] = None
    monthly_debt_payments: Optional[float] = None
    assets_value: Optional[float] = None
    bank_balance: Optional[float] = None
    credit_score: Optional[int] = None


class HouseholdInfo(BaseModel):
    """Household information."""
    household_size: int = 1
    dependents: int = 0
    spouse_income: Optional[float] = None
    children_ages: List[int] = Field(default_factory=list)
    housing_type: Optional[str] = None
    rent_amount: Optional[float] = None


class ApplicantProfile(BaseModel):
    """Complete applicant profile."""
    personal_info: PersonalInfo = Field(default_factory=PersonalInfo)
    financial_info: FinancialInfo = Field(default_factory=FinancialInfo)
    household_info: HouseholdInfo = Field(default_factory=HouseholdInfo)
    extraction_confidence: float = 0.0
    last_updated: datetime = Field(default_factory=datetime.utcnow)


# Validation Models
class ValidationCheck(BaseModel):
    """Individual validation check result."""
    check_name: str
    description: str
    passed: bool
    confidence: float
    details: Dict[str, Any] = Field(default_factory=dict)
    error_message: Optional[str] = None


class ValidationResult(BaseModel):
    """Overall validation result."""
    overall_confidence: float
    checks: List[ValidationCheck] = Field(default_factory=list)
    cross_document_consistency: float = 0.0
    data_quality_score: float = 0.0
    requires_manual_review: bool = False


# ML Models
class FeatureVector(BaseModel):
    """Feature vector for ML model."""
    monthly_income: float
    household_size: int
    debt_to_income: float
    employment_stability: float
    validation_confidence: float
    
    @validator('debt_to_income')
    def validate_dti(cls, v):
        """Validate debt-to-income ratio."""
        if v < 0 or v > 2.0:
            raise ValueError("Debt-to-income ratio must be between 0 and 2.0")
        return v
    
    @validator('employment_stability')
    def validate_employment_stability(cls, v):
        """Validate employment stability score."""
        if v < 0 or v > 1.0:
            raise ValueError("Employment stability must be between 0 and 1.0")
        return v


class EligibilityResult(BaseModel):
    """Eligibility assessment result."""
    probability: float
    confidence: float
    feature_importance: Dict[str, float] = Field(default_factory=dict)
    reason_codes: List[str] = Field(default_factory=list)
    policy_violations: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)


# Decision Models
class DecisionReason(BaseModel):
    """Decision reasoning."""
    reason_code: str
    description: str
    impact: str  # positive, negative, neutral
    confidence: float


class Recommendation(BaseModel):
    """Recommendation for applicant."""
    type: str  # upskilling, job_match, financial_advice, etc.
    title: str
    description: str
    priority: str  # high, medium, low
    url: Optional[str] = None
    eligibility_criteria: List[str] = Field(default_factory=list)


class DecisionPacket(BaseModel):
    """Complete decision packet."""
    decision: DecisionType
    probability: float
    confidence: float
    reasons: List[DecisionReason] = Field(default_factory=list)
    recommendations: List[Recommendation] = Field(default_factory=list)
    policy_references: List[str] = Field(default_factory=list)
    next_steps: List[str] = Field(default_factory=list)
    review_required: bool = False
    review_deadline: Optional[datetime] = None


# Case Models
class Case(BaseModel):
    """Complete case information."""
    case_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: CaseStatus = CaseStatus.CREATED
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    
    # Documents
    documents: List[DocumentInfo] = Field(default_factory=list)
    
    # Processing results
    applicant_profile: Optional[ApplicantProfile] = None
    validation_result: Optional[ValidationResult] = None
    eligibility_result: Optional[EligibilityResult] = None
    decision_packet: Optional[DecisionPacket] = None
    
    # Metadata
    processing_notes: List[str] = Field(default_factory=list)
    error_log: List[str] = Field(default_factory=list)
    agent_traces: List[Dict[str, Any]] = Field(default_factory=list)


# API Request/Response Models
class IntakeRequest(BaseModel):
    """Request model for document intake."""
    case_id: Optional[str] = None
    applicant_name: Optional[str] = None
    notes: Optional[str] = None


class IntakeResponse(BaseResponse):
    """Response model for document intake."""
    case_id: str
    documents_received: int
    estimated_processing_time: str = "5-10 minutes"


class RunOrchestrationRequest(BaseModel):
    """Request model for running orchestration."""
    case_id: str
    force_retry: bool = False


class RunOrchestrationResponse(BaseResponse):
    """Response model for orchestration run."""
    case_id: str
    status: CaseStatus
    estimated_completion_time: str


class StatusResponse(BaseResponse):
    """Response model for case status."""
    case_id: str
    status: CaseStatus
    progress_percentage: float
    current_step: str
    last_updated: datetime
    estimated_completion: Optional[datetime] = None


class ResultResponse(BaseResponse):
    """Response model for case results."""
    case_id: str
    case: Case


class ChatRequest(BaseModel):
    """Request model for chat."""
    case_id: str
    message: str
    include_context: bool = True


class ChatResponse(BaseResponse):
    """Response model for chat."""
    response: str
    sources: List[str] = Field(default_factory=list)
    confidence: float = 0.0


# Agent Models
class AgentTrace(BaseModel):
    """Agent execution trace."""
    agent_name: str
    step: str
    input_data: Dict[str, Any]
    output_data: Dict[str, Any]
    reasoning: List[str] = Field(default_factory=list)
    confidence: float
    execution_time: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    errors: List[str] = Field(default_factory=list)


class OrchestrationStep(BaseModel):
    """Orchestration step definition."""
    step_name: str
    agent_name: str
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    retry_count: int = 0
    max_retries: int = 1
    timeout_seconds: int = 300


# RAG Models
class RAGQuery(BaseModel):
    """RAG query model."""
    query: str
    filters: Dict[str, Any] = Field(default_factory=dict)
    top_k: int = 5
    include_metadata: bool = True


class RAGResult(BaseModel):
    """RAG query result."""
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    score: float
    source: str


class RAGResponse(BaseModel):
    """RAG response model."""
    results: List[RAGResult]
    query: str
    total_results: int
    processing_time: float
