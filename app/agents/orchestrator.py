"""
Orchestrator agent for coordinating the social support application workflow.
Manages the execution of extraction, validation, eligibility, and decision agents.
"""

import logging
import time
from typing import Dict, Any, List, Optional
from datetime import datetime
from pathlib import Path

from app.config import settings
from app.api.schemas import (
    Case, CaseStatus, DecisionType, AgentTrace, 
    OrchestrationStep, ApplicantProfile, ValidationResult,
    EligibilityResult, DecisionPacket
)
from app.agents.extraction_agent import ExtractionAgent
from app.agents.validation_agent import ValidationAgent
from app.agents.eligibility_agent import EligibilityAgent
from app.agents.decision_agent import DecisionAgent
from app.services.observability import observability
from app.services.rag_service import rag_service

logger = logging.getLogger(__name__)


class Orchestrator:
    """Orchestrator for managing the social support application workflow."""
    
    def __init__(self):
        """Initialize orchestrator."""
        self.extraction_agent = ExtractionAgent()
        self.validation_agent = ValidationAgent()
        self.eligibility_agent = EligibilityAgent()
        self.decision_agent = DecisionAgent()
        
        # Define orchestration steps
        self.steps = [
            OrchestrationStep(
                step_name="document_extraction",
                agent_name="extraction_agent",
                input_schema={"documents": "list", "case_id": "str"},
                output_schema={"applicant_profile": "ApplicantProfile"},
                max_retries=1,
                timeout_seconds=300
            ),
            OrchestrationStep(
                step_name="data_validation",
                agent_name="validation_agent", 
                input_schema={"applicant_profile": "ApplicantProfile", "documents": "list"},
                output_schema={"validation_result": "ValidationResult"},
                max_retries=1,
                timeout_seconds=180
            ),
            OrchestrationStep(
                step_name="eligibility_assessment",
                agent_name="eligibility_agent",
                input_schema={"applicant_profile": "ApplicantProfile", "validation_result": "ValidationResult"},
                output_schema={"eligibility_result": "EligibilityResult"},
                max_retries=1,
                timeout_seconds=120
            ),
            OrchestrationStep(
                step_name="decision_making",
                agent_name="decision_agent",
                input_schema={"eligibility_result": "EligibilityResult", "applicant_profile": "ApplicantProfile"},
                output_schema={"decision_packet": "DecisionPacket"},
                max_retries=1,
                timeout_seconds=60
            )
        ]
    
    def run_orchestration(self, case: Case) -> Case:
        """
        Run the complete orchestration workflow for a case.
        
        Args:
            case: Case to process
            
        Returns:
            Updated case with results
        """
        start_time = time.time()
        
        # Create trace for observability
        with observability.trace_context(
            name="orchestration_workflow",
            input_data={"case_id": case.case_id, "document_count": len(case.documents)},
            metadata={"workflow_version": "1.0"}
        ) as trace_id:
            
            try:
                logger.info(f"Starting orchestration for case {case.case_id}")
                
                # Update case status
                case.status = CaseStatus.EXTRACTING
                case.updated_at = datetime.utcnow()
                
                # Step 1: Document Extraction
                case = self._run_extraction_step(case, trace_id)
                
                if case.status == CaseStatus.ERROR:
                    return case
                
                # Step 2: Data Validation
                case = self._run_validation_step(case, trace_id)
                
                if case.status == CaseStatus.ERROR:
                    return case
                
                # Step 3: Eligibility Assessment
                case = self._run_eligibility_step(case, trace_id)
                
                if case.status == CaseStatus.ERROR:
                    return case
                
                # Step 4: Decision Making
                case = self._run_decision_step(case, trace_id)
                
                # Final status update
                if case.status != CaseStatus.ERROR:
                    case.status = CaseStatus.COMPLETED
                
                case.updated_at = datetime.utcnow()
                
                # Log completion
                execution_time = time.time() - start_time
                logger.info(f"Orchestration completed for case {case.case_id} in {execution_time:.2f}s")
                
                return case
                
            except Exception as e:
                logger.error(f"Orchestration failed for case {case.case_id}: {str(e)}")
                case.status = CaseStatus.ERROR
                case.error_log.append(f"Orchestration error: {str(e)}")
                case.updated_at = datetime.utcnow()
                
                # Log error to observability
                if trace_id:
                    observability.log_error(trace_id, "orchestration_error", str(e))
                
                return case
    
    def _run_extraction_step(self, case: Case, trace_id: str) -> Case:
        """Run document extraction step."""
        try:
            logger.info(f"Running extraction step for case {case.case_id}")
            
            # Update case status
            case.status = CaseStatus.EXTRACTING
            case.updated_at = datetime.utcnow()
            
            # Prepare input data
            input_data = {
                "documents": [doc.dict() for doc in case.documents],
                "case_id": case.case_id
            }
            
            # Run extraction agent
            with observability.span_context(
                trace_id, 
                "extraction_step", 
                input_data,
                metadata={"step": "document_extraction"}
            ) as span_id:
                
                result = self.extraction_agent.extract_information(input_data)
                
                if result["success"]:
                    case.applicant_profile = result["applicant_profile"]
                    case.processing_notes.append("Document extraction completed successfully")
                    
                    # Log agent trace
                    agent_trace = AgentTrace(
                        agent_name="extraction_agent",
                        step="document_extraction",
                        input_data=input_data,
                        output_data=result,
                        reasoning=result.get("reasoning", []),
                        confidence=result.get("confidence", 0.0),
                        execution_time=result.get("execution_time", 0.0),
                        timestamp=datetime.utcnow()
                    )
                    case.agent_traces.append(agent_trace.dict())
                    
                    logger.info(f"Extraction completed for case {case.case_id}")
                else:
                    case.status = CaseStatus.ERROR
                    case.error_log.append(f"Extraction failed: {result.get('error', 'Unknown error')}")
                    logger.error(f"Extraction failed for case {case.case_id}: {result.get('error')}")
                
                return case
                
        except Exception as e:
            logger.error(f"Extraction step failed for case {case.case_id}: {str(e)}")
            case.status = CaseStatus.ERROR
            case.error_log.append(f"Extraction step error: {str(e)}")
            return case
    
    def _run_validation_step(self, case: Case, trace_id: str) -> Case:
        """Run data validation step."""
        try:
            logger.info(f"Running validation step for case {case.case_id}")
            
            # Update case status
            case.status = CaseStatus.VALIDATING
            case.updated_at = datetime.utcnow()
            
            # Prepare input data
            input_data = {
                "applicant_profile": case.applicant_profile.dict() if case.applicant_profile else {},
                "documents": [doc.dict() for doc in case.documents]
            }
            
            # Run validation agent
            with observability.span_context(
                trace_id,
                "validation_step",
                input_data,
                metadata={"step": "data_validation"}
            ) as span_id:
                
                result = self.validation_agent.validate_data(input_data)
                
                if result["success"]:
                    case.validation_result = result["validation_result"]
                    case.processing_notes.append("Data validation completed successfully")
                    
                    # Log agent trace
                    agent_trace = AgentTrace(
                        agent_name="validation_agent",
                        step="data_validation",
                        input_data=input_data,
                        output_data=result,
                        reasoning=result.get("reasoning", []),
                        confidence=result.get("confidence", 0.0),
                        execution_time=result.get("execution_time", 0.0),
                        timestamp=datetime.utcnow()
                    )
                    case.agent_traces.append(agent_trace.dict())
                    
                    logger.info(f"Validation completed for case {case.case_id}")
                else:
                    case.status = CaseStatus.ERROR
                    case.error_log.append(f"Validation failed: {result.get('error', 'Unknown error')}")
                    logger.error(f"Validation failed for case {case.case_id}: {result.get('error')}")
                
                return case
                
        except Exception as e:
            logger.error(f"Validation step failed for case {case.case_id}: {str(e)}")
            case.status = CaseStatus.ERROR
            case.error_log.append(f"Validation step error: {str(e)}")
            return case
    
    def _run_eligibility_step(self, case: Case, trace_id: str) -> Case:
        """Run eligibility assessment step."""
        try:
            logger.info(f"Running eligibility step for case {case.case_id}")
            
            # Update case status
            case.status = CaseStatus.ELIGIBILITY_CHECK
            case.updated_at = datetime.utcnow()
            
            # Prepare input data
            input_data = {
                "applicant_profile": case.applicant_profile.dict() if case.applicant_profile else {},
                "validation_result": case.validation_result.dict() if case.validation_result else {}
            }
            
            # Run eligibility agent
            with observability.span_context(
                trace_id,
                "eligibility_step",
                input_data,
                metadata={"step": "eligibility_assessment"}
            ) as span_id:
                
                result = self.eligibility_agent.assess_eligibility(input_data)
                
                if result["success"]:
                    case.eligibility_result = result["eligibility_result"]
                    case.processing_notes.append("Eligibility assessment completed successfully")
                    
                    # Log agent trace
                    agent_trace = AgentTrace(
                        agent_name="eligibility_agent",
                        step="eligibility_assessment",
                        input_data=input_data,
                        output_data=result,
                        reasoning=result.get("reasoning", []),
                        confidence=result.get("confidence", 0.0),
                        execution_time=result.get("execution_time", 0.0),
                        timestamp=datetime.utcnow()
                    )
                    case.agent_traces.append(agent_trace.dict())
                    
                    logger.info(f"Eligibility assessment completed for case {case.case_id}")
                else:
                    case.status = CaseStatus.ERROR
                    case.error_log.append(f"Eligibility assessment failed: {result.get('error', 'Unknown error')}")
                    logger.error(f"Eligibility assessment failed for case {case.case_id}: {result.get('error')}")
                
                return case
                
        except Exception as e:
            logger.error(f"Eligibility step failed for case {case.case_id}: {str(e)}")
            case.status = CaseStatus.ERROR
            case.error_log.append(f"Eligibility step error: {str(e)}")
            return case
    
    def _run_decision_step(self, case: Case, trace_id: str) -> Case:
        """Run decision making step."""
        try:
            logger.info(f"Running decision step for case {case.case_id}")
            
            # Update case status
            case.status = CaseStatus.DECISION_PENDING
            case.updated_at = datetime.utcnow()
            
            # Prepare input data
            input_data = {
                "eligibility_result": case.eligibility_result.dict() if case.eligibility_result else {},
                "applicant_profile": case.applicant_profile.dict() if case.applicant_profile else {}
            }
            
            # Run decision agent
            with observability.span_context(
                trace_id,
                "decision_step",
                input_data,
                metadata={"step": "decision_making"}
            ) as span_id:
                
                result = self.decision_agent.make_decision(input_data)
                
                if result["success"]:
                    case.decision_packet = result["decision_packet"]
                    case.processing_notes.append("Decision making completed successfully")
                    
                    # Log agent trace
                    agent_trace = AgentTrace(
                        agent_name="decision_agent",
                        step="decision_making",
                        input_data=input_data,
                        output_data=result,
                        reasoning=result.get("reasoning", []),
                        confidence=result.get("confidence", 0.0),
                        execution_time=result.get("execution_time", 0.0),
                        timestamp=datetime.utcnow()
                    )
                    case.agent_traces.append(agent_trace.dict())
                    
                    logger.info(f"Decision making completed for case {case.case_id}")
                else:
                    case.status = CaseStatus.ERROR
                    case.error_log.append(f"Decision making failed: {result.get('error', 'Unknown error')}")
                    logger.error(f"Decision making failed for case {case.case_id}: {result.get('error')}")
                
                return case
                
        except Exception as e:
            logger.error(f"Decision step failed for case {case.case_id}: {str(e)}")
            case.status = CaseStatus.ERROR
            case.error_log.append(f"Decision step error: {str(e)}")
            return case
    
    def get_case_status(self, case: Case) -> Dict[str, Any]:
        """
        Get current case status and progress.
        
        Args:
            case: Case to check
            
        Returns:
            Status information
        """
        status_mapping = {
            CaseStatus.CREATED: {"progress": 0, "step": "Case created"},
            CaseStatus.EXTRACTING: {"progress": 25, "step": "Extracting document information"},
            CaseStatus.VALIDATING: {"progress": 50, "step": "Validating extracted data"},
            CaseStatus.ELIGIBILITY_CHECK: {"progress": 75, "step": "Assessing eligibility"},
            CaseStatus.DECISION_PENDING: {"progress": 90, "step": "Making final decision"},
            CaseStatus.COMPLETED: {"progress": 100, "step": "Processing completed"},
            CaseStatus.ERROR: {"progress": 0, "step": "Error occurred"}
        }
        
        status_info = status_mapping.get(case.status, {"progress": 0, "step": "Unknown status"})
        
        return {
            "case_id": case.case_id,
            "status": case.status.value,
            "progress_percentage": status_info["progress"],
            "current_step": status_info["step"],
            "last_updated": case.updated_at,
            "processing_notes": case.processing_notes,
            "error_log": case.error_log
        }
    
    def retry_failed_step(self, case: Case, step_name: str) -> Case:
        """
        Retry a failed step.
        
        Args:
            case: Case to retry
            step_name: Name of step to retry
            
        Returns:
            Updated case
        """
        try:
            logger.info(f"Retrying step {step_name} for case {case.case_id}")
            
            # Clear previous error
            case.error_log = [error for error in case.error_log if step_name not in error]
            
            # Retry based on step name
            if step_name == "document_extraction":
                return self._run_extraction_step(case, None)
            elif step_name == "data_validation":
                return self._run_validation_step(case, None)
            elif step_name == "eligibility_assessment":
                return self._run_eligibility_step(case, None)
            elif step_name == "decision_making":
                return self._run_decision_step(case, None)
            else:
                case.error_log.append(f"Unknown step name: {step_name}")
                return case
                
        except Exception as e:
            logger.error(f"Retry failed for step {step_name}: {str(e)}")
            case.error_log.append(f"Retry error: {str(e)}")
            return case


# Global orchestrator instance
orchestrator = Orchestrator()
