"""
FastAPI main application with all endpoints for social support workflow.
Provides REST API for document intake, orchestration, status checking, and chat.
"""

import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import shutil

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from app.config import settings
from app.api.schemas import (
    IntakeRequest, IntakeResponse, RunOrchestrationRequest, RunOrchestrationResponse,
    StatusResponse, ResultResponse, ChatRequest, ChatResponse, Case, CaseStatus,
    DocumentType, DocumentInfo, ErrorResponse
)
from app.agents.orchestrator import orchestrator
from app.services.rag_service import rag_service
from app.services.observability import observability

# Configure logging
logging.basicConfig(level=getattr(logging, settings.log_level))
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Social Support Application Workflow API",
    description="API for automating social support application workflows",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage for cases (in production, use database)
cases_storage = {}

# Create data directories
settings.ensure_directories()


@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Social Support Application Workflow API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=dict)
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0",
        "services": {
            "orchestrator": "available",
            "rag_service": "available",
            "observability": "enabled" if settings.has_langfuse else "disabled"
        }
    }


@app.post("/intake", response_model=IntakeResponse)
async def intake_documents(
    background_tasks: BackgroundTasks,
    application_form: Optional[UploadFile] = File(None),
    bank_statement: Optional[UploadFile] = File(None),
    emirates_id: Optional[UploadFile] = File(None),
    resume: Optional[UploadFile] = File(None),
    assets_liabilities: Optional[UploadFile] = File(None),
    credit_report: Optional[UploadFile] = File(None),
    request: IntakeRequest = Depends()
):
    """
    Intake documents for social support application.
    
    Args:
        background_tasks: Background tasks for file processing
        application_form: Application form document
        bank_statement: Bank statement document
        emirates_id: Emirates ID document
        resume: Resume document
        assets_liabilities: Assets and liabilities document
        credit_report: Credit report document
        request: Intake request data
        
    Returns:
        Intake response with case ID
    """
    try:
        # Generate case ID
        case_id = request.case_id or str(uuid.uuid4())
        
        # Create case
        case = Case(
            case_id=case_id,
            status=CaseStatus.CREATED,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow()
        )
        
        # Process uploaded files
        documents = []
        uploaded_files = [
            (application_form, DocumentType.APPLICATION_FORM),
            (bank_statement, DocumentType.BANK_STATEMENT),
            (emirates_id, DocumentType.EMIRATES_ID),
            (resume, DocumentType.RESUME),
            (assets_liabilities, DocumentType.ASSETS_LIABILITIES),
            (credit_report, DocumentType.CREDIT_REPORT)
        ]
        
        for file, doc_type in uploaded_files:
            if file:
                # Save file
                file_path = await save_uploaded_file(file, case_id)
                
                # Create document info
                doc_info = DocumentInfo(
                    document_type=doc_type,
                    filename=file.filename,
                    file_size=file.size,
                    content_type=file.content_type,
                    upload_timestamp=datetime.utcnow(),
                    processing_status="uploaded",
                    metadata={"file_path": str(file_path)}
                )
                
                documents.append(doc_info)
        
        # Add documents to case
        case.documents = documents
        
        # Store case
        cases_storage[case_id] = case
        
        # Log intake
        logger.info(f"Intake completed for case {case_id} with {len(documents)} documents")
        
        return IntakeResponse(
            case_id=case_id,
            documents_received=len(documents),
            estimated_processing_time="5-10 minutes"
        )
        
    except Exception as e:
        logger.error(f"Intake failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Intake failed: {str(e)}")


@app.post("/run/{case_id}", response_model=RunOrchestrationResponse)
async def run_orchestration(case_id: str, request: RunOrchestrationRequest):
    """
    Run orchestration workflow for a case.
    
    Args:
        case_id: Case ID
        request: Orchestration request
        
    Returns:
        Orchestration response
    """
    try:
        # Get case
        case = cases_storage.get(case_id)
        if not case:
            raise HTTPException(status_code=404, detail="Case not found")
        
        # Check if already processing
        if case.status in [CaseStatus.EXTRACTING, CaseStatus.VALIDATING, CaseStatus.ELIGIBILITY_CHECK, CaseStatus.DECISION_PENDING]:
            return RunOrchestrationResponse(
                case_id=case_id,
                status=case.status,
                estimated_completion_time="Already processing"
            )
        
        # Run orchestration
        updated_case = orchestrator.run_orchestration(case)
        
        # Update stored case
        cases_storage[case_id] = updated_case
        
        logger.info(f"Orchestration started for case {case_id}")
        
        return RunOrchestrationResponse(
            case_id=case_id,
            status=updated_case.status,
            estimated_completion_time="5-10 minutes"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Orchestration failed for case {case_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Orchestration failed: {str(e)}")


@app.get("/status/{case_id}", response_model=StatusResponse)
async def get_case_status(case_id: str):
    """
    Get case status and progress.
    
    Args:
        case_id: Case ID
        
    Returns:
        Status response
    """
    try:
        # Get case
        case = cases_storage.get(case_id)
        if not case:
            raise HTTPException(status_code=404, detail="Case not found")
        
        # Get status information
        status_info = orchestrator.get_case_status(case)
        
        return StatusResponse(
            case_id=case_id,
            status=case.status,
            progress_percentage=status_info["progress_percentage"],
            current_step=status_info["current_step"],
            last_updated=case.updated_at,
            estimated_completion=None  # Could be calculated based on current step
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Status check failed for case {case_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Status check failed: {str(e)}")


@app.get("/result/{case_id}", response_model=ResultResponse)
async def get_case_result(case_id: str):
    """
    Get case result and decision packet.
    
    Args:
        case_id: Case ID
        
    Returns:
        Result response
    """
    try:
        # Get case
        case = cases_storage.get(case_id)
        if not case:
            raise HTTPException(status_code=404, detail="Case not found")
        
        # Check if processing is complete
        if case.status != CaseStatus.COMPLETED:
            raise HTTPException(status_code=400, detail="Case processing not complete")
        
        return ResultResponse(
            case_id=case_id,
            case=case
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Result retrieval failed for case {case_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Result retrieval failed: {str(e)}")


@app.post("/chat", response_model=ChatResponse)
async def chat_with_system(request: ChatRequest):
    """
    Chat with the system about a case.
    
    Args:
        request: Chat request
        
    Returns:
        Chat response
    """
    try:
        # Get case
        case = cases_storage.get(request.case_id)
        if not case:
            raise HTTPException(status_code=404, detail="Case not found")
        
        # Generate response based on case data and RAG
        response = await generate_chat_response(request, case)
        
        return ChatResponse(
            response=response["text"],
            sources=response.get("sources", []),
            confidence=response.get("confidence", 0.0)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat failed for case {request.case_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")


@app.get("/cases", response_model=List[dict])
async def list_cases():
    """
    List all cases.
    
    Returns:
        List of cases
    """
    try:
        cases = []
        for case_id, case in cases_storage.items():
            cases.append({
                "case_id": case_id,
                "status": case.status.value,
                "created_at": case.created_at.isoformat(),
                "updated_at": case.updated_at.isoformat(),
                "document_count": len(case.documents)
            })
        
        return cases
        
    except Exception as e:
        logger.error(f"Case listing failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Case listing failed: {str(e)}")


@app.delete("/cases/{case_id}")
async def delete_case(case_id: str):
    """
    Delete a case and its associated files.
    
    Args:
        case_id: Case ID
        
    Returns:
        Success message
    """
    try:
        # Get case
        case = cases_storage.get(case_id)
        if not case:
            raise HTTPException(status_code=404, detail="Case not found")
        
        # Delete associated files
        for doc in case.documents:
            file_path = doc.metadata.get("file_path")
            if file_path and Path(file_path).exists():
                Path(file_path).unlink()
        
        # Remove case from storage
        del cases_storage[case_id]
        
        logger.info(f"Case {case_id} deleted successfully")
        
        return {"message": f"Case {case_id} deleted successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Case deletion failed for case {case_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Case deletion failed: {str(e)}")


async def save_uploaded_file(file: UploadFile, case_id: str) -> Path:
    """
    Save uploaded file to disk.
    
    Args:
        file: Uploaded file
        case_id: Case ID
        
    Returns:
        Path to saved file
    """
    try:
        # Create case directory
        case_dir = settings.data_dir / "cases" / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate file path
        file_path = case_dir / file.filename
        
        # Save file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        return file_path
        
    except Exception as e:
        logger.error(f"File save failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"File save failed: {str(e)}")


async def generate_chat_response(request: ChatRequest, case: Case) -> dict:
    """
    Generate chat response using RAG and case data.
    
    Args:
        request: Chat request
        case: Case data
        
    Returns:
        Chat response
    """
    try:
        # Simple response generation (in production, use LLM)
        message_lower = request.message.lower()
        
        if "why" in message_lower and "approved" in message_lower:
            if case.decision_packet and case.decision_packet.decision.value == "approved":
                response_text = "Your application was approved because you met the eligibility criteria. "
                if case.decision_packet.reasons:
                    response_text += f"Key reasons: {', '.join([r.description for r in case.decision_packet.reasons[:2]])}"
            else:
                response_text = "Your application was not approved. Please check the decision details for specific reasons."
        
        elif "why" in message_lower and "declined" in message_lower:
            if case.decision_packet and case.decision_packet.decision.value == "soft_decline":
                response_text = "Your application was declined because it didn't meet the eligibility criteria. "
                if case.decision_packet.reasons:
                    response_text += f"Key reasons: {', '.join([r.description for r in case.decision_packet.reasons[:2]])}"
            else:
                response_text = "Your application was not declined. Please check the decision details for the current status."
        
        elif "recommendation" in message_lower or "suggest" in message_lower:
            if case.decision_packet and case.decision_packet.recommendations:
                response_text = "Based on your application, here are some recommendations: "
                response_text += "; ".join([r.description for r in case.decision_packet.recommendations[:3]])
            else:
                response_text = "I don't have specific recommendations for your case at this time."
        
        elif "status" in message_lower:
            response_text = f"Your application status is: {case.status.value}. "
            if case.status == CaseStatus.COMPLETED and case.decision_packet:
                response_text += f"Decision: {case.decision_packet.decision.value}"
        
        else:
            response_text = "I can help you understand your application status, decision reasons, and recommendations. What would you like to know?"
        
        return {
            "text": response_text,
            "sources": ["case_data", "decision_packet"],
            "confidence": 0.8
        }
        
    except Exception as e:
        logger.error(f"Chat response generation failed: {str(e)}")
        return {
            "text": "I'm sorry, I encountered an error while processing your question. Please try again.",
            "sources": [],
            "confidence": 0.0
        }


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            success=False,
            message=exc.detail,
            error_code=str(exc.status_code)
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            success=False,
            message="Internal server error",
            error_code="500"
        ).dict()
    )


if __name__ == "__main__":
    uvicorn.run(
        "app.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True
    )
