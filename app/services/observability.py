"""
Observability service for tracing and monitoring.
Integrates with Langfuse for distributed tracing and PII redaction.
"""

import logging
import re
from typing import Dict, Any, Optional, List
from datetime import datetime
from contextlib import contextmanager
import json

from app.config import settings, PII_PATTERNS

logger = logging.getLogger(__name__)


class ObservabilityService:
    """Observability service for tracing and monitoring."""
    
    def __init__(self):
        """Initialize observability service."""
        self.enabled = settings.has_langfuse
        self.langfuse_client = None
        
        if self.enabled:
            try:
                from langfuse import Langfuse
                self.langfuse_client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host
                )
                logger.info("Langfuse observability enabled")
            except ImportError:
                logger.warning("Langfuse not available, observability disabled")
                self.enabled = False
            except Exception as e:
                logger.error(f"Failed to initialize Langfuse: {str(e)}")
                self.enabled = False
        else:
            logger.info("Observability disabled")
    
    def redact_pii(self, text: str) -> str:
        """
        Redact PII from text.
        
        Args:
            text: Input text
            
        Returns:
            Text with PII redacted
        """
        if not settings.redact_pii:
            return text
        
        redacted_text = text
        
        for pattern in PII_PATTERNS:
            redacted_text = re.sub(pattern, '[REDACTED]', redacted_text, flags=re.IGNORECASE)
        
        return redacted_text
    
    def create_trace(self, 
                    name: str, 
                    input_data: Dict[str, Any], 
                    metadata: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """
        Create a new trace.
        
        Args:
            name: Trace name
            input_data: Input data (will be redacted)
            metadata: Optional metadata
            
        Returns:
            Trace ID or None if disabled
        """
        if not self.enabled or not self.langfuse_client:
            return None
        
        try:
            # Redact PII from input data
            redacted_input = self._redact_dict(input_data)
            
            trace = self.langfuse_client.trace(
                name=name,
                input=redacted_input,
                metadata=metadata or {}
            )
            
            return trace.id
            
        except Exception as e:
            logger.error(f"Failed to create trace: {str(e)}")
            return None
    
    def create_span(self, 
                   trace_id: str, 
                   name: str, 
                   input_data: Dict[str, Any], 
                   output_data: Optional[Dict[str, Any]] = None,
                   metadata: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """
        Create a span within a trace.
        
        Args:
            trace_id: Parent trace ID
            name: Span name
            input_data: Input data (will be redacted)
            output_data: Output data (will be redacted)
            metadata: Optional metadata
            
        Returns:
            Span ID or None if disabled
        """
        if not self.enabled or not self.langfuse_client:
            return None
        
        try:
            # Redact PII from data
            redacted_input = self._redact_dict(input_data)
            redacted_output = self._redact_dict(output_data) if output_data else None
            
            span = self.langfuse_client.span(
                trace_id=trace_id,
                name=name,
                input=redacted_input,
                output=redacted_output,
                metadata=metadata or {}
            )
            
            return span.id
            
        except Exception as e:
            logger.error(f"Failed to create span: {str(e)}")
            return None
    
    def update_span(self, 
                   span_id: str, 
                   output_data: Optional[Dict[str, Any]] = None,
                   metadata: Optional[Dict[str, Any]] = None,
                   status: str = "completed") -> bool:
        """
        Update a span with output data.
        
        Args:
            span_id: Span ID
            output_data: Output data (will be redacted)
            metadata: Optional metadata
            status: Span status
            
        Returns:
            Success status
        """
        if not self.enabled or not self.langfuse_client:
            return False
        
        try:
            # Redact PII from output data
            redacted_output = self._redact_dict(output_data) if output_data else None
            
            self.langfuse_client.span(
                id=span_id,
                output=redacted_output,
                metadata=metadata or {},
                status=status
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to update span: {str(e)}")
            return False
    
    def log_agent_execution(self, 
                           trace_id: str, 
                           agent_name: str, 
                           step: str, 
                           input_data: Dict[str, Any],
                           output_data: Dict[str, Any],
                           reasoning: List[str],
                           confidence: float,
                           execution_time: float,
                           errors: Optional[List[str]] = None) -> Optional[str]:
        """
        Log agent execution as a span.
        
        Args:
            trace_id: Parent trace ID
            agent_name: Name of the agent
            step: Execution step
            input_data: Input data
            output_data: Output data
            reasoning: Reasoning steps
            confidence: Confidence score
            execution_time: Execution time in seconds
            errors: Optional error messages
            
        Returns:
            Span ID or None if disabled
        """
        if not self.enabled or not self.langfuse_client:
            return None
        
        try:
            metadata = {
                'agent_name': agent_name,
                'step': step,
                'reasoning': reasoning,
                'confidence': confidence,
                'execution_time': execution_time,
                'timestamp': datetime.utcnow().isoformat()
            }
            
            if errors:
                metadata['errors'] = errors
            
            span_id = self.create_span(
                trace_id=trace_id,
                name=f"{agent_name}_{step}",
                input_data=input_data,
                output_data=output_data,
                metadata=metadata
            )
            
            return span_id
            
        except Exception as e:
            logger.error(f"Failed to log agent execution: {str(e)}")
            return None
    
    def log_decision(self, 
                    trace_id: str, 
                    decision: str, 
                    probability: float, 
                    confidence: float,
                    reasons: List[str],
                    recommendations: List[str]) -> Optional[str]:
        """
        Log decision as a span.
        
        Args:
            trace_id: Parent trace ID
            decision: Decision made
            probability: Decision probability
            confidence: Confidence score
            reasons: Decision reasons
            recommendations: Recommendations
            
        Returns:
            Span ID or None if disabled
        """
        if not self.enabled or not self.langfuse_client:
            return None
        
        try:
            metadata = {
                'decision': decision,
                'probability': probability,
                'confidence': confidence,
                'reasons': reasons,
                'recommendations': recommendations,
                'timestamp': datetime.utcnow().isoformat()
            }
            
            span_id = self.create_span(
                trace_id=trace_id,
                name="decision_making",
                input_data={'decision_type': decision},
                output_data={
                    'decision': decision,
                    'probability': probability,
                    'confidence': confidence
                },
                metadata=metadata
            )
            
            return span_id
            
        except Exception as e:
            logger.error(f"Failed to log decision: {str(e)}")
            return None
    
    def log_error(self, 
                 trace_id: str, 
                 error_type: str, 
                 error_message: str, 
                 context: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """
        Log error as a span.
        
        Args:
            trace_id: Parent trace ID
            error_type: Type of error
            error_message: Error message
            context: Optional context
            
        Returns:
            Span ID or None if disabled
        """
        if not self.enabled or not self.langfuse_client:
            return None
        
        try:
            metadata = {
                'error_type': error_type,
                'error_message': error_message,
                'context': context or {},
                'timestamp': datetime.utcnow().isoformat()
            }
            
            span_id = self.create_span(
                trace_id=trace_id,
                name="error",
                input_data={'error_type': error_type},
                output_data={'error': error_message},
                metadata=metadata
            )
            
            # Mark as failed
            self.update_span(span_id, status="failed")
            
            return span_id
            
        except Exception as e:
            logger.error(f"Failed to log error: {str(e)}")
            return None
    
    def _redact_dict(self, data: Any) -> Any:
        """
        Recursively redact PII from dictionary or other data structures.
        
        Args:
            data: Data to redact
            
        Returns:
            Redacted data
        """
        if isinstance(data, dict):
            return {key: self._redact_dict(value) for key, value in data.items()}
        elif isinstance(data, list):
            return [self._redact_dict(item) for item in data]
        elif isinstance(data, str):
            return self.redact_pii(data)
        else:
            return data
    
    @contextmanager
    def trace_context(self, name: str, input_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None):
        """
        Context manager for tracing.
        
        Args:
            name: Trace name
            input_data: Input data
            metadata: Optional metadata
            
        Yields:
            Trace ID
        """
        trace_id = self.create_trace(name, input_data, metadata)
        try:
            yield trace_id
        except Exception as e:
            if trace_id:
                self.log_error(trace_id, "execution_error", str(e))
            raise
    
    @contextmanager
    def span_context(self, trace_id: str, name: str, input_data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None):
        """
        Context manager for spans.
        
        Args:
            trace_id: Parent trace ID
            name: Span name
            input_data: Input data
            metadata: Optional metadata
            
        Yields:
            Span ID
        """
        span_id = self.create_span(trace_id, name, input_data, metadata)
        try:
            yield span_id
        except Exception as e:
            if span_id:
                self.update_span(span_id, status="failed", metadata={'error': str(e)})
            raise
        finally:
            if span_id:
                self.update_span(span_id, status="completed")
    
    def get_trace_url(self, trace_id: str) -> Optional[str]:
        """
        Get URL for trace in Langfuse UI.
        
        Args:
            trace_id: Trace ID
            
        Returns:
            URL or None if disabled
        """
        if not self.enabled or not self.langfuse_client:
            return None
        
        try:
            return f"{settings.langfuse_host}/trace/{trace_id}"
        except Exception:
            return None
    
    def flush(self):
        """Flush pending traces to Langfuse."""
        if self.enabled and self.langfuse_client:
            try:
                self.langfuse_client.flush()
            except Exception as e:
                logger.error(f"Failed to flush traces: {str(e)}")


# Global observability service instance
observability = ObservabilityService()
