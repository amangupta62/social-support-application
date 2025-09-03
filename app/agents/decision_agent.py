"""
Decision agent for making final decisions based on eligibility assessment.
Implements decision rules and generates decision packets with recommendations.
"""

import logging
import time
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta

from app.config import settings, PolicyConstants
from app.api.schemas import (
    ApplicantProfile, EligibilityResult, DecisionPacket, DecisionType,
    DecisionReason, Recommendation
)
from app.services.rag_service import rag_service
from app.services.observability import observability

logger = logging.getLogger(__name__)


class DecisionAgent:
    """Agent for making final decisions based on eligibility assessment."""
    
    def __init__(self):
        """Initialize decision agent."""
        self.rag_service = rag_service
    
    def make_decision(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make final decision based on eligibility assessment.
        
        Args:
            input_data: Input data containing eligibility result and applicant profile
            
        Returns:
            Decision result
        """
        start_time = time.time()
        reasoning = []
        
        try:
            logger.info("Starting decision making process")
            reasoning.append("Starting decision making process")
            
            # Extract input data
            eligibility_result_data = input_data.get("eligibility_result", {})
            applicant_profile_data = input_data.get("applicant_profile", {})
            
            if not eligibility_result_data:
                return self._create_error_result("No eligibility result provided", reasoning, start_time)
            
            # Create eligibility result object
            eligibility_result = EligibilityResult(**eligibility_result_data)
            reasoning.append("Created eligibility result object for decision making")
            
            # Create applicant profile object if provided
            applicant_profile = None
            if applicant_profile_data:
                applicant_profile = ApplicantProfile(**applicant_profile_data)
                reasoning.append("Created applicant profile object")
            
            # Apply decision rules
            decision = self._apply_decision_rules(eligibility_result, reasoning)
            reasoning.append(f"Applied decision rules, result: {decision}")
            
            # Generate decision reasons
            reasons = self._generate_decision_reasons(eligibility_result, decision, reasoning)
            reasoning.append(f"Generated {len(reasons)} decision reasons")
            
            # Generate recommendations
            recommendations = self._generate_recommendations(eligibility_result, applicant_profile, decision, reasoning)
            reasoning.append(f"Generated {len(recommendations)} recommendations")
            
            # Get policy references
            policy_references = self._get_policy_references(eligibility_result, decision, reasoning)
            reasoning.append(f"Retrieved {len(policy_references)} policy references")
            
            # Determine next steps
            next_steps = self._determine_next_steps(decision, eligibility_result, reasoning)
            reasoning.append(f"Determined {len(next_steps)} next steps")
            
            # Determine if review is required
            review_required = self._requires_review(decision, eligibility_result)
            review_deadline = None
            if review_required:
                review_deadline = datetime.utcnow() + timedelta(days=7)
                reasoning.append("Manual review required within 7 days")
            
            # Create decision packet
            decision_packet = DecisionPacket(
                decision=decision,
                probability=eligibility_result.probability,
                confidence=eligibility_result.confidence,
                reasons=reasons,
                recommendations=recommendations,
                policy_references=policy_references,
                next_steps=next_steps,
                review_required=review_required,
                review_deadline=review_deadline
            )
            
            reasoning.append(f"Decision packet created successfully")
            
            execution_time = time.time() - start_time
            
            return {
                "success": True,
                "decision_packet": decision_packet,
                "confidence": eligibility_result.confidence,
                "reasoning": reasoning,
                "execution_time": execution_time
            }
            
        except Exception as e:
            logger.error(f"Decision making failed: {str(e)}")
            reasoning.append(f"Decision making failed with error: {str(e)}")
            
            return self._create_error_result(str(e), reasoning, start_time)
    
    def _apply_decision_rules(self, eligibility_result: EligibilityResult, reasoning: List[str]) -> DecisionType:
        """
        Apply decision rules based on eligibility assessment.
        
        Args:
            eligibility_result: Eligibility assessment result
            reasoning: Reasoning log
            
        Returns:
            Decision type
        """
        try:
            probability = eligibility_result.probability
            confidence = eligibility_result.confidence
            
            reasoning.append(f"Applying decision rules with probability: {probability:.3f}, confidence: {confidence:.3f}")
            
            # Rule 1: Approve if high probability and high confidence
            if (probability >= settings.decision_probability_threshold and 
                confidence >= settings.approval_confidence_threshold):
                reasoning.append("Rule 1: High probability and confidence - APPROVED")
                return DecisionType.APPROVED
            
            # Rule 2: Soft decline if low probability
            if probability < 0.5:
                reasoning.append("Rule 2: Low probability - SOFT DECLINE")
                return DecisionType.SOFT_DECLINE
            
            # Rule 3: Manual review for moderate cases
            if (probability >= 0.5 and probability < settings.decision_probability_threshold):
                reasoning.append("Rule 3: Moderate probability - MANUAL REVIEW")
                return DecisionType.MANUAL_REVIEW
            
            # Rule 4: Manual review if confidence is low
            if confidence < settings.approval_confidence_threshold:
                reasoning.append("Rule 4: Low confidence - MANUAL REVIEW")
                return DecisionType.MANUAL_REVIEW
            
            # Rule 5: Check for policy violations
            if eligibility_result.policy_violations:
                reasoning.append("Rule 5: Policy violations detected - MANUAL REVIEW")
                return DecisionType.MANUAL_REVIEW
            
            # Default to manual review for edge cases
            reasoning.append("Default rule: Edge case - MANUAL REVIEW")
            return DecisionType.MANUAL_REVIEW
            
        except Exception as e:
            logger.error(f"Failed to apply decision rules: {str(e)}")
            reasoning.append(f"Decision rules failed: {str(e)}")
            return DecisionType.MANUAL_REVIEW
    
    def _generate_decision_reasons(self, eligibility_result: EligibilityResult, decision: DecisionType, reasoning: List[str]) -> List[DecisionReason]:
        """
        Generate decision reasons based on eligibility assessment.
        
        Args:
            eligibility_result: Eligibility assessment result
            decision: Decision made
            reasoning: Reasoning log
            
        Returns:
            List of decision reasons
        """
        try:
            reasons = []
            
            # Probability-based reasons
            if eligibility_result.probability >= 0.8:
                reasons.append(DecisionReason(
                    reason_code="HIGH_APPROVAL_PROBABILITY",
                    description=f"High approval probability ({eligibility_result.probability:.1%})",
                    impact="positive",
                    confidence=eligibility_result.confidence
                ))
            elif eligibility_result.probability < 0.3:
                reasons.append(DecisionReason(
                    reason_code="LOW_APPROVAL_PROBABILITY",
                    description=f"Low approval probability ({eligibility_result.probability:.1%})",
                    impact="negative",
                    confidence=eligibility_result.confidence
                ))
            else:
                reasons.append(DecisionReason(
                    reason_code="MODERATE_APPROVAL_PROBABILITY",
                    description=f"Moderate approval probability ({eligibility_result.probability:.1%})",
                    impact="neutral",
                    confidence=eligibility_result.confidence
                ))
            
            # Confidence-based reasons
            if eligibility_result.confidence >= 0.8:
                reasons.append(DecisionReason(
                    reason_code="HIGH_CONFIDENCE",
                    description=f"High assessment confidence ({eligibility_result.confidence:.1%})",
                    impact="positive",
                    confidence=eligibility_result.confidence
                ))
            elif eligibility_result.confidence < 0.6:
                reasons.append(DecisionReason(
                    reason_code="LOW_CONFIDENCE",
                    description=f"Low assessment confidence ({eligibility_result.confidence:.1%})",
                    impact="negative",
                    confidence=eligibility_result.confidence
                ))
            
            # Reason code-based reasons
            for reason_code in eligibility_result.reason_codes:
                if reason_code == "LOW_INCOME":
                    reasons.append(DecisionReason(
                        reason_code="LOW_INCOME",
                        description="Income below threshold qualifies for support",
                        impact="positive",
                        confidence=0.9
                    ))
                elif reason_code == "HIGH_INCOME":
                    reasons.append(DecisionReason(
                        reason_code="HIGH_INCOME",
                        description="Income above threshold may not qualify for support",
                        impact="negative",
                        confidence=0.9
                    ))
                elif reason_code == "HIGH_DTI":
                    reasons.append(DecisionReason(
                        reason_code="HIGH_DTI",
                        description="High debt-to-income ratio indicates financial stress",
                        impact="positive",
                        confidence=0.8
                    ))
                elif reason_code == "STABLE_EMPLOYMENT":
                    reasons.append(DecisionReason(
                        reason_code="STABLE_EMPLOYMENT",
                        description="Stable employment reduces need for support",
                        impact="negative",
                        confidence=0.8
                    ))
                elif reason_code == "UNSTABLE_EMPLOYMENT":
                    reasons.append(DecisionReason(
                        reason_code="UNSTABLE_EMPLOYMENT",
                        description="Unstable employment indicates need for support",
                        impact="positive",
                        confidence=0.8
                    ))
            
            # Policy violation reasons
            for violation in eligibility_result.policy_violations:
                reasons.append(DecisionReason(
                    reason_code="POLICY_VIOLATION",
                    description=violation,
                    impact="negative",
                    confidence=0.9
                ))
            
            reasoning.append(f"Generated {len(reasons)} decision reasons")
            return reasons
            
        except Exception as e:
            logger.error(f"Failed to generate decision reasons: {str(e)}")
            reasoning.append(f"Decision reasons generation failed: {str(e)}")
            return []
    
    def _generate_recommendations(self, eligibility_result: EligibilityResult, applicant_profile: Optional[ApplicantProfile], decision: DecisionType, reasoning: List[str]) -> List[Recommendation]:
        """
        Generate recommendations based on decision and eligibility assessment.
        
        Args:
            eligibility_result: Eligibility assessment result
            applicant_profile: Applicant profile (optional)
            decision: Decision made
            reasoning: Reasoning log
            
        Returns:
            List of recommendations
        """
        try:
            recommendations = []
            
            # Get RAG-based recommendations
            if applicant_profile:
                rag_recommendations = self.rag_service.get_recommendations(
                    applicant_profile.dict(),
                    recommendation_type="all"
                )
                
                # Add course recommendations
                for course in rag_recommendations.get("courses", [])[:3]:
                    recommendations.append(Recommendation(
                        type="upskilling",
                        title=course.get("metadata", {}).get("title", "Course Recommendation"),
                        description=course.get("content", "")[:200] + "...",
                        priority="high" if decision == DecisionType.SOFT_DECLINE else "medium",
                        url=None,
                        eligibility_criteria=[]
                    ))
                
                # Add job recommendations
                for job in rag_recommendations.get("jobs", [])[:3]:
                    recommendations.append(Recommendation(
                        type="job_match",
                        title=job.get("metadata", {}).get("title", "Job Opportunity"),
                        description=job.get("content", "")[:200] + "...",
                        priority="high" if decision == DecisionType.SOFT_DECLINE else "medium",
                        url=None,
                        eligibility_criteria=[]
                    ))
            
            # Add decision-specific recommendations
            if decision == DecisionType.APPROVED:
                recommendations.append(Recommendation(
                    type="approval",
                    title="Application Approved",
                    description="Your application has been approved. You will receive support benefits within 5-7 business days.",
                    priority="high",
                    url=None,
                    eligibility_criteria=[]
                ))
            elif decision == DecisionType.SOFT_DECLINE:
                recommendations.append(Recommendation(
                    type="improvement",
                    title="Improve Application",
                    description="Consider improving your financial situation or providing additional documentation to strengthen your application.",
                    priority="high",
                    url=None,
                    eligibility_criteria=[]
                ))
            elif decision == DecisionType.MANUAL_REVIEW:
                recommendations.append(Recommendation(
                    type="review",
                    title="Manual Review Required",
                    description="Your application requires manual review. A case worker will contact you within 3-5 business days.",
                    priority="medium",
                    url=None,
                    eligibility_criteria=[]
                ))
            
            # Add eligibility-based recommendations
            for rec in eligibility_result.recommendations:
                recommendations.append(Recommendation(
                    type="general",
                    title="General Recommendation",
                    description=rec,
                    priority="medium",
                    url=None,
                    eligibility_criteria=[]
                ))
            
            reasoning.append(f"Generated {len(recommendations)} recommendations")
            return recommendations
            
        except Exception as e:
            logger.error(f"Failed to generate recommendations: {str(e)}")
            reasoning.append(f"Recommendations generation failed: {str(e)}")
            return []
    
    def _get_policy_references(self, eligibility_result: EligibilityResult, decision: DecisionType, reasoning: List[str]) -> List[str]:
        """
        Get relevant policy references.
        
        Args:
            eligibility_result: Eligibility assessment result
            decision: Decision made
            reasoning: Reasoning log
            
        Returns:
            List of policy references
        """
        try:
            policy_references = []
            
            # Add general policy references
            policy_references.append("Social Support Program Policy 2024.1")
            policy_references.append("Eligibility Criteria Guidelines")
            
            # Add decision-specific policy references
            if decision == DecisionType.APPROVED:
                policy_references.append("Approval Process Guidelines")
                policy_references.append("Benefit Distribution Policy")
            elif decision == DecisionType.SOFT_DECLINE:
                policy_references.append("Appeal Process Guidelines")
                policy_references.append("Reapplication Requirements")
            elif decision == DecisionType.MANUAL_REVIEW:
                policy_references.append("Manual Review Procedures")
                policy_references.append("Case Worker Guidelines")
            
            # Add reason-specific policy references
            for reason_code in eligibility_result.reason_codes:
                if reason_code in ["LOW_INCOME", "HIGH_INCOME"]:
                    policy_references.append("Income Threshold Policy")
                elif reason_code in ["HIGH_DTI", "LOW_DTI"]:
                    policy_references.append("Debt-to-Income Ratio Guidelines")
                elif reason_code in ["STABLE_EMPLOYMENT", "UNSTABLE_EMPLOYMENT"]:
                    policy_references.append("Employment Status Assessment Policy")
            
            reasoning.append(f"Retrieved {len(policy_references)} policy references")
            return policy_references
            
        except Exception as e:
            logger.error(f"Failed to get policy references: {str(e)}")
            reasoning.append(f"Policy references retrieval failed: {str(e)}")
            return ["Social Support Program Policy 2024.1"]
    
    def _determine_next_steps(self, decision: DecisionType, eligibility_result: EligibilityResult, reasoning: List[str]) -> List[str]:
        """
        Determine next steps based on decision.
        
        Args:
            decision: Decision made
            eligibility_result: Eligibility assessment result
            reasoning: Reasoning log
            
        Returns:
            List of next steps
        """
        try:
            next_steps = []
            
            if decision == DecisionType.APPROVED:
                next_steps.extend([
                    "Receive approval notification via SMS and email",
                    "Complete beneficiary registration process",
                    "Set up direct deposit for benefit payments",
                    "Schedule orientation session",
                    "Receive first benefit payment within 5-7 business days"
                ])
            elif decision == DecisionType.SOFT_DECLINE:
                next_steps.extend([
                    "Receive decline notification with detailed reasons",
                    "Review improvement recommendations",
                    "Consider reapplying after addressing issues",
                    "Contact support team for guidance",
                    "Explore alternative support programs"
                ])
            elif decision == DecisionType.MANUAL_REVIEW:
                next_steps.extend([
                    "Application assigned to case worker",
                    "Case worker will review within 3-5 business days",
                    "Additional documentation may be requested",
                    "Case worker will contact you directly",
                    "Final decision will be communicated within 10 business days"
                ])
            
            reasoning.append(f"Determined {len(next_steps)} next steps")
            return next_steps
            
        except Exception as e:
            logger.error(f"Failed to determine next steps: {str(e)}")
            reasoning.append(f"Next steps determination failed: {str(e)}")
            return ["Contact support team for assistance"]
    
    def _requires_review(self, decision: DecisionType, eligibility_result: EligibilityResult) -> bool:
        """
        Determine if manual review is required.
        
        Args:
            decision: Decision made
            eligibility_result: Eligibility assessment result
            
        Returns:
            True if manual review is required
        """
        try:
            # Always require review for manual review decisions
            if decision == DecisionType.MANUAL_REVIEW:
                return True
            
            # Require review if confidence is low
            if eligibility_result.confidence < 0.7:
                return True
            
            # Require review if there are policy violations
            if eligibility_result.policy_violations:
                return True
            
            # Require review for edge cases
            if 0.4 <= eligibility_result.probability <= 0.6:
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to determine review requirement: {str(e)}")
            return True  # Default to requiring review on error
    
    def _create_error_result(self, error_message: str, reasoning: List[str], start_time: float) -> Dict[str, Any]:
        """
        Create error result for failed decision making.
        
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
            "decision_packet": None,
            "confidence": 0.0,
            "reasoning": reasoning,
            "execution_time": execution_time
        }


# Global decision agent instance
decision_agent = DecisionAgent()
