"""
RAG (Retrieval-Augmented Generation) service using LlamaIndex and ChromaDB.
Provides context-aware responses by combining retrieval with LLM generation.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
import json
from datetime import datetime

from app.config import settings
from app.services.vector_store import vector_store
from app.services.nlp_service import nlp_service

logger = logging.getLogger(__name__)


class RAGService:
    """RAG service for context-aware information retrieval and generation."""
    
    def __init__(self):
        """Initialize RAG service."""
        self.vector_store = vector_store
        self.nlp_service = nlp_service
        
        # Initialize with sample data if collections are empty
        self._ensure_sample_data()
    
    def _ensure_sample_data(self):
        """Ensure collections have sample data."""
        try:
            # Check if collections are empty and seed if needed
            for collection_type in ['policies', 'courses', 'jobs']:
                stats = self.vector_store.get_collection_stats(collection_type)
                if stats['document_count'] == 0:
                    logger.info(f"Seeding {collection_type} collection with sample data")
                    self.vector_store.seed_sample_data()
                    break
        except Exception as e:
            logger.error(f"Failed to ensure sample data: {str(e)}")
    
    def query_policies(self, 
                      query: str, 
                      filters: Optional[Dict[str, Any]] = None,
                      top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Query policy documents.
        
        Args:
            query: Search query
            filters: Optional filters (household_size, income_bracket, etc.)
            top_k: Number of results
            
        Returns:
            List of relevant policy documents
        """
        try:
            # Build filters based on query context
            enhanced_filters = self._build_policy_filters(query, filters)
            
            results = self.vector_store.search_documents(
                collection_type='policies',
                query=query,
                filters=enhanced_filters,
                top_k=top_k
            )
            
            # Enhance results with relevance scoring
            for result in results:
                result['relevance_score'] = self._calculate_policy_relevance(query, result)
            
            # Sort by relevance score
            results.sort(key=lambda x: x['relevance_score'], reverse=True)
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to query policies: {str(e)}")
            return []
    
    def query_courses(self, 
                     query: str, 
                     filters: Optional[Dict[str, Any]] = None,
                     top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Query upskilling courses.
        
        Args:
            query: Search query
            filters: Optional filters (skill_level, duration, format, etc.)
            top_k: Number of results
            
        Returns:
            List of relevant courses
        """
        try:
            # Build filters based on query context
            enhanced_filters = self._build_course_filters(query, filters)
            
            results = self.vector_store.search_documents(
                collection_type='courses',
                query=query,
                filters=enhanced_filters,
                top_k=top_k
            )
            
            # Enhance results with personalized recommendations
            for result in results:
                result['recommendation_score'] = self._calculate_course_recommendation_score(query, result)
            
            # Sort by recommendation score
            results.sort(key=lambda x: x['recommendation_score'], reverse=True)
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to query courses: {str(e)}")
            return []
    
    def query_jobs(self, 
                  query: str, 
                  filters: Optional[Dict[str, Any]] = None,
                  top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Query job recommendations.
        
        Args:
            query: Search query
            filters: Optional filters (location, salary_range, experience_level, etc.)
            top_k: Number of results
            
        Returns:
            List of relevant job opportunities
        """
        try:
            # Build filters based on query context
            enhanced_filters = self._build_job_filters(query, filters)
            
            results = self.vector_store.search_documents(
                collection_type='jobs',
                query=query,
                filters=enhanced_filters,
                top_k=top_k
            )
            
            # Enhance results with match scoring
            for result in results:
                result['match_score'] = self._calculate_job_match_score(query, result)
            
            # Sort by match score
            results.sort(key=lambda x: x['match_score'], reverse=True)
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to query jobs: {str(e)}")
            return []
    
    def get_recommendations(self, 
                           applicant_profile: Dict[str, Any],
                           recommendation_type: str = "all") -> Dict[str, List[Dict[str, Any]]]:
        """
        Get personalized recommendations based on applicant profile.
        
        Args:
            applicant_profile: Applicant profile data
            recommendation_type: Type of recommendations (all, courses, jobs, policies)
            
        Returns:
            Dictionary with different types of recommendations
        """
        try:
            recommendations = {}
            
            # Build query based on profile
            query = self._build_profile_query(applicant_profile)
            
            if recommendation_type in ["all", "policies"]:
                policy_filters = self._build_policy_filters_from_profile(applicant_profile)
                recommendations['policies'] = self.query_policies(query, policy_filters, top_k=3)
            
            if recommendation_type in ["all", "courses"]:
                course_filters = self._build_course_filters_from_profile(applicant_profile)
                recommendations['courses'] = self.query_courses(query, course_filters, top_k=5)
            
            if recommendation_type in ["all", "jobs"]:
                job_filters = self._build_job_filters_from_profile(applicant_profile)
                recommendations['jobs'] = self.query_jobs(query, job_filters, top_k=5)
            
            return recommendations
            
        except Exception as e:
            logger.error(f"Failed to get recommendations: {str(e)}")
            return {}
    
    def generate_contextual_response(self, 
                                   query: str, 
                                   context_documents: List[Dict[str, Any]],
                                   response_type: str = "general") -> str:
        """
        Generate contextual response using retrieved documents.
        
        Args:
            query: User query
            context_documents: Retrieved documents for context
            response_type: Type of response (general, policy, recommendation)
            
        Returns:
            Generated response
        """
        try:
            # For now, return a structured response based on context
            # In a full implementation, this would use an LLM
            
            if not context_documents:
                return "I don't have specific information about that topic. Please contact our support team for assistance."
            
            response_parts = []
            
            if response_type == "policy":
                response_parts.append("Based on the current policies, here's what I found:")
                for doc in context_documents[:2]:  # Limit to top 2
                    response_parts.append(f"\n• {doc['content'][:200]}...")
            
            elif response_type == "recommendation":
                response_parts.append("Here are some recommendations based on your profile:")
                for doc in context_documents[:3]:  # Limit to top 3
                    response_parts.append(f"\n• {doc['content'][:150]}...")
            
            else:
                response_parts.append("Here's the information I found:")
                for doc in context_documents[:2]:  # Limit to top 2
                    response_parts.append(f"\n• {doc['content'][:200]}...")
            
            return "\n".join(response_parts)
            
        except Exception as e:
            logger.error(f"Failed to generate contextual response: {str(e)}")
            return "I encountered an error while generating a response. Please try again."
    
    def _build_policy_filters(self, query: str, filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Build policy-specific filters."""
        if not filters:
            filters = {}
        
        # Extract context from query
        query_lower = query.lower()
        
        if 'income' in query_lower:
            filters['category'] = 'income_support'
        elif 'debt' in query_lower:
            filters['category'] = 'debt_management'
        elif 'employment' in query_lower:
            filters['category'] = 'employment_support'
        
        return filters if filters else None
    
    def _build_course_filters(self, query: str, filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Build course-specific filters."""
        if not filters:
            filters = {}
        
        # Extract context from query
        query_lower = query.lower()
        
        if 'beginner' in query_lower or 'basic' in query_lower:
            filters['skill_level'] = 'beginner'
        elif 'advanced' in query_lower or 'expert' in query_lower:
            filters['skill_level'] = 'advanced'
        
        if 'online' in query_lower:
            filters['format'] = 'online'
        elif 'in-person' in query_lower or 'classroom' in query_lower:
            filters['format'] = 'in_person'
        
        return filters if filters else None
    
    def _build_job_filters(self, query: str, filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Build job-specific filters."""
        if not filters:
            filters = {}
        
        # Extract context from query
        query_lower = query.lower()
        
        if 'dubai' in query_lower:
            filters['location'] = 'dubai'
        elif 'abu dhabi' in query_lower:
            filters['location'] = 'abu_dhabi'
        elif 'sharjah' in query_lower:
            filters['location'] = 'sharjah'
        
        if 'entry' in query_lower or 'junior' in query_lower:
            filters['experience_level'] = 'entry'
        elif 'senior' in query_lower or 'manager' in query_lower:
            filters['experience_level'] = 'senior'
        
        return filters if filters else None
    
    def _build_profile_query(self, applicant_profile: Dict[str, Any]) -> str:
        """Build search query from applicant profile."""
        query_parts = []
        
        # Add financial context
        financial_info = applicant_profile.get('financial_info', {})
        if financial_info.get('monthly_income'):
            income = financial_info['monthly_income']
            if income < 5000:
                query_parts.append("low income support")
            elif income < 10000:
                query_parts.append("moderate income assistance")
        
        # Add household context
        household_info = applicant_profile.get('household_info', {})
        if household_info.get('household_size', 0) > 3:
            query_parts.append("large family support")
        
        # Add employment context
        if financial_info.get('employment_status') == 'unemployed':
            query_parts.append("employment assistance job training")
        
        return " ".join(query_parts) if query_parts else "social support assistance"
    
    def _build_policy_filters_from_profile(self, applicant_profile: Dict[str, Any]) -> Dict[str, Any]:
        """Build policy filters from applicant profile."""
        filters = {}
        
        household_info = applicant_profile.get('household_info', {})
        household_size = household_info.get('household_size', 1)
        
        if household_size >= 5:
            filters['category'] = 'large_family_support'
        elif household_size >= 3:
            filters['category'] = 'family_support'
        
        return filters
    
    def _build_course_filters_from_profile(self, applicant_profile: Dict[str, Any]) -> Dict[str, Any]:
        """Build course filters from applicant profile."""
        filters = {}
        
        # Default to beginner level for most applicants
        filters['skill_level'] = 'beginner'
        filters['cost'] = 'free'  # Focus on free courses for support recipients
        
        return filters
    
    def _build_job_filters_from_profile(self, applicant_profile: Dict[str, Any]) -> Dict[str, Any]:
        """Build job filters from applicant profile."""
        filters = {}
        
        # Focus on entry-level positions
        filters['experience_level'] = 'entry'
        
        # Set reasonable salary expectations
        financial_info = applicant_profile.get('financial_info', {})
        current_income = financial_info.get('monthly_income', 0)
        
        if current_income > 0:
            filters['salary_min'] = max(3000, current_income * 0.8)  # At least 80% of current income
            filters['salary_max'] = current_income * 1.5  # Up to 150% of current income
        
        return filters
    
    def _calculate_policy_relevance(self, query: str, document: Dict[str, Any]) -> float:
        """Calculate policy relevance score."""
        base_score = document.get('score', 0.0)
        
        # Boost score for specific policy types
        metadata = document.get('metadata', {})
        if metadata.get('type') == 'eligibility_criteria':
            base_score += 0.1
        
        return min(1.0, base_score)
    
    def _calculate_course_recommendation_score(self, query: str, document: Dict[str, Any]) -> float:
        """Calculate course recommendation score."""
        base_score = document.get('score', 0.0)
        
        # Boost score for free courses
        metadata = document.get('metadata', {})
        if metadata.get('cost') == 'free':
            base_score += 0.2
        
        # Boost score for shorter duration courses
        duration = metadata.get('duration_weeks', 12)
        if duration <= 8:
            base_score += 0.1
        
        return min(1.0, base_score)
    
    def _calculate_job_match_score(self, query: str, document: Dict[str, Any]) -> float:
        """Calculate job match score."""
        base_score = document.get('score', 0.0)
        
        # Boost score for entry-level positions
        metadata = document.get('metadata', {})
        if metadata.get('experience_level') == 'entry':
            base_score += 0.2
        
        # Boost score for reasonable salary ranges
        salary_min = metadata.get('salary_min', 0)
        if 3000 <= salary_min <= 8000:
            base_score += 0.1
        
        return min(1.0, base_score)


# Global RAG service instance
rag_service = RAGService()
