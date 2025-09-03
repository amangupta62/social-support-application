"""
Vector store service using ChromaDB for document embeddings and retrieval.
Handles policy documents, courses, and job recommendations.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json
import chromadb
from chromadb.config import Settings
import uuid

from app.config import settings

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Vector store service using ChromaDB."""
    
    def __init__(self):
        """Initialize vector store service."""
        self.chroma_dir = settings.chroma_dir
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(self.chroma_dir),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Collection names
        self.collections = {
            'policies': 'social_support_policies',
            'courses': 'upskilling_courses',
            'jobs': 'job_recommendations',
            'general': 'general_knowledge'
        }
        
        # Initialize collections
        self._initialize_collections()
    
    def _initialize_collections(self):
        """Initialize ChromaDB collections."""
        for collection_name in self.collections.values():
            try:
                self.client.get_collection(collection_name)
                logger.info(f"Collection {collection_name} already exists")
            except Exception:
                self.client.create_collection(
                    name=collection_name,
                    metadata={"description": f"Collection for {collection_name}"}
                )
                logger.info(f"Created collection {collection_name}")
    
    def get_collection(self, collection_type: str):
        """Get ChromaDB collection by type."""
        collection_name = self.collections.get(collection_type, self.collections['general'])
        return self.client.get_collection(collection_name)
    
    def add_documents(self, collection_type: str, documents: List[Dict[str, Any]]) -> bool:
        """
        Add documents to collection.
        
        Args:
            collection_type: Type of collection (policies, courses, jobs, general)
            documents: List of documents with 'content', 'metadata', and optional 'id'
            
        Returns:
            Success status
        """
        try:
            collection = self.get_collection(collection_type)
            
            # Prepare data for ChromaDB
            ids = []
            contents = []
            metadatas = []
            
            for doc in documents:
                doc_id = doc.get('id', str(uuid.uuid4()))
                content = doc.get('content', '')
                metadata = doc.get('metadata', {})
                
                if not content:
                    logger.warning(f"Skipping document with empty content: {doc_id}")
                    continue
                
                ids.append(doc_id)
                contents.append(content)
                metadatas.append(metadata)
            
            if not ids:
                logger.warning("No valid documents to add")
                return False
            
            # Add to collection
            collection.add(
                ids=ids,
                documents=contents,
                metadatas=metadatas
            )
            
            logger.info(f"Added {len(ids)} documents to {collection_type} collection")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add documents to {collection_type}: {str(e)}")
            return False
    
    def search_documents(self, 
                        collection_type: str, 
                        query: str, 
                        filters: Optional[Dict[str, Any]] = None,
                        top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search documents in collection.
        
        Args:
            collection_type: Type of collection
            query: Search query
            filters: Optional metadata filters
            top_k: Number of results to return
            
        Returns:
            List of search results
        """
        try:
            collection = self.get_collection(collection_type)
            
            # Build where clause for filters
            where_clause = None
            if filters:
                where_clause = {}
                for key, value in filters.items():
                    if isinstance(value, list):
                        where_clause[key] = {"$in": value}
                    else:
                        where_clause[key] = value
            
            # Search
            results = collection.query(
                query_texts=[query],
                n_results=top_k,
                where=where_clause,
                include=['documents', 'metadatas', 'distances']
            )
            
            # Format results
            formatted_results = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    result = {
                        'content': doc,
                        'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                        'score': 1 - results['distances'][0][i] if results['distances'] else 0.0,
                        'id': results['ids'][0][i] if results['ids'] else None
                    }
                    formatted_results.append(result)
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Failed to search {collection_type} collection: {str(e)}")
            return []
    
    def get_document_by_id(self, collection_type: str, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Get document by ID.
        
        Args:
            collection_type: Type of collection
            doc_id: Document ID
            
        Returns:
            Document or None
        """
        try:
            collection = self.get_collection(collection_type)
            
            results = collection.get(
                ids=[doc_id],
                include=['documents', 'metadatas']
            )
            
            if results['documents'] and results['documents'][0]:
                return {
                    'content': results['documents'][0],
                    'metadata': results['metadatas'][0] if results['metadatas'] else {},
                    'id': doc_id
                }
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to get document {doc_id} from {collection_type}: {str(e)}")
            return None
    
    def update_document(self, collection_type: str, doc_id: str, content: str, metadata: Dict[str, Any]) -> bool:
        """
        Update document in collection.
        
        Args:
            collection_type: Type of collection
            doc_id: Document ID
            content: New content
            metadata: New metadata
            
        Returns:
            Success status
        """
        try:
            collection = self.get_collection(collection_type)
            
            collection.update(
                ids=[doc_id],
                documents=[content],
                metadatas=[metadata]
            )
            
            logger.info(f"Updated document {doc_id} in {collection_type}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to update document {doc_id} in {collection_type}: {str(e)}")
            return False
    
    def delete_document(self, collection_type: str, doc_id: str) -> bool:
        """
        Delete document from collection.
        
        Args:
            collection_type: Type of collection
            doc_id: Document ID
            
        Returns:
            Success status
        """
        try:
            collection = self.get_collection(collection_type)
            
            collection.delete(ids=[doc_id])
            
            logger.info(f"Deleted document {doc_id} from {collection_type}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete document {doc_id} from {collection_type}: {str(e)}")
            return False
    
    def get_collection_stats(self, collection_type: str) -> Dict[str, Any]:
        """
        Get collection statistics.
        
        Args:
            collection_type: Type of collection
            
        Returns:
            Collection statistics
        """
        try:
            collection = self.get_collection(collection_type)
            
            count = collection.count()
            
            return {
                'collection_type': collection_type,
                'document_count': count,
                'collection_name': self.collections[collection_type]
            }
            
        except Exception as e:
            logger.error(f"Failed to get stats for {collection_type}: {str(e)}")
            return {
                'collection_type': collection_type,
                'document_count': 0,
                'error': str(e)
            }
    
    def reset_collection(self, collection_type: str) -> bool:
        """
        Reset collection (delete all documents).
        
        Args:
            collection_type: Type of collection
            
        Returns:
            Success status
        """
        try:
            collection = self.get_collection(collection_type)
            
            # Get all document IDs
            all_docs = collection.get(include=['documents'])
            if all_docs['ids']:
                collection.delete(ids=all_docs['ids'])
            
            logger.info(f"Reset collection {collection_type}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to reset collection {collection_type}: {str(e)}")
            return False
    
    def seed_sample_data(self) -> bool:
        """
        Seed collections with sample data.
        
        Returns:
            Success status
        """
        try:
            # Sample policy documents
            policy_docs = [
                {
                    'id': 'policy_001',
                    'content': """
                    Social Support Program Eligibility Criteria
                    
                    To be eligible for social support, applicants must meet the following criteria:
                    
                    1. Income Requirements:
                       - Monthly household income must be below 5,000 AED
                       - For families with 3+ members, income threshold is 7,000 AED
                       - For families with 5+ members, income threshold is 10,000 AED
                    
                    2. Household Requirements:
                       - Must be UAE national or legal resident
                       - Household size must be at least 2 members
                       - At least one dependent (child under 18 or elderly parent)
                    
                    3. Financial Requirements:
                       - Debt-to-income ratio must not exceed 40%
                       - Must demonstrate financial hardship
                       - No outstanding government debts
                    
                    4. Employment Requirements:
                       - Must be actively seeking employment or underemployed
                       - Employment duration less than 24 months (if employed)
                       - No voluntary unemployment
                    """,
                    'metadata': {
                        'type': 'eligibility_criteria',
                        'category': 'income_support',
                        'version': '2024.1',
                        'effective_date': '2024-01-01'
                    }
                },
                {
                    'id': 'policy_002',
                    'content': """
                    Debt Management and Financial Counseling
                    
                    The social support program includes comprehensive debt management services:
                    
                    1. Debt Consolidation:
                       - Consolidate multiple debts into single payment
                       - Negotiate lower interest rates with creditors
                       - Extend payment terms to reduce monthly burden
                    
                    2. Financial Counseling:
                       - Personal budget planning and management
                       - Credit score improvement strategies
                       - Savings and investment guidance
                    
                    3. Emergency Financial Assistance:
                       - One-time emergency grants up to 5,000 AED
                       - Utility bill assistance
                       - Medical expense support
                    
                    4. Long-term Financial Planning:
                       - Goal setting and achievement planning
                       - Investment education and guidance
                       - Retirement planning assistance
                    """,
                    'metadata': {
                        'type': 'services',
                        'category': 'debt_management',
                        'version': '2024.1',
                        'effective_date': '2024-01-01'
                    }
                }
            ]
            
            # Sample course documents
            course_docs = [
                {
                    'id': 'course_001',
                    'content': """
                    Digital Marketing Fundamentals
                    
                    Course Overview:
                    Learn essential digital marketing skills including social media marketing, 
                    content creation, SEO, and analytics. Perfect for career changers and 
                    those looking to enhance their digital skills.
                    
                    Duration: 8 weeks
                    Format: Online with live sessions
                    Prerequisites: Basic computer skills
                    Cost: Free for eligible participants
                    
                    Skills Covered:
                    - Social media marketing (Facebook, Instagram, LinkedIn)
                    - Content creation and copywriting
                    - Search engine optimization (SEO)
                    - Google Analytics and reporting
                    - Email marketing campaigns
                    - Paid advertising basics
                    
                    Career Opportunities:
                    - Digital Marketing Specialist
                    - Social Media Manager
                    - Content Creator
                    - SEO Specialist
                    - Marketing Coordinator
                    
                    Average Salary: 8,000 - 15,000 AED/month
                    """,
                    'metadata': {
                        'type': 'course',
                        'category': 'digital_marketing',
                        'duration_weeks': 8,
                        'format': 'online',
                        'cost': 'free',
                        'skill_level': 'beginner',
                        'avg_salary_min': 8000,
                        'avg_salary_max': 15000
                    }
                },
                {
                    'id': 'course_002',
                    'content': """
                    Data Analysis with Python
                    
                    Course Overview:
                    Master data analysis using Python, pandas, and visualization tools. 
                    Learn to extract insights from data and create compelling reports.
                    
                    Duration: 12 weeks
                    Format: Hybrid (online + in-person labs)
                    Prerequisites: Basic programming knowledge helpful but not required
                    Cost: Free for eligible participants
                    
                    Skills Covered:
                    - Python programming fundamentals
                    - Data manipulation with pandas
                    - Data visualization with matplotlib and seaborn
                    - Statistical analysis
                    - Database querying (SQL)
                    - Jupyter notebooks and data storytelling
                    
                    Career Opportunities:
                    - Data Analyst
                    - Business Intelligence Analyst
                    - Research Analyst
                    - Data Visualization Specialist
                    - Reporting Analyst
                    
                    Average Salary: 10,000 - 18,000 AED/month
                    """,
                    'metadata': {
                        'type': 'course',
                        'category': 'data_analysis',
                        'duration_weeks': 12,
                        'format': 'hybrid',
                        'cost': 'free',
                        'skill_level': 'intermediate',
                        'avg_salary_min': 10000,
                        'avg_salary_max': 18000
                    }
                }
            ]
            
            # Sample job documents
            job_docs = [
                {
                    'id': 'job_001',
                    'content': """
                    Customer Service Representative - Dubai Mall
                    
                    Job Description:
                    We are seeking a friendly and professional Customer Service Representative 
                    to join our team at Dubai Mall. This role involves assisting customers, 
                    handling inquiries, and providing excellent service.
                    
                    Requirements:
                    - High school diploma or equivalent
                    - Excellent communication skills in English and Arabic
                    - Customer service experience preferred
                    - Computer literacy
                    - Ability to work in a fast-paced environment
                    
                    Responsibilities:
                    - Greet and assist customers
                    - Handle customer inquiries and complaints
                    - Process transactions and returns
                    - Maintain store appearance
                    - Collaborate with team members
                    
                    Benefits:
                    - Competitive salary: 4,000 - 6,000 AED/month
                    - Health insurance
                    - Annual leave
                    - Training opportunities
                    - Career advancement potential
                    
                    Location: Dubai Mall, Dubai
                    Employment Type: Full-time
                    """,
                    'metadata': {
                        'type': 'job',
                        'category': 'customer_service',
                        'location': 'dubai',
                        'employment_type': 'full_time',
                        'salary_min': 4000,
                        'salary_max': 6000,
                        'experience_level': 'entry',
                        'education_level': 'high_school'
                    }
                },
                {
                    'id': 'job_002',
                    'content': """
                    Administrative Assistant - Government Office
                    
                    Job Description:
                    Join our government office as an Administrative Assistant. This role 
                    involves providing administrative support, managing documents, and 
                    coordinating office activities.
                    
                    Requirements:
                    - Bachelor's degree in Business Administration or related field
                    - 2+ years of administrative experience
                    - Proficiency in Microsoft Office
                    - Strong organizational skills
                    - UAE national preferred
                    
                    Responsibilities:
                    - Manage office correspondence
                    - Schedule meetings and appointments
                    - Maintain filing systems
                    - Prepare reports and presentations
                    - Coordinate with other departments
                    
                    Benefits:
                    - Government benefits package
                    - Salary: 6,000 - 8,000 AED/month
                    - Health insurance
                    - Annual leave and sick leave
                    - Professional development opportunities
                    
                    Location: Abu Dhabi
                    Employment Type: Full-time
                    """,
                    'metadata': {
                        'type': 'job',
                        'category': 'administration',
                        'location': 'abu_dhabi',
                        'employment_type': 'full_time',
                        'salary_min': 6000,
                        'salary_max': 8000,
                        'experience_level': 'mid',
                        'education_level': 'bachelor',
                        'nationality_preference': 'uae_national'
                    }
                }
            ]
            
            # Add documents to collections
            self.add_documents('policies', policy_docs)
            self.add_documents('courses', course_docs)
            self.add_documents('jobs', job_docs)
            
            logger.info("Successfully seeded sample data")
            return True
            
        except Exception as e:
            logger.error(f"Failed to seed sample data: {str(e)}")
            return False


# Global vector store service instance
vector_store = VectorStoreService()
