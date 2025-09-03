#!/usr/bin/env python3
"""
Simple test script to verify the social support system components work.
"""

import sys
import os
from pathlib import Path

# Add app directory to path
sys.path.insert(0, str(Path(__file__).parent / "app"))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from app.config import settings
        print("✅ Config imported successfully")
        
        from app.api.schemas import Case, CaseStatus
        print("✅ API schemas imported successfully")
        
        from app.services.ocr_service import ocr_service
        print("✅ OCR service imported successfully")
        
        from app.services.nlp_service import nlp_service
        print("✅ NLP service imported successfully")
        
        from app.services.vector_store import vector_store
        print("✅ Vector store imported successfully")
        
        from app.services.rag_service import rag_service
        print("✅ RAG service imported successfully")
        
        from app.services.observability import observability
        print("✅ Observability service imported successfully")
        
        from app.models.features import feature_engineer
        print("✅ Feature engineer imported successfully")
        
        from app.agents.orchestrator import orchestrator
        print("✅ Orchestrator imported successfully")
        
        from app.agents.extraction_agent import extraction_agent
        print("✅ Extraction agent imported successfully")
        
        from app.agents.validation_agent import validation_agent
        print("✅ Validation agent imported successfully")
        
        from app.agents.eligibility_agent import eligibility_agent
        print("✅ Eligibility agent imported successfully")
        
        from app.agents.decision_agent import decision_agent
        print("✅ Decision agent imported successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ Import failed: {str(e)}")
        return False

def test_config():
    """Test configuration loading."""
    print("\nTesting configuration...")
    
    try:
        from app.config import settings
        
        print(f"✅ Data directory: {settings.data_dir}")
        print(f"✅ Chroma directory: {settings.chroma_dir}")
        print(f"✅ LLM model: {settings.llm_model}")
        print(f"✅ Observability enabled: {settings.observability}")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {str(e)}")
        return False

def test_ocr_service():
    """Test OCR service with mock data."""
    print("\nTesting OCR service...")
    
    try:
        from app.services.ocr_service import ocr_service
        from app.api.schemas import DocumentType
        
        # Test mock extraction
        result = ocr_service.get_mock_extraction(DocumentType.APPLICATION_FORM)
        
        if result and result.get("text"):
            print("✅ OCR service mock extraction works")
            print(f"   Extracted text length: {len(result['text'])}")
            print(f"   Confidence: {result.get('confidence', 0):.2f}")
            return True
        else:
            print("❌ OCR service mock extraction failed")
            return False
            
    except Exception as e:
        print(f"❌ OCR service test failed: {str(e)}")
        return False

def test_nlp_service():
    """Test NLP service."""
    print("\nTesting NLP service...")
    
    try:
        from app.services.nlp_service import nlp_service
        from app.api.schemas import DocumentType
        
        # Test text extraction
        sample_text = """
        Name: Ahmed Al-Rashid
        Emirates ID: 784-1985-1234567-8
        Monthly Income: 12000 AED
        Household Size: 4
        """
        
        result = nlp_service.extract_structured_data(sample_text, DocumentType.APPLICATION_FORM)
        
        if result:
            print("✅ NLP service extraction works")
            print(f"   Personal info extracted: {bool(result.get('personal_info', {}).get('full_name'))}")
            print(f"   Financial info extracted: {bool(result.get('financial_info', {}).get('monthly_income'))}")
            return True
        else:
            print("❌ NLP service extraction failed")
            return False
            
    except Exception as e:
        print(f"❌ NLP service test failed: {str(e)}")
        return False

def test_vector_store():
    """Test vector store service."""
    print("\nTesting vector store...")
    
    try:
        from app.services.vector_store import vector_store
        
        # Test collection stats
        stats = vector_store.get_collection_stats('policies')
        print(f"✅ Vector store accessible")
        print(f"   Policies collection: {stats.get('document_count', 0)} documents")
        
        # Test search
        results = vector_store.search_documents('policies', 'income support', top_k=2)
        print(f"   Search results: {len(results)} documents found")
        
        return True
        
    except Exception as e:
        print(f"❌ Vector store test failed: {str(e)}")
        return False

def test_rag_service():
    """Test RAG service."""
    print("\nTesting RAG service...")
    
    try:
        from app.services.rag_service import rag_service
        
        # Test policy query
        results = rag_service.query_policies('income support eligibility', top_k=2)
        print(f"✅ RAG service policy query works")
        print(f"   Found {len(results)} policy documents")
        
        # Test course query
        results = rag_service.query_courses('digital marketing', top_k=2)
        print(f"   Found {len(results)} course recommendations")
        
        return True
        
    except Exception as e:
        print(f"❌ RAG service test failed: {str(e)}")
        return False

def test_feature_engineering():
    """Test feature engineering."""
    print("\nTesting feature engineering...")
    
    try:
        from app.models.features import feature_engineer
        from app.api.schemas import ApplicantProfile, PersonalInfo, FinancialInfo, HouseholdInfo
        
        # Create test profile
        profile = ApplicantProfile(
            personal_info=PersonalInfo(full_name="Test User"),
            financial_info=FinancialInfo(monthly_income=5000, total_debt=20000),
            household_info=HouseholdInfo(household_size=3),
            extraction_confidence=0.8
        )
        
        # Test feature extraction
        features = feature_engineer.extract_features(profile)
        print("✅ Feature engineering works")
        print(f"   Monthly income: {features.monthly_income}")
        print(f"   Household size: {features.household_size}")
        print(f"   Debt-to-income: {features.debt_to_income:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Feature engineering test failed: {str(e)}")
        return False

def test_agents():
    """Test agent system."""
    print("\nTesting agents...")
    
    try:
        from app.agents.extraction_agent import extraction_agent
        
        # Test extraction agent
        test_input = {
            "documents": [
                {
                    "document_type": "application_form",
                    "filename": "test.pdf",
                    "content": "Name: Test User\nIncome: 5000 AED"
                }
            ],
            "case_id": "test_case"
        }
        
        result = extraction_agent.extract_information(test_input)
        
        if result.get("success"):
            print("✅ Extraction agent works")
            print(f"   Confidence: {result.get('confidence', 0):.2f}")
            return True
        else:
            print("❌ Extraction agent failed")
            return False
            
    except Exception as e:
        print(f"❌ Agent test failed: {str(e)}")
        return False

def main():
    """Run all tests."""
    print("🧪 Testing Social Support Application Workflow System")
    print("=" * 60)
    
    tests = [
        test_imports,
        test_config,
        test_ocr_service,
        test_nlp_service,
        test_vector_store,
        test_rag_service,
        test_feature_engineering,
        test_agents
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test {test.__name__} crashed: {str(e)}")
    
    print("\n" + "=" * 60)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
        return 0
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
