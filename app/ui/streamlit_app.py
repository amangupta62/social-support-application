"""
Streamlit UI for social support application workflow.
Provides 4-step workflow: intake, orchestration, results, and chat.
"""

import streamlit as st
import requests
import json
import time
from datetime import datetime
from typing import Dict, Any, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.config import settings

# Configure Streamlit page
st.set_page_config(
    page_title="Social Support Application Workflow",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API base URL
API_BASE_URL = f"http://localhost:{settings.api_port}"

# Initialize session state
if "current_case_id" not in st.session_state:
    st.session_state.current_case_id = None
if "current_step" not in st.session_state:
    st.session_state.current_step = 1
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def main():
    """Main Streamlit application."""
    
    # Header
    st.title("🏛️ Social Support Application Workflow")
    st.markdown("Automated processing of social support applications using AI agents")
    
    # Sidebar navigation
    with st.sidebar:
        st.header("Navigation")
        
        # Step selection
        step = st.radio(
            "Select Step",
            ["1. Document Intake", "2. Run Processing", "3. View Results", "4. Chat with System"],
            index=st.session_state.current_step - 1
        )
        
        # Update current step
        st.session_state.current_step = int(step.split(".")[0])
        
        # Case information
        if st.session_state.current_case_id:
            st.success(f"Active Case: {st.session_state.current_case_id}")
        else:
            st.info("No active case")
        
        # API status
        st.header("System Status")
        if check_api_status():
            st.success("✅ API Connected")
        else:
            st.error("❌ API Disconnected")
    
    # Main content based on current step
    if st.session_state.current_step == 1:
        document_intake_step()
    elif st.session_state.current_step == 2:
        run_processing_step()
    elif st.session_state.current_step == 3:
        view_results_step()
    elif st.session_state.current_step == 4:
        chat_step()


def check_api_status() -> bool:
    """Check if API is running."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False


def document_intake_step():
    """Step 1: Document intake and upload."""
    st.header("📄 Step 1: Document Intake")
    st.markdown("Upload your application documents for processing")
    
    # Application form
    st.subheader("Application Form")
    application_form = st.file_uploader(
        "Upload Application Form (PDF)",
        type=["pdf"],
        key="app_form"
    )
    
    # Supporting documents
    st.subheader("Supporting Documents")
    
    col1, col2 = st.columns(2)
    
    with col1:
        bank_statement = st.file_uploader(
            "Bank Statement (PDF)",
            type=["pdf"],
            key="bank_stmt"
        )
        
        emirates_id = st.file_uploader(
            "Emirates ID (Image/PDF)",
            type=["pdf", "png", "jpg", "jpeg"],
            key="emirates_id"
        )
        
        resume = st.file_uploader(
            "Resume/CV (PDF)",
            type=["pdf"],
            key="resume"
        )
    
    with col2:
        assets_liabilities = st.file_uploader(
            "Assets & Liabilities (Excel/PDF)",
            type=["xlsx", "xls", "pdf"],
            key="assets"
        )
        
        credit_report = st.file_uploader(
            "Credit Report (PDF)",
            type=["pdf"],
            key="credit"
        )
    
    # Additional information
    st.subheader("Additional Information")
    applicant_name = st.text_input("Applicant Name (Optional)")
    notes = st.text_area("Additional Notes (Optional)")
    
    # Submit button
    if st.button("Submit Documents", type="primary"):
        if not any([application_form, bank_statement, emirates_id, resume, assets_liabilities, credit_report]):
            st.error("Please upload at least one document")
        else:
            submit_documents(
                application_form, bank_statement, emirates_id, 
                resume, assets_liabilities, credit_report,
                applicant_name, notes
            )


def submit_documents(*files_and_info):
    """Submit documents to API."""
    try:
        # Prepare files
        files = {}
        for i, file in enumerate(files_and_info[:6]):  # First 6 are files
            if file:
                file_key = ["application_form", "bank_statement", "emirates_id", 
                           "resume", "assets_liabilities", "credit_report"][i]
                files[file_key] = (file.name, file.getvalue(), file.type)
        
        # Prepare data
        data = {
            "applicant_name": files_and_info[6] if files_and_info[6] else None,
            "notes": files_and_info[7] if files_and_info[7] else None
        }
        
        # Submit to API
        with st.spinner("Submitting documents..."):
            response = requests.post(f"{API_BASE_URL}/intake", files=files, data=data)
        
        if response.status_code == 200:
            result = response.json()
            st.session_state.current_case_id = result["case_id"]
            st.success(f"✅ Documents submitted successfully!")
            st.info(f"Case ID: {result['case_id']}")
            st.info(f"Estimated processing time: {result['estimated_processing_time']}")
            
            # Auto-advance to next step
            st.session_state.current_step = 2
            st.rerun()
        else:
            st.error(f"❌ Submission failed: {response.text}")
    
    except Exception as e:
        st.error(f"❌ Error submitting documents: {str(e)}")


def run_processing_step():
    """Step 2: Run orchestration processing."""
    st.header("⚙️ Step 2: Run Processing")
    
    if not st.session_state.current_case_id:
        st.warning("⚠️ No active case. Please go back to Step 1 to upload documents.")
        return
    
    st.info(f"Processing Case: {st.session_state.current_case_id}")
    
    # Case status
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Check Status", type="secondary"):
            check_case_status()
    
    with col2:
        if st.button("Start Processing", type="primary"):
            start_processing()
    
    # Display current status
    if st.session_state.current_case_id:
        display_case_status()


def check_case_status():
    """Check and display case status."""
    try:
        response = requests.get(f"{API_BASE_URL}/status/{st.session_state.current_case_id}")
        
        if response.status_code == 200:
            status_data = response.json()
            
            # Display status
            st.subheader("Current Status")
            
            # Progress bar
            progress = status_data["progress_percentage"] / 100
            st.progress(progress)
            st.write(f"Progress: {status_data['progress_percentage']}%")
            
            # Status details
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Status", status_data["status"].replace("_", " ").title())
            
            with col2:
                st.metric("Current Step", status_data["current_step"])
            
            with col3:
                last_updated = datetime.fromisoformat(status_data["last_updated"].replace("Z", "+00:00"))
                st.metric("Last Updated", last_updated.strftime("%H:%M:%S"))
            
            # Auto-advance if completed
            if status_data["status"] == "completed":
                st.success("✅ Processing completed!")
                st.session_state.current_step = 3
                st.rerun()
        
        else:
            st.error(f"❌ Status check failed: {response.text}")
    
    except Exception as e:
        st.error(f"❌ Error checking status: {str(e)}")


def start_processing():
    """Start case processing."""
    try:
        with st.spinner("Starting processing..."):
            response = requests.post(f"{API_BASE_URL}/run/{st.session_state.current_case_id}")
        
        if response.status_code == 200:
            result = response.json()
            st.success("✅ Processing started!")
            st.info(f"Status: {result['status']}")
            st.info(f"Estimated completion: {result['estimated_completion_time']}")
            
            # Auto-refresh status
            time.sleep(2)
            check_case_status()
        
        else:
            st.error(f"❌ Processing start failed: {response.text}")
    
    except Exception as e:
        st.error(f"❌ Error starting processing: {str(e)}")


def display_case_status():
    """Display case status information."""
    try:
        response = requests.get(f"{API_BASE_URL}/status/{st.session_state.current_case_id}")
        
        if response.status_code == 200:
            status_data = response.json()
            
            # Status timeline
            st.subheader("Processing Timeline")
            
            steps = [
                ("Created", "Case created"),
                ("Extracting", "Extracting document information"),
                ("Validating", "Validating extracted data"),
                ("Eligibility Check", "Assessing eligibility"),
                ("Decision Pending", "Making final decision"),
                ("Completed", "Processing completed")
            ]
            
            current_status = status_data["status"]
            current_index = next((i for i, (status, _) in enumerate(steps) if status.lower() == current_status), 0)
            
            for i, (status, description) in enumerate(steps):
                if i <= current_index:
                    st.success(f"✅ {status}: {description}")
                else:
                    st.info(f"⏳ {status}: {description}")
    
    except Exception as e:
        st.error(f"❌ Error displaying status: {str(e)}")


def view_results_step():
    """Step 3: View results and decision packet."""
    st.header("📊 Step 3: View Results")
    
    if not st.session_state.current_case_id:
        st.warning("⚠️ No active case. Please go back to Step 1 to upload documents.")
        return
    
    # Get case results
    try:
        response = requests.get(f"{API_BASE_URL}/result/{st.session_state.current_case_id}")
        
        if response.status_code == 200:
            result_data = response.json()
            case = result_data["case"]
            
            display_case_results(case)
        
        elif response.status_code == 400:
            st.warning("⚠️ Case processing not complete. Please check Step 2.")
            check_case_status()
        
        else:
            st.error(f"❌ Results retrieval failed: {response.text}")
    
    except Exception as e:
        st.error(f"❌ Error retrieving results: {str(e)}")


def display_case_results(case: Dict[str, Any]):
    """Display case results and decision packet."""
    
    # Case overview
    st.subheader("Case Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Case ID", case["case_id"][:8] + "...")
    
    with col2:
        st.metric("Status", case["status"].replace("_", " ").title())
    
    with col3:
        st.metric("Documents", len(case["documents"]))
    
    with col4:
        created_date = datetime.fromisoformat(case["created_at"].replace("Z", "+00:00"))
        st.metric("Created", created_date.strftime("%Y-%m-%d"))
    
    # Decision packet
    if case.get("decision_packet"):
        display_decision_packet(case["decision_packet"])
    
    # Applicant profile
    if case.get("applicant_profile"):
        display_applicant_profile(case["applicant_profile"])
    
    # Validation results
    if case.get("validation_result"):
        display_validation_results(case["validation_result"])
    
    # Eligibility results
    if case.get("eligibility_result"):
        display_eligibility_results(case["eligibility_result"])


def display_decision_packet(decision_packet: Dict[str, Any]):
    """Display decision packet."""
    st.subheader("🎯 Decision Packet")
    
    # Decision overview
    col1, col2, col3 = st.columns(3)
    
    with col1:
        decision = decision_packet["decision"]
        if decision == "approved":
            st.success(f"✅ {decision.title()}")
        elif decision == "soft_decline":
            st.error(f"❌ {decision.replace('_', ' ').title()}")
        else:
            st.warning(f"⚠️ {decision.replace('_', ' ').title()}")
    
    with col2:
        probability = decision_packet["probability"]
        st.metric("Approval Probability", f"{probability:.1%}")
    
    with col3:
        confidence = decision_packet["confidence"]
        st.metric("Confidence", f"{confidence:.1%}")
    
    # Decision reasons
    if decision_packet.get("reasons"):
        st.subheader("Decision Reasons")
        
        for reason in decision_packet["reasons"]:
            impact_color = {
                "positive": "🟢",
                "negative": "🔴",
                "neutral": "🟡"
            }.get(reason["impact"], "⚪")
            
            st.write(f"{impact_color} **{reason['reason_code']}**: {reason['description']}")
    
    # Recommendations
    if decision_packet.get("recommendations"):
        st.subheader("Recommendations")
        
        for rec in decision_packet["recommendations"]:
            priority_color = {
                "high": "🔴",
                "medium": "🟡",
                "low": "🟢"
            }.get(rec["priority"], "⚪")
            
            st.write(f"{priority_color} **{rec['title']}**: {rec['description']}")
    
    # Next steps
    if decision_packet.get("next_steps"):
        st.subheader("Next Steps")
        
        for i, step in enumerate(decision_packet["next_steps"], 1):
            st.write(f"{i}. {step}")


def display_applicant_profile(profile: Dict[str, Any]):
    """Display applicant profile."""
    st.subheader("👤 Applicant Profile")
    
    # Personal information
    if profile.get("personal_info"):
        st.write("**Personal Information**")
        personal = profile["personal_info"]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"Name: {personal.get('full_name', 'N/A')}")
            st.write(f"Emirates ID: {personal.get('emirates_id', 'N/A')}")
        
        with col2:
            st.write(f"Phone: {personal.get('phone_number', 'N/A')}")
            st.write(f"Email: {personal.get('email', 'N/A')}")
    
    # Financial information
    if profile.get("financial_info"):
        st.write("**Financial Information**")
        financial = profile["financial_info"]
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Monthly Income", f"AED {financial.get('monthly_income', 0):,.0f}")
        
        with col2:
            st.metric("Total Debt", f"AED {financial.get('total_debt', 0):,.0f}")
        
        with col3:
            if financial.get('monthly_income', 0) > 0:
                dti = financial.get('total_debt', 0) / (financial.get('monthly_income', 1) * 12)
                st.metric("Debt-to-Income", f"{dti:.1%}")
    
    # Household information
    if profile.get("household_info"):
        st.write("**Household Information**")
        household = profile["household_info"]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Household Size", household.get('household_size', 0))
        
        with col2:
            st.metric("Dependents", household.get('dependents', 0))


def display_validation_results(validation_result: Dict[str, Any]):
    """Display validation results."""
    st.subheader("✅ Validation Results")
    
    # Overall confidence
    confidence = validation_result["overall_confidence"]
    st.metric("Overall Confidence", f"{confidence:.1%}")
    
    # Validation checks
    if validation_result.get("checks"):
        st.write("**Validation Checks**")
        
        for check in validation_result["checks"]:
            status = "✅" if check["passed"] else "❌"
            st.write(f"{status} **{check['check_name']}**: {check['description']}")
            
            if not check["passed"] and check.get("error_message"):
                st.write(f"   Error: {check['error_message']}")


def display_eligibility_results(eligibility_result: Dict[str, Any]):
    """Display eligibility results."""
    st.subheader("🎯 Eligibility Assessment")
    
    # Probability and confidence
    col1, col2 = st.columns(2)
    
    with col1:
        probability = eligibility_result["probability"]
        st.metric("Approval Probability", f"{probability:.1%}")
    
    with col2:
        confidence = eligibility_result["confidence"]
        st.metric("Assessment Confidence", f"{confidence:.1%}")
    
    # Feature importance
    if eligibility_result.get("feature_importance"):
        st.write("**Feature Importance**")
        
        importance_data = eligibility_result["feature_importance"]
        df = pd.DataFrame(list(importance_data.items()), columns=["Feature", "Importance"])
        df = df.sort_values("Importance", ascending=True)
        
        fig = px.bar(df, x="Importance", y="Feature", orientation="h", 
                     title="Feature Importance in Decision")
        st.plotly_chart(fig, use_container_width=True)
    
    # Reason codes
    if eligibility_result.get("reason_codes"):
        st.write("**Reason Codes**")
        for code in eligibility_result["reason_codes"]:
            st.write(f"• {code}")


def chat_step():
    """Step 4: Chat with the system."""
    st.header("💬 Step 4: Chat with System")
    
    if not st.session_state.current_case_id:
        st.warning("⚠️ No active case. Please go back to Step 1 to upload documents.")
        return
    
    st.info(f"Chatting about Case: {st.session_state.current_case_id}")
    
    # Chat interface
    st.subheader("Ask Questions About Your Application")
    
    # Chat history
    if st.session_state.chat_history:
        st.write("**Chat History**")
        for message in st.session_state.chat_history:
            if message["role"] == "user":
                st.write(f"**You:** {message['content']}")
            else:
                st.write(f"**System:** {message['content']}")
    
    # Chat input
    user_message = st.text_input("Ask a question about your application:")
    
    if st.button("Send Message", type="primary"):
        if user_message:
            send_chat_message(user_message)
        else:
            st.warning("Please enter a message")
    
    # Suggested questions
    st.subheader("Suggested Questions")
    
    suggested_questions = [
        "Why was I approved/declined?",
        "What are the recommendations for my case?",
        "What is my application status?",
        "What are the next steps?",
        "Can you explain the decision reasons?"
    ]
    
    for question in suggested_questions:
        if st.button(question, key=f"suggest_{question}"):
            send_chat_message(question)


def send_chat_message(message: str):
    """Send chat message to API."""
    try:
        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": message,
            "timestamp": datetime.utcnow()
        })
        
        # Send to API
        with st.spinner("Getting response..."):
            response = requests.post(
                f"{API_BASE_URL}/chat",
                json={
                    "case_id": st.session_state.current_case_id,
                    "message": message,
                    "include_context": True
                }
            )
        
        if response.status_code == 200:
            result = response.json()
            
            # Add system response to history
            st.session_state.chat_history.append({
                "role": "system",
                "content": result["response"],
                "timestamp": datetime.utcnow()
            })
            
            st.rerun()
        
        else:
            st.error(f"❌ Chat failed: {response.text}")
    
    except Exception as e:
        st.error(f"❌ Error sending message: {str(e)}")


if __name__ == "__main__":
    main()
