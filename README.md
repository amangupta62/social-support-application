# Social Support Application Workflow Automation

A production-quality prototype that automates social support application workflows for government use cases using local LLMs, multimodal document processing, and agentic orchestration.

## Features

- **Local LLM**: Uses Ollama with llama3.1 (no external APIs)
- **Multimodal Processing**: OCR for PDFs/Images, Excel parsing, text extraction
- **Agentic Orchestration**: Orchestrator + 4 specialized agents with ReAct reasoning
- **ML Pipeline**: scikit-learn classifier with calibrated probabilities
- **RAG System**: LlamaIndex + ChromaDB for policy retrieval and recommendations
- **Observability**: Langfuse integration with PII redaction
- **Modern UI**: Streamlit app with 4-step workflow and chat interface
- **Production API**: FastAPI with OpenAPI documentation

## Quick Start

### Prerequisites

- Python 3.10+
- Ollama (for local LLM)
- PostgreSQL (optional, graceful degradation without it)

### Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# (Optional) Pull local LLM model
ollama pull llama3.1

# Train ML model
python app/models/train_classifier.py

# Start API server
uvicorn app.api.main:app --reload --port 8000

# Start UI (in another terminal)
streamlit run app/ui/streamlit_app.py
```

### Environment Setup

Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

Key settings:
- `OLLAMA_URL`: Ollama server URL (default: http://localhost:11434)
- `LLM_MODEL`: Model name (default: llama3.1)
- `OBSERVABILITY`: Enable Langfuse (default: false)
- `DB_URL`: PostgreSQL connection (optional)

## Usage

### API Endpoints

```bash
# Upload application documents
curl -X POST "http://localhost:8000/intake" \
  -F "application_form=@data/sample/mock_inputs/app_form.pdf" \
  -F "bank_statement=@data/sample/mock_inputs/bank_statement.pdf" \
  -F "emirates_id=@data/sample/mock_inputs/emirates_id.png"

# Run orchestration
curl -X POST "http://localhost:8000/run/{case_id}"

# Get results
curl "http://localhost:8000/result/{case_id}"

# Chat with system
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"case_id": "case_123", "message": "Why was I approved?"}'
```

### Streamlit UI

1. **Step 1**: Upload application form and supporting documents
2. **Step 2**: Run orchestration to process documents
3. **Step 3**: View decision packet with probability, reasons, and recommendations
4. **Step 4**: Chat with the system to ask questions about your case

## Architecture

The system uses a modular architecture with clear separation of concerns:

- **UI Layer**: Streamlit frontend for user interaction
- **API Layer**: FastAPI for REST endpoints and OpenAPI documentation
- **Orchestration**: Agent-based workflow management with ReAct reasoning
- **Services**: OCR, NLP, RAG, and vector storage services
- **ML Pipeline**: Feature engineering and classification models
- **Storage**: PostgreSQL for metadata, local filesystem for documents, ChromaDB for vectors

See `architecture/architecture.mmd` for detailed system diagram.

## Configuration

### OCR Options

Default: pytesseract
Alternative: PaddleOCR (modify `app/services/ocr_service.py`)

### LLM Options

Default: Ollama llama3.1
Alternative: Any Ollama-compatible model

### Database Options

- **With PostgreSQL**: Full metadata persistence
- **Without PostgreSQL**: Graceful degradation with local storage only

## Troubleshooting

### Common Issues

1. **Ollama not running**: Start Ollama service or check `OLLAMA_URL`
2. **OCR errors**: Install tesseract-ocr system package
3. **Model not found**: Run `ollama pull llama3.1`
4. **Port conflicts**: Change ports in startup commands

### Logs

- API logs: Console output from uvicorn
- UI logs: Streamlit console
- Agent traces: Langfuse (if enabled) or console logs

## Development

### Project Structure

```
.
├── README.md
├── solution_summary.md
├── architecture/architecture.mmd
├── requirements.txt
├── .env.example
├── docs/api_contract.json
├── data/
│   ├── model/            # trained sklearn model
│   ├── chroma/           # Chroma collections
│   └── sample/mock_inputs/
└── app/
    ├── config.py
    ├── api/              # FastAPI endpoints
    ├── agents/           # Orchestrator and agents
    ├── models/           # ML pipeline
    ├── services/         # Core services
    └── ui/               # Streamlit app
```

### Testing

Run acceptance tests:

```bash
# Test API startup
uvicorn app.api.main:app --reload --port 8000

# Test model training
python app/models/train_classifier.py

# Test RAG queries
python -c "from app.services.rag_service import RAGService; print(RAGService().query('income support'))"
```

## Security

- PII redaction in logs and traces
- Local-only processing (no external API calls)
- Configurable observability with privacy controls
- Secure file handling and temporary storage cleanup

## Future Enhancements

- Docker containerization
- Task queue integration (Celery/RQ)
- Advanced OCR with PaddleOCR
- Multi-language support
- Real-time notifications
- Audit trail and compliance reporting

## License

This is a prototype for demonstration purposes.
