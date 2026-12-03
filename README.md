# IncidentIQ — Enterprise IT Knowledge & Incident Resolution Copilot

IncidentIQ is an enterprise-focused Agentic AI application designed to assist employees and IT support teams with organizational knowledge retrieval, incident investigation, service monitoring, and support ticket management.

## Key Features

- **Retrieval-Augmented Generation (RAG):** Context-aware answers grounded in enterprise knowledge documents.
- **Multi-Agent Implementations:** Three independent implementations using LangGraph, CrewAI, and Agno.
- **MCP Integration:** Standardized access to incidents, services, tickets, and IT assets.
- **Security and Guardrails:** Role-based access control, input validation, output validation, and sensitive information protection.
- **Human-in-the-Loop:** Support ticket preparation with explicit user confirmation before creation through the UI.
- **Unified Streamlit Interface:** Framework selection, simulated user roles, conversational assistance, ticket management, and evaluation dashboard.
- **Framework Evaluation:** Comparative analysis of accuracy, citation quality, behavioral compliance, reliability, and latency.

## Technology Stack

- Python 3.11 and uv
- LangChain, LangGraph and LangSmith
- CrewAI and Agno
- OpenAI LLMs and Embeddings
- ChromaDB
- Model Context Protocol (MCP)
- SQLite
- Streamlit
- Pydantic
## System Architecture

IncidentIQ follows a modular architecture integrating
three agent frameworks, shared RAG infrastructure,
MCP operational tools, security controls and
human-in-the-loop ticket management.

For detailed architecture diagrams, request processing,
ticket creation workflows and evaluation infrastructure,
see the [System Architecture](docs/architecture.md).


## Getting Started

Install dependencies:

```bash
uv sync
```

Configure the required API credentials in a local `.env` file.

Build the knowledge vector store:

```bash
uv run python -m incidentiq.rag.vectorstore
```

Launch the application:

```bash
uv run streamlit run src/incidentiq/ui/app.py
```

## Disclaimer

IncidentIQ is an educational enterprise AI prototype built using synthetic organizational data and simulated user identities. It is not intended for production deployment without additional security and authentication controls.


## Documentation

- [System Architecture](docs/architecture.md)
- [Technical Project Report](docs/technical_report.md)