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
## Framework Evaluation Results

Final held-out evaluation: 19 eligible cases per framework.

| Metric | LangGraph | CrewAI | Agno |
|---|---:|---:|---:|
| MCP Tool Accuracy | 84.21% | 78.95% | 84.21% |
| Citation F1 | 71.93% | 62.28% | 69.30% |
| Behavior Compliance | 100% | 94.74% | 100% |
| Execution Reliability | 100% | 94.74% | 100% |
| Mean Latency | 2.627s | 7.838s | 15.907s |

**Recommended framework: LangGraph**

LangGraph achieved the strongest observed balance of
citation quality, execution reliability and response latency.

Results apply to the evaluated prototype workflows and
do not constitute production security certification.

See the [Comparative Evaluation Report](docs/evaluation_report.md)
for detailed methodology, results and limitations.


## Disclaimer

IncidentIQ is an educational enterprise AI prototype built using synthetic organizational data and simulated user identities. It is not intended for production deployment without additional security and authentication controls.


## Documentation

- [System Architecture](docs/architecture.md)
- [Technical Project Report](docs/technical_report.md)
- [Comparative Evaluation Report](docs/evaluation_report.md)